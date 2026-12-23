"""Fonctions d'inférence reprises telles quelles du notebook Projet 7 (§2, §4.2).

Seule différence : la configuration est passée en paramètre au lieu d'être une
variable globale, pour pouvoir être utilisée depuis l'API.
"""
import gc
import re
import time

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig

try:  # transformers >= 4.50
    from transformers import AutoModelForImageTextToText as AutoVLM
except ImportError:  # versions plus anciennes
    from transformers import AutoModelForVision2Seq as AutoVLM

HAS_CUDA = torch.cuda.is_available()
DEVICE = "cuda" if HAS_CUDA else "cpu"

# Même configuration que la cellule CFG du notebook
CFG = {
    "image_size": 448,
    "max_new_tokens": 40,
    "precisions": ["fp16", "int8", "nf4"],
    "models": {
        "Qwen2-VL-2B": {"hf_id": "Qwen/Qwen2-VL-2B-Instruct", "nested_images": False},
        "SmolVLM-500M": {"hf_id": "HuggingFaceTB/SmolVLM-500M-Instruct", "nested_images": True},
    },
    "clip_id": "openai/clip-vit-base-patch32",
    "vram_budget_gb": 12.0,
    "caption_prompt": "Describe this image in one short sentence.",
    "judge_prompt": (
        'Here is a candidate caption for the image: "{caption}"\n'
        "Rate how well the caption describes the image on a scale from 1 to 4:\n"
        "1 = the caption is unrelated to the image;\n"
        "2 = the caption describes minor aspects of the image but does not describe the image;\n"
        "3 = the caption almost describes the image, with minor mistakes;\n"
        "4 = the caption describes the image without any errors.\n"
        "Answer with a single digit."
    ),
}


def free_gpu():
    gc.collect()
    if HAS_CUDA:
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def sync():
    if HAS_CUDA:
        torch.cuda.synchronize()


def peak_gb():
    return torch.cuda.max_memory_allocated() / 1e9 if HAS_CUDA else None


def reset_peak():
    if HAS_CUDA:
        torch.cuda.reset_peak_memory_stats()


def prepare_image(img: Image.Image) -> Image.Image:
    """Voir images.py : orientation EXIF, fond blanc, bornes de taille pour Qwen2-VL."""
    from images import prepare_image as _prep, to_rgb
    from PIL import ImageOps
    return _prep(to_rgb(ImageOps.exif_transpose(img)), CFG["image_size"])


def quant_config(precision: str):
    if precision == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    if precision == "nf4":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    return None


def load_vlm(key: str, precision: str):
    """Charge un VLM dans la précision demandée et mesure coût de chargement et empreinte mémoire."""
    spec = CFG["models"][key]
    free_gpu()
    reset_peak()
    t0 = time.perf_counter()
    proc_kw = {}
    if key.startswith("Qwen"):
        proc_kw = dict(min_pixels=64 * 28 * 28, max_pixels=CFG["image_size"] ** 2)
    processor = AutoProcessor.from_pretrained(spec["hf_id"], **proc_kw)
    if key.startswith("SmolVLM") and hasattr(processor, "image_processor"):
        processor.image_processor.do_image_splitting = False
    processor.tokenizer.padding_side = "left"
    kw = dict(torch_dtype=torch.float16 if HAS_CUDA else torch.float32,
              device_map={"": 0} if HAS_CUDA else "cpu", low_cpu_mem_usage=True)
    qc = quant_config(precision)
    if qc is not None:
        kw["quantization_config"] = qc
    model = AutoVLM.from_pretrained(spec["hf_id"], **kw)
    if spec.get("adapter"):
        # Modèle entraîné au §10 du notebook : adaptateur LoRA appliqué sur le modèle de base,
        # fusionné dans les poids en FP16 (aussi rapide que l'original), gardé à part en INT8/NF4.
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, spec["adapter"])
        if precision == "fp16":
            model = model.merge_and_unload()
    model = model.eval()
    info = {
        "model": key, "precision": precision,
        "load_s": round(time.perf_counter() - t0, 1),
        "footprint_gb": round(model.get_memory_footprint() / 1e9, 3),
    }
    return model, processor, info


def register_adapter(key: str, base: str, path: str):
    """Ajoute « <base>-LoRA » aux modèles chargeables (même processeur que le modèle de base)."""
    CFG["models"][key] = {**CFG["models"][base], "adapter": str(path), "base": base}


def build_inputs(model, processor, spec, images, prompts):
    msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}] for p in prompts]
    texts = [processor.apply_chat_template(m, add_generation_prompt=True) for m in msgs]
    imgs = [[im] for im in images] if spec["nested_images"] else list(images)
    inputs = processor(text=texts, images=imgs, return_tensors="pt", padding=True)
    dtype = next(p.dtype for p in model.parameters() if p.is_floating_point())
    dtype = torch.float16 if dtype not in (torch.float16, torch.float32, torch.bfloat16) else dtype
    return {k: (v.to(model.device, dtype=dtype) if v.is_floating_point() else v.to(model.device))
            for k, v in inputs.items() if torch.is_tensor(v)}


def clean_caption(t: str) -> str:
    t = t.strip().split("\n")[0].strip()
    t = re.sub(r"^(assistant:|caption:)\s*", "", t, flags=re.I)
    return t.strip(' "') or "empty"


@torch.inference_mode()
def caption_images(model, processor, spec, images, bs, max_new_tokens):
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    captions, n_tokens = [], 0
    for i in range(0, len(images), bs):
        batch = images[i:i + bs]
        inputs = build_inputs(model, processor, spec, batch, [CFG["caption_prompt"]] * len(batch))
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             num_beams=1, pad_token_id=pad_id)
        new = out[:, inputs["input_ids"].shape[1]:]
        n_tokens += int((new != pad_id).sum())
        captions += [clean_caption(t) for t in processor.batch_decode(new, skip_special_tokens=True)]
    return captions, n_tokens


def digit_token_ids(tok):
    ids = {}
    for d in "1234":
        cands = set()
        for s in (d, " " + d):
            enc = tok.encode(s, add_special_tokens=False)
            if enc and tok.decode(enc[-1:]).strip() == d:
                cands.add(enc[-1])
        ids[d] = sorted(cands)
    return ids


@torch.inference_mode()
def judge_pairs(model, processor, spec, images, captions, bs):
    """Score continu (espérance de la note 1–4) + masse de probabilité sur les chiffres."""
    ids = digit_token_ids(processor.tokenizer)
    scores, masses, dists = [], [], []
    for i in range(0, len(images), bs):
        prompts = [CFG["judge_prompt"].format(caption=c) for c in captions[i:i + bs]]
        inputs = build_inputs(model, processor, spec, images[i:i + bs], prompts)
        try:
            out = model(**inputs, logits_to_keep=1)
        except TypeError:
            out = model(**inputs)
        probs = torch.softmax(out.logits[:, -1, :].float(), dim=-1)
        p = torch.stack([probs[:, ids[d]].sum(-1) for d in "1234"], dim=-1)
        mass = p.sum(-1)
        pn = p / mass.clamp_min(1e-9).unsqueeze(-1)
        scores += (pn * torch.arange(1, 5, device=pn.device)).sum(-1).tolist()
        masses += mass.tolist()
        dists += pn.tolist()
    return scores, masses, dists


_clip = {}


@torch.inference_mode()
def clip_score(images, texts):
    """CLIPScore = 2,5 × max(cos, 0) (Hessel et al., 2021). CLIP chargé à la première utilisation."""
    from transformers import CLIPModel, CLIPProcessor
    if not _clip:
        _clip["model"] = CLIPModel.from_pretrained(
            CFG["clip_id"], torch_dtype=torch.float16 if HAS_CUDA else torch.float32).to(DEVICE).eval()
        _clip["proc"] = CLIPProcessor.from_pretrained(CFG["clip_id"])
    m, proc = _clip["model"], _clip["proc"]
    inp = proc(text=texts, images=images, return_tensors="pt", padding=True,
               truncation=True, max_length=77).to(DEVICE)
    inp["pixel_values"] = inp["pixel_values"].to(m.dtype)
    o = m(**inp)
    im = torch.nn.functional.normalize(o.image_embeds.float(), dim=-1)
    tx = torch.nn.functional.normalize(o.text_embeds.float(), dim=-1)
    return (2.5 * (im * tx).sum(-1).clamp_min(0)).tolist()
