"""Chargement des VLM (FP16 / INT8 / NF4), légendage, VLM-juge et exécution d'une configuration."""
import gc
import json
import re
import time

import torch
from transformers import AutoProcessor, BitsAndBytesConfig

try:                                   # transformers ≥ 4.50
    from transformers import AutoModelForImageTextToText as AutoVLM
except ImportError:                    # versions plus anciennes
    from transformers import AutoModelForVision2Seq as AutoVLM

from . import config as C


def free_gpu():
    gc.collect()
    if C.HAS_CUDA:
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def sync():
    if C.HAS_CUDA:
        torch.cuda.synchronize()


def peak_gb():
    return torch.cuda.max_memory_allocated() / 1e9 if C.HAS_CUDA else float("nan")


def reset_peak():
    if C.HAS_CUDA:
        torch.cuda.reset_peak_memory_stats()


def quant_config(precision: str):
    if precision == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    if precision == "nf4":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    return None


def load_vlm(key: str, precision: str):
    """Charge un VLM dans la précision demandée et mesure coût de chargement et empreinte mémoire."""
    spec = C.CFG["models"][key]
    free_gpu()
    reset_peak()
    t0 = time.perf_counter()
    proc_kw = {}
    if key.startswith("Qwen"):
        proc_kw = dict(min_pixels=64 * 28 * 28, max_pixels=C.CFG["image_size"] ** 2)
    processor = AutoProcessor.from_pretrained(spec["hf_id"], **proc_kw)
    if key.startswith("SmolVLM") and hasattr(processor, "image_processor"):
        processor.image_processor.do_image_splitting = False   # 1 seule vue de l'image → 64 jetons
    processor.tokenizer.padding_side = "left"                  # obligatoire pour la génération par lots
    kw = dict(torch_dtype=torch.float16 if C.HAS_CUDA else torch.float32,
              device_map={"": 0} if C.HAS_CUDA else "cpu", low_cpu_mem_usage=True)
    qc = quant_config(precision)
    if qc is not None:
        kw["quantization_config"] = qc
    model = AutoVLM.from_pretrained(spec["hf_id"], **kw).eval()
    info = {
        "model": key, "precision": precision,
        "load_s": round(time.perf_counter() - t0, 1),
        "n_params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "footprint_gb": round(model.get_memory_footprint() / 1e9, 3),
    }
    return model, processor, info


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
    """Légende une liste d'images (décodage glouton, par lots). Retourne (légendes, nb de jetons générés)."""
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    captions, n_tokens = [], 0
    for i in range(0, len(images), bs):
        batch = images[i:i + bs]
        inputs = build_inputs(model, processor, spec, batch, [C.CFG["caption_prompt"]] * len(batch))
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             num_beams=1, pad_token_id=pad_id)
        new = out[:, inputs["input_ids"].shape[1]:]
        n_tokens += int((new != pad_id).sum())
        captions += [clean_caption(t) for t in processor.batch_decode(new, skip_special_tokens=True)]
    return captions, n_tokens


def digit_token_ids(tok):
    """Identifiants des jetons '1'..'4' (avec ou sans espace initial selon le tokenizer)."""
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
        prompts = [C.CFG["judge_prompt"].format(caption=c) for c in captions[i:i + bs]]
        inputs = build_inputs(model, processor, spec, images[i:i + bs], prompts)
        try:
            out = model(**inputs, logits_to_keep=1)     # évite de calculer les logits de toute la séquence
        except TypeError:
            out = model(**inputs)
        probs = torch.softmax(out.logits[:, -1, :].float(), dim=-1)   # padding à gauche → dernière position = fin du prompt
        p = torch.stack([probs[:, ids[d]].sum(-1) for d in "1234"], dim=-1)
        mass = p.sum(-1)
        pn = p / mass.clamp_min(1e-9).unsqueeze(-1)
        scores += (pn * torch.arange(1, 5, device=pn.device)).sum(-1).tolist()
        masses += mass.tolist()
        dists += pn.tolist()
    return scores, masses, dists


def evaluate_model(model, proc, spec, info, cap_names, cap_imgs, judge_imgs, judge_caps, bs):
    """Légende les images puis note les paires, en mesurant temps et pic de VRAM."""
    caption_images(model, proc, spec, cap_imgs[:2], 2, 5)               # warm-up, exclu des mesures
    reset_peak(); sync(); t0 = time.perf_counter()
    caps, ntok = caption_images(model, proc, spec, cap_imgs, bs, C.CFG["max_new_tokens"])
    sync(); dt = time.perf_counter() - t0
    info.update(caption_s_per_img=dt / len(cap_imgs), caption_tok_per_s=ntok / dt, caption_peak_vram_gb=_finite(peak_gb()))
    reset_peak(); sync(); t0 = time.perf_counter()
    scores, masses, dists = judge_pairs(model, proc, spec, judge_imgs, judge_caps, bs)
    sync(); dt = time.perf_counter() - t0
    info.update(judge_s_per_pair=dt / len(judge_imgs), judge_peak_vram_gb=_finite(peak_gb()))
    return {"info": info, "captions": dict(zip(cap_names, caps)),
            "judge_scores": scores, "judge_digit_mass": masses, "judge_dist": dists}


def _finite(x):
    return None if isinstance(x, float) and x != x else x


def run_path(label: str):
    key, prec = label.split("|")
    return C.RESULTS_DIR / f"run_{key}_{prec}.json"


def run_config(key, prec, cap_names, cap_imgs, judge_imgs, judge_caps):
    """Une configuration (modèle × précision), sauvegardée dans results/run_<modèle>_<précision>.json."""
    path = run_path(f"{key}|{prec}")
    if path.exists() and not C.CFG["force_rerun"]:
        print(f"↺ {path.name} déjà calculé — rechargé")
        return json.loads(path.read_text())
    spec, bs = C.CFG["models"][key], C.CFG["batch_size"][prec]
    model, proc, info = load_vlm(key, prec)
    info["vram_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3) if C.HAS_CUDA else None
    res = evaluate_model(model, proc, spec, info, cap_names, cap_imgs, judge_imgs, judge_caps, bs)
    path.write_text(json.dumps(res, indent=1))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["info"].items()})
    del model, proc
    free_gpu()
    return res


def run_all(precisions, cap_names, cap_imgs, judge_imgs, judge_caps, models=None):
    runs = {}
    for key in models or C.CFG["models"]:
        for prec in precisions:
            if prec != "fp16" and not C.HAS_CUDA:
                print(f"✗ {key}|{prec} ignoré (bitsandbytes nécessite un GPU)")
                continue
            print(f"\n=== {key} | {prec} ===")
            try:
                runs[f"{key}|{prec}"] = run_config(key, prec, cap_names, cap_imgs, judge_imgs, judge_caps)
            except Exception as e:                      # une configuration qui échoue n'arrête pas les autres
                print(f"ÉCHEC {key}|{prec} : {type(e).__name__}: {e}")
                free_gpu()
    return runs


def load_runs(include_lora=False):
    """Recharge les sorties brutes déjà calculées (notebooks 02 et 03) dans l'ordre modèle × précision."""
    runs = {}
    keys = list(C.CFG["models"]) + ([f"{C.TRAIN['model']}-LoRA"] if include_lora else [])
    for key in keys:
        for prec in C.CFG["precisions"]:
            p = run_path(f"{key}|{prec}")
            if p.exists():
                runs[f"{key}|{prec}"] = json.loads(p.read_text())
    return runs
