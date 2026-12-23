"""Extension LoRA légère : adaptateurs de rang 16 sur le modèle de langue de SmolVLM-500M (VLM gelé).

Le sujet interdit d'affiner complètement un VLM ; ici seuls ≈ 1,7 % des paramètres sont appris,
l'encodeur visuel n'est pas touché, et TRAIN["n_train_max"] permet de se limiter à un petit échantillon.
"""
import contextlib
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from tqdm.auto import tqdm

from . import config as C
from . import data as D
from .vlm import evaluate_model, free_gpu, load_vlm, peak_gb, reset_peak

BASE_DTYPE = torch.float16 if C.HAS_CUDA else torch.float32


def lora_key():
    return f"{C.TRAIN['model']}-LoRA"


def lora_dir() -> Path:
    return C.MODELS_DIR / f"lora_{C.TRAIN['model']}"


def has_adapter() -> bool:
    return (lora_dir() / "adapter_config.json").exists()


def _nan_to_none(x):
    return None if isinstance(x, float) and not math.isfinite(x) else x


# ------------------------------------------------------------------ Google Drive (Colab)
def drive_dir():
    """Sur Colab, l'adaptateur est copié sur Google Drive pour survivre à la fin de la session."""
    try:
        from google.colab import drive
    except ImportError:
        return None
    drive.mount("/content/drive")
    return Path("/content/drive/MyDrive/projet7_vlm/models") / lora_dir().name


def restore_from_drive(ddir):
    import shutil
    if ddir and (ddir / "adapter_config.json").exists() and not has_adapter():
        shutil.copytree(ddir, lora_dir(), dirs_exist_ok=True)
        print(f"↺ adaptateur récupéré depuis Google Drive ({ddir})")


def save_to_drive(ddir):
    import shutil
    if ddir:
        shutil.copytree(lora_dir(), ddir, dirs_exist_ok=True)
        print(f"Adaptateur sauvegardé sur Google Drive : {ddir}")


# ------------------------------------------------------------------ données
def clean_ref(s: str) -> str:
    """'A dog runs in the grass .' → 'A dog runs in the grass.' (forme attendue en sortie)."""
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([.,!?;:'])", r"\1", s).rstrip(" .")
    return s[:1].upper() + s[1:] + "." if s else s


def train_splits(ds: D.Flickr8k):
    """Split train et dev de Flickr8k, sans aucune image d'évaluation ni légende notée par les experts."""
    read_split = lambda f: [l.strip() for l in f.read_text().splitlines()
                            if l.strip() in ds.available and ds.refs.get(l.strip())]
    train_names = read_split(D.find_file("Flickr_8k.trainImages.txt"))
    dev_names = read_split(D.find_file("Flickr_8k.devImages.txt"))
    eval_imgs = set(ds.test_images) | set(ds.cap_names) | set(ds.expert["image"])
    banned_ids = set(ds.expert["caption_id"].str.strip())
    n_train0, n_dev0 = len(train_names), len(dev_names)
    train_names = [n for n in train_names if n not in eval_imgs]
    dev_names = [n for n in dev_names if n not in eval_imgs]

    def refs_of(name):
        ids = [f"{name}#{k}" for k in range(5)]
        return [clean_ref(ds.caption_by_id[i]) for i in ids if i in ds.caption_by_id and i not in banned_ids]

    train_refs = {n: r for n in train_names if (r := refs_of(n))}
    n_banned = sum(5 - len(refs_of(n)) for n in train_names)
    if C.TRAIN["n_train_max"]:
        keep = sorted(random.Random(C.CFG["seed"]).sample(sorted(train_refs), min(C.TRAIN["n_train_max"], len(train_refs))))
        train_refs = {n: train_refs[n] for n in keep}
    r_dev = random.Random(C.CFG["seed"] + 1)
    dev_pairs = [(n, r_dev.choice(refs_of(n)))
                 for n in r_dev.sample(sorted(dev_names), min(C.TRAIN["n_dev"], len(dev_names))) if refs_of(n)]
    assert not (set(train_refs) & eval_imgs) and not ({n for n, _ in dev_pairs} & eval_imgs)
    assert not (set(train_refs) & {n for n, _ in dev_pairs})
    stats = {"train_images": len(train_refs), "removed_eval": n_train0 - len(train_names),
             "banned_captions": n_banned, "dev_pairs": len(dev_pairs), "dev_images_total": n_dev0}
    return train_refs, dev_pairs, stats


def epoch_pairs(train_refs, epoch):
    """Pour chaque image, `captions_per_image` légendes tirées au hasard (graine fixe par époque), puis mélange."""
    r = random.Random(C.CFG["seed"] + 100 + epoch)
    k = C.TRAIN["captions_per_image"]
    pairs = [(n, c) for n in sorted(train_refs) for c in r.sample(train_refs[n], min(k, len(train_refs[n])))]
    r.shuffle(pairs)
    return pairs


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        name, cap = self.pairs[i]
        return D.load_image.__wrapped__(name), cap       # même prétraitement qu'en évaluation, sans cache


def chat(caption=None):
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": C.CFG["caption_prompt"]}]}]
    if caption is not None:
        msg.append({"role": "assistant", "content": [{"type": "text", "text": caption}]})
    return msg


def make_collate(proc, spec):
    """Lot d'entraînement : input_ids, pixel_values… et labels où seule la légende n'est pas masquée."""
    def collate(batch):
        images, caps = zip(*batch)
        p_txt = [proc.apply_chat_template(chat(), add_generation_prompt=True) for _ in caps]
        f_txt = [proc.apply_chat_template(chat(c), add_generation_prompt=False) for c in caps]
        for p, f in zip(p_txt, f_txt):
            assert f.startswith(p), f"Le gabarit de dialogue ne prolonge pas le prompt :\n{p!r}\n{f!r}"
        imgs = [[im] for im in images] if spec["nested_images"] else list(images)
        enc = proc(text=f_txt, images=imgs, return_tensors="pt", padding=True)
        n_prompt = proc(text=p_txt, images=imgs, return_tensors="pt", padding=True)["attention_mask"].sum(1)
        labels = enc["input_ids"].clone()
        labels[torch.arange(labels.shape[1])[None, :] < n_prompt[:, None]] = -100   # image + consigne (remplissage à droite)
        labels[enc["attention_mask"] == 0] = -100                                    # remplissage
        enc["labels"] = labels
        enc.pop("token_type_ids", None)
        return dict(enc)
    return collate


def to_device(b):
    return {k: (v.to(C.DEVICE, dtype=BASE_DTYPE) if v.is_floating_point() else v.to(C.DEVICE)) for k, v in b.items()}


# ------------------------------------------------------------------ modèle
def build_lora_model():
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    T = C.TRAIN
    base, proc, info = load_vlm(T["model"], T["precision"])
    if T["precision"] in ("int8", "nf4"):
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=T["grad_ckpt"])
    elif T["grad_ckpt"]:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    cfg = LoraConfig(r=T["lora_r"], lora_alpha=T["lora_alpha"], lora_dropout=T["lora_dropout"],
                     target_modules=T["target_modules"], bias="none")
    model = get_peft_model(base, cfg)
    for p in model.parameters():                       # adaptateurs en FP32 (stabilité, GradScaler)
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    wrapped = [n for n, m in model.named_modules() if hasattr(m, "lora_A")]
    assert wrapped, "Aucun module ciblé : vérifier TRAIN['target_modules']"
    assert not any(re.search("vision|visual", n) for n in wrapped), "LoRA ne doit pas toucher l'encodeur visuel"
    proc.tokenizer.padding_side = "right"
    return model, proc, info, wrapped


def check_masking(model, proc, collate, pairs):
    """Vérifie sur deux exemples que seule la légende est apprise et que la perte est finie."""
    check = collate([PairDataset(pairs)[i] for i in range(2)])
    for ids, lab, (_, cap) in zip(check["input_ids"], check["labels"], pairs[:2]):
        target = proc.tokenizer.decode(ids[lab != -100], skip_special_tokens=False)
        print(f"  cible apprise : {target!r}")
        assert cap in target and C.CFG["caption_prompt"] not in target, "masquage incorrect"
    with torch.no_grad():
        l0 = model(**to_device(check), use_cache=False).loss.item()
    print(f"Perte initiale sur ces 2 exemples : {l0:.3f} (doit être finie)")
    assert math.isfinite(l0)


def _amp():
    return torch.autocast("cuda", dtype=torch.float16) if C.HAS_CUDA else contextlib.nullcontext()


@torch.no_grad()
def dev_loss(model, loader):
    model.eval()
    tot = n = 0
    for b in loader:
        b = to_device(b)
        with _amp():
            loss = model(**b, use_cache=False).loss.float().item()
        k = int((b["labels"][:, 1:] != -100).sum())
        tot += loss * k
        n += k
    model.train()
    return tot / max(n, 1)


def train(model, proc, collate, train_refs, dev_pairs, wrapped):
    """Boucle explicite : FP16 mixte + GradScaler, accumulation, cosinus, meilleur point gardé sur dev."""
    T, out_dir = C.TRAIN, lora_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    make_loader = lambda pairs: torch.utils.data.DataLoader(
        PairDataset(pairs), batch_size=T["batch_size"], shuffle=False, collate_fn=collate,
        num_workers=T["num_workers"], pin_memory=C.HAS_CUDA)
    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in model.parameters())
    batches_per_epoch = math.ceil(len(epoch_pairs(train_refs, 0)) / T["batch_size"])
    total_steps = math.ceil(batches_per_epoch / T["grad_accum"]) * T["epochs"]
    opt = torch.optim.AdamW(params, lr=T["lr"], weight_decay=T["weight_decay"])
    sched = transformers.get_cosine_schedule_with_warmup(opt, max(1, int(T["warmup_ratio"] * total_steps)), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=C.HAS_CUDA)
    dev_loader = make_loader(dev_pairs)

    log = {"train": [], "dev": [], "config": T, "model": T["model"], "hf_id": C.CFG["models"][T["model"]]["hf_id"]}
    best = dev_loss(model, dev_loader)
    log["dev"].append({"step": 0, "loss": best})
    log["best_step"] = 0
    model.save_pretrained(out_dir)                 # point de départ (LoRA nul = modèle d'origine)
    print(f"Perte dev avant entraînement : {best:.4f} — {total_steps} mises à jour prévues")

    reset_peak()
    step, bad, stop, seen, acc = 0, 0, False, 0, []
    model.train()
    opt.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    for epoch in range(T["epochs"]):
        loader = make_loader(epoch_pairs(train_refs, epoch))
        bar = tqdm(loader, desc=f"époque {epoch + 1}/{T['epochs']}")
        for i, batch in enumerate(bar):
            batch = to_device(batch)
            with _amp():
                loss = model(**batch, use_cache=False).loss
            scaler.scale(loss / T["grad_accum"]).backward()
            acc.append(loss.item())
            seen += batch["input_ids"].shape[0]
            if (i + 1) % T["grad_accum"] and i + 1 < len(loader):
                continue
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(params, T["max_grad_norm"]).item()
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            step += 1
            log["train"].append({"step": step, "loss": float(np.mean(acc)), "lr": sched.get_last_lr()[0],
                                 "grad_norm": _nan_to_none(gnorm), "epoch": round(epoch + (i + 1) / len(loader), 4)})
            acc = []
            bar.set_postfix(perte=f"{log['train'][-1]['loss']:.3f}")
            if step % T["eval_every"] == 0 or step == total_steps:
                d = dev_loss(model, dev_loader)
                log["dev"].append({"step": step, "loss": d})
                if d < best - 1e-4:
                    best, bad = d, 0
                    log["best_step"] = step
                    model.save_pretrained(out_dir)
                else:
                    bad += 1
                print(f"  pas {step:4d} | perte dev {d:.4f} | meilleure {best:.4f} (pas {log['best_step']})")
                if bad >= T["patience"]:
                    print("Arrêt anticipé : la perte dev ne progresse plus.")
                    stop = True
                    break
        if stop:
            break
    dt = time.perf_counter() - t0
    log["stats"] = {
        "train_time_min": dt / 60, "updates": step, "samples_seen": seen, "samples_per_s": seen / dt,
        "peak_vram_gb": _nan_to_none(peak_gb()), "dev_loss_init": log["dev"][0]["loss"], "dev_loss_best": best,
        "best_step": log["best_step"], "stopped_early": stop, "trainable_params_M": n_trainable / 1e6,
        "total_params_M": n_total / 1e6, "lora_layers": len(wrapped), "n_train_images": len(train_refs),
        "n_dev": len(dev_pairs),
    }
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))
    return log


def load_lora_vlm(prec):
    """Modèle de base + adaptateur (fusionné en FP16, gardé à part en NF4/INT8)."""
    from peft import PeftModel
    base, proc, info = load_vlm(C.TRAIN["model"], prec)
    model = PeftModel.from_pretrained(base, lora_dir())
    if prec == "fp16":
        model = model.merge_and_unload()             # inférence aussi rapide que le modèle d'origine
    model.eval()
    proc.tokenizer.padding_side = "left"
    info.update(model=lora_key(), footprint_gb=round(model.get_memory_footprint() / 1e9, 3))
    return model, proc, info


def run_lora(prec, cap_names, cap_imgs, judge_imgs, judge_caps, force=False):
    """Même légendage et même jugement que les configurations d'origine, avec l'adaptateur."""
    path = C.RESULTS_DIR / f"run_{lora_key()}_{prec}.json"
    if path.exists() and not (force or C.CFG["force_rerun"]):
        print(f"↺ {path.name} déjà calculé — rechargé")
        return json.loads(path.read_text())
    model, proc, info = load_lora_vlm(prec)
    spec = C.CFG["models"][C.TRAIN["model"]]
    res = evaluate_model(model, proc, spec, info, cap_names, cap_imgs, judge_imgs, judge_caps, C.CFG["batch_size"][prec])
    path.write_text(json.dumps(res, indent=1))
    del model, proc
    free_gpu()
    return res
