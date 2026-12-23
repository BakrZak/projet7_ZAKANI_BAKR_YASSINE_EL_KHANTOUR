"""Métriques : qualité des légendes (BLEU, METEOR, ROUGE-L, CIDEr, CLIPScore) et accord avec les experts."""
import re

import numpy as np
import torch
from scipy.stats import kendalltau, pearsonr, spearmanr

from . import config as C

# ------------------------------------------------------------------ légendage
try:
    import nltk
    from nltk.translate.meteor_score import meteor_score
    for _pkg in ["wordnet", "omw-1.4"]:
        nltk.download(_pkg, quiet=True)
except Exception:          # NLTK absent : METEOR indisponible (signalé à l'appel)
    meteor_score = None

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge


def tok(s: str) -> str:
    """Tokenisation commune : minuscules, ponctuation retirée."""
    return " ".join(re.findall(r"[a-z0-9]+", s.lower())) or "empty"


def boot_ci(x, n=1000, seed=0):
    """IC 95 % de la moyenne par bootstrap (rééchantillonnage des images)."""
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    means = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def caption_metrics(hyps: dict, gts: dict) -> dict:
    """hyps : {image: légende}, gts : {image: [références]} → métriques corpus + CIDEr par image."""
    keys = list(hyps)
    G = {k: [tok(r) for r in gts[k]] for k in keys}
    H = {k: [tok(hyps[k])] for k in keys}
    bleu, _ = Bleu(4).compute_score(G, H)
    cider, cider_img = Cider().compute_score(G, H)
    rouge, _ = Rouge().compute_score(G, H)
    if meteor_score is None:
        raise ImportError("pip install nltk (METEOR)")
    meteor_img = [meteor_score([g.split() for g in G[k]], H[k][0].split()) for k in keys]
    return {"BLEU-1": bleu[0], "BLEU-4": bleu[3], "METEOR": float(np.mean(meteor_img)), "ROUGE-L": rouge,
            "CIDEr": cider, "_cider_img": np.asarray(cider_img),
            "len_mots": float(np.mean([len(hyps[k].split()) for k in keys]))}


def bleu4_between(a: dict, b: dict, names) -> float:
    """BLEU-4 de b en prenant a comme unique référence (fidélité d'une version quantifiée au FP16)."""
    G = {n: [tok(a[n])] for n in names}
    H = {n: [tok(b[n])] for n in names}
    return Bleu(4).compute_score(G, H)[0][3]


# ------------------------------------------------------------------ CLIPScore
_clip = {"model": None, "proc": None}


def _load_clip():
    if _clip["model"] is None:
        from transformers import CLIPModel, CLIPProcessor
        dtype = torch.float16 if C.HAS_CUDA else torch.float32
        _clip["model"] = CLIPModel.from_pretrained(C.CFG["clip_id"], torch_dtype=dtype).to(C.DEVICE).eval()
        _clip["proc"] = CLIPProcessor.from_pretrained(C.CFG["clip_id"])
    return _clip["model"], _clip["proc"]


@torch.inference_mode()
def clip_score(images, texts, bs=64):
    """CLIPScore = 2,5 × max(cos(image, texte), 0) (Hessel et al., 2021), CLIP ViT-B/32."""
    model, proc = _load_clip()
    out = []
    for i in range(0, len(images), bs):
        inp = proc(text=texts[i:i + bs], images=images[i:i + bs], return_tensors="pt",
                   padding=True, truncation=True, max_length=77).to(C.DEVICE)
        inp["pixel_values"] = inp["pixel_values"].to(model.dtype)
        o = model(**inp)
        im = torch.nn.functional.normalize(o.image_embeds.float(), dim=-1)
        tx = torch.nn.functional.normalize(o.text_embeds.float(), dim=-1)
        out += (2.5 * (im * tx).sum(-1).clamp_min(0)).tolist()
    return np.asarray(out)


def free_clip():
    _clip.update(model=None, proc=None)


# ------------------------------------------------------------------ accord avec les experts
def tau_c(a, b):
    return kendalltau(a, b, variant="c")[0]


def boot_tau(s, h, n=500, seed=0):
    """IC 95 % de τc par bootstrap (rééchantillonnage des paires)."""
    r = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = r.integers(0, len(s), len(s))
        vals.append(tau_c(s[idx], h[idx]))
    return np.percentile(vals, [2.5, 97.5])


def boot_dtau(after, before, human, n=500, seed=0):
    """IC 95 % de la variation de τc entre deux juges notés sur les mêmes paires."""
    r, vals = np.random.default_rng(seed), []
    for _ in range(n):
        i = r.integers(0, len(human), len(human))
        vals.append(tau_c(after[i], human[i]) - tau_c(before[i], human[i]))
    return np.percentile(vals, [2.5, 97.5])


def corr_row(name, s, human, extra=None):
    s = np.asarray(s, float)
    lo, hi = boot_tau(s, human)
    return {"méthode": name, "Kendall τc": tau_c(s, human), "τc IC95 bas": lo, "τc IC95 haut": hi,
            "Spearman ρ": spearmanr(s, human)[0], "Pearson r": pearsonr(s, human)[0], **(extra or {})}


def human_agreement(judge_df):
    """Plafond humain : chaque expert comparé à la moyenne des deux autres (leave-one-expert-out)."""
    ex = judge_df[["e1", "e2", "e3"]].to_numpy(float)
    loo = [tau_c(ex[:, k], np.delete(ex, k, 1).mean(1)) for k in range(3)]
    return {"méthode": "Humain (1 expert vs 2 autres)", "Kendall τc": float(np.mean(loo)),
            "τc IC95 bas": float(np.min(loo)), "τc IC95 haut": float(np.max(loo))}


def wrap(s, w=38):
    """Coupe une légende en lignes pour les figures."""
    words, lines, cur = s.split(), [], ""
    for x in words:
        if len(cur) + len(x) > w:
            lines.append(cur)
            cur = x
        else:
            cur = (cur + " " + x).strip()
    return "\n".join(lines + [cur])
