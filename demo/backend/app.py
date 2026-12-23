"""API de l'interface React du Projet 7 (dossier demo/ du dépôt, lancée par notebooks/05_demo.ipynb).

Lancement :
    uvicorn app:app --host 0.0.0.0 --port 8000

Variables d'environnement :
    PROJET7_ROOT   racine du dépôt (défaut : ../.. depuis demo/backend)
    PROJET7_NO_INFERENCE=1   ne sert que les résultats (pas de torch requis)

Le frontend compilé (frontend/dist) est servi sur « / » s'il existe.
"""
import io
import json
import math
import os
import re
import threading
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import base64

from images import HEIF, ImageError, load_image, prepare_image

HERE = Path(__file__).resolve().parent


def _find_root() -> Path:
    env = os.environ.get("PROJET7_ROOT")
    if env:
        return Path(env).resolve()
    repo = HERE.parent.parent                       # demo/backend -> racine du dépôt
    if (repo / "src" / "projet7").exists():
        return repo.resolve()
    for cand in [HERE.parent / "projet7_vlm", Path.cwd() / "projet7_vlm"]:
        if cand.exists():
            return cand.resolve()
    return repo.resolve()


ROOT = _find_root()
DATA_DIR, RESULTS_DIR = ROOT / "data", ROOT / "results"

# ------------------------------------------------------------------ inférence (optionnelle)
VLM = None
INFERENCE_ERROR = None
if os.environ.get("PROJET7_NO_INFERENCE") != "1":
    try:
        import vlm as VLM  # noqa: N812
    except Exception as e:  # torch / transformers absents : l'API sert quand même les résultats
        INFERENCE_ERROR = f"{type(e).__name__}: {e}"

BASE_MODELS = ["Qwen2-VL-2B", "SmolVLM-500M"]


def _discover_adapters():
    """Adaptateurs LoRA de l'extension LoRA (notebook 03) : models/lora_<modèle>/."""
    found = {}
    for base in BASE_MODELS:
        d = ROOT / "models" / f"lora_{base}"
        if (d / "adapter_config.json").exists() and (d / "adapter_model.safetensors").exists():
            found[f"{base}-LoRA"] = (base, d)
    return found


ADAPTERS = _discover_adapters()
MODELS = list(ADAPTERS) + BASE_MODELS          # le modèle entraîné d'abord : c'est le modèle par défaut
if VLM is not None:
    for _key, (_base, _dir) in ADAPTERS.items():
        VLM.register_adapter(_key, _base, _dir)
PRECISIONS = ["fp16", "int8", "nf4"]

_lock = threading.Lock()
_cache = {"label": None, "model": None, "proc": None, "info": None}

app = FastAPI(title="Projet 7 — VLMs légers")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ utilitaires données
def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _records(df: pd.DataFrame):
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


def _read_csv(name):
    p = RESULTS_DIR / name
    if not p.exists():
        return None
    try:
        return _records(pd.read_csv(p))
    except pd.errors.EmptyDataError:          # tableau vide (ex. pas de configuration quantifiée sur CPU)
        return []


def _sanitize(x):
    if isinstance(x, dict):
        return {k: _sanitize(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_sanitize(v) for v in x]
    return _clean(x)


def _read_json(name):
    p = RESULTS_DIR / name
    return _sanitize(json.loads(p.read_text())) if p.exists() else None


def _lora_judge():
    """Effet de l'entraînement sur le VLM-juge (τc, FP16), lu dans tableau_lora_tests.csv (notebook 04)."""
    rows = _read_csv("tableau_lora_tests.csv") or []
    row = next((r for r in rows if r.get("métrique") == "τc du juge" and r.get("précision") == "fp16"), None) \
        or next((r for r in rows if r.get("métrique") == "τc du juge"), None)
    if not row:
        return None
    nums = [float(x.replace("−", "-")) for x in re.findall(r"[-+−]?\d+(?:\.\d+)?", str(row.get("Δ IC95", "")))]
    return {"avant": row.get("avant"), "apres": row.get("après"), "delta": row.get("Δ"), "ci": row.get("Δ IC95"),
            "base_better": len(nums) == 2 and nums[1] < 0}


def _find(name):
    if not DATA_DIR.exists():
        return None
    hits = [p for p in DATA_DIR.rglob(name) if "__MACOSX" not in p.parts]
    return hits[0] if hits else None


_data_cache = {}


def _flickr():
    """Index des légendes Flickr8k et dossier des images (chargé une fois)."""
    if "img_dir" in _data_cache:
        return _data_cache
    caption_by_id, refs = {}, defaultdict(list)
    tok = _find("Flickr8k.token.txt")
    if tok:
        for line in tok.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                cid, cap = line.split("\t", 1)
                caption_by_id[cid.strip()] = cap.strip()
                refs[cid.split("#")[0]].append(cap.strip())
    jpg = next((p for p in DATA_DIR.rglob("*.jpg") if "__MACOSX" not in p.parts), None) if DATA_DIR.exists() else None
    _data_cache.update(caption_by_id=caption_by_id, refs=refs, img_dir=jpg.parent if jpg else None)
    return _data_cache


def _runs():
    runs = {}
    for m in MODELS:
        for p in PRECISIONS:
            f = RESULTS_DIR / f"run_{m}_{p}.json"
            if f.exists():
                runs[f"{m}|{p}"] = json.loads(f.read_text())
    return runs


# ------------------------------------------------------------------ routes
@app.get("/api/health")
def health():
    gpu = None
    if VLM is not None and VLM.HAS_CUDA:
        try:
            import torch
            p = torch.cuda.get_device_properties(0)
            gpu = {"name": p.name, "vram_gb": round(p.total_memory / 1e9, 1)}
        except Exception:
            gpu = {"name": "GPU", "vram_gb": None}
    return {
        "ok": True,
        "inference": VLM is not None,
        "inference_error": INFERENCE_ERROR,
        "gpu": gpu,
        "loaded": _cache["label"],
        "root": str(ROOT),
        "has_results": (RESULTS_DIR / "tableau_efficacite.csv").exists(),
        "has_images": _flickr()["img_dir"] is not None,
        "models": MODELS,
        "precisions": PRECISIONS,
        "vram_budget_gb": 12.0,
        "heif": HEIF,
        "adapters": {k: str(d) for k, (_, d) in ADAPTERS.items()},
        "default_model": next(iter(ADAPTERS), None),
        "lora_judge": _lora_judge(),
    }


def _get_model(model: str, precision: str):
    if model not in MODELS or precision not in PRECISIONS:
        raise HTTPException(400, "Configuration inconnue")
    if VLM is None:
        raise HTTPException(503, f"Inférence indisponible sur ce serveur ({INFERENCE_ERROR or 'désactivée'})")
    if precision != "fp16" and not VLM.HAS_CUDA:
        raise HTTPException(400, "INT8 et NF4 (bitsandbytes) nécessitent un GPU")
    label = f"{model}|{precision}"
    loaded_now = None
    if _cache["label"] != label:
        _cache.update(label=None, model=None, proc=None, info=None)
        VLM.free_gpu()
        m, p, info = VLM.load_vlm(model, precision)
        _cache.update(label=label, model=m, proc=p, info=info)
        loaded_now = info["load_s"]
    return _cache["model"], _cache["proc"], VLM.CFG["models"][model], loaded_now


async def _read_image(image: UploadFile):
    """Lecture robuste (EXIF, transparence, 16 bits, HEIC…) puis réduction à 448 px comme le notebook."""
    data = await image.read()
    try:
        raw = load_image(data)
    except ImageError as e:
        raise HTTPException(400, f"{image.filename} : {e}")
    img = prepare_image(raw, 448)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    seen = {"orig_w": raw.width, "orig_h": raw.height, "w": img.width, "h": img.height,
            "jpeg": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}
    return img, seen


@app.post("/api/caption")
async def caption(image: UploadFile = File(...), model: str = Form(...), precision: str = Form(...)):
    img, seen = await _read_image(image)
    with _lock:
        m, proc, spec, load_s = _get_model(model, precision)
        VLM.reset_peak(); VLM.sync(); t0 = time.perf_counter()
        caps, ntok = VLM.caption_images(m, proc, spec, [img], 1, VLM.CFG["max_new_tokens"])
        VLM.sync(); dt = time.perf_counter() - t0
        return {"model": model, "precision": precision, "caption": caps[0], "n_tokens": ntok,
                "seconds": round(dt, 3), "peak_vram_gb": _clean(VLM.peak_gb()),
                "load_s": load_s, "footprint_gb": _cache["info"]["footprint_gb"], "seen": seen}


@app.post("/api/judge")
async def judge(image: UploadFile = File(...), caption: str = Form(...),
                model: str = Form(...), precision: str = Form(...)):
    caption = caption.strip()
    if not caption:
        raise HTTPException(400, "Légende vide")
    img, seen = await _read_image(image)
    with _lock:
        m, proc, spec, load_s = _get_model(model, precision)
        VLM.reset_peak(); VLM.sync(); t0 = time.perf_counter()
        s, mass, dist = VLM.judge_pairs(m, proc, spec, [img], [caption], 1)
        VLM.sync(); dt = time.perf_counter() - t0
        peak = VLM.peak_gb()
        cs = VLM.clip_score([img], [caption])[0]
        return {"model": model, "precision": precision, "score": s[0], "digit_mass": mass[0],
                "dist": dist[0], "clipscore": cs, "seconds": round(dt, 3), "peak_vram_gb": _clean(peak),
                "load_s": load_s, "footprint_gb": _cache["info"]["footprint_gb"], "seen": seen}


@app.get("/api/results")
def results():
    """Tableaux CSV produits par notebooks/04_evaluation.ipynb."""
    out = {
        "efficacite": _read_csv("tableau_efficacite.csv"),
        "qualite": _read_csv("tableau_qualite_legendes.csv"),
        "fidelite": _read_csv("tableau_fidelite_quantification.csv"),
        "correlation": _read_csv("tableau_correlation_humains.csv"),
        "synthese": _read_csv("tableau_synthese.csv"),
        "lora": _read_csv("tableau_lora.csv"),
        "lora_tests": _read_csv("tableau_lora_tests.csv"),
        "lora_log": _read_json("lora_train_log.json"),
    }
    cfg = ROOT / "configs" / "config.json"
    out["config"] = json.loads(cfg.read_text()) if cfg.exists() else None
    return out


@app.get("/api/explorer/captions")
def explorer_captions(offset: int = 0, limit: int = 12, q: str = ""):
    """Légendes des 6 configurations pour les images du sous-ensemble (notebook 04)."""
    runs = _runs()
    sub = DATA_DIR / "subset_caption.txt"
    names = sub.read_text().split() if sub.exists() else sorted({n for r in runs.values() for n in r["captions"]})
    refs = _flickr()["refs"]
    rows = []
    for n in names:
        caps = {lab: r["captions"].get(n) for lab, r in runs.items()}
        if q:
            blob = " ".join([*(c or "" for c in caps.values()), *refs.get(n, [])]).lower()
            if q.lower() not in blob:
                continue
        rows.append({"image": n, "refs": refs.get(n, [])[:5], "captions": caps})
    return {"total": len(rows), "configs": list(runs), "items": rows[offset:offset + limit]}


@app.get("/api/explorer/judge")
def explorer_judge(config: str = "", sort: str = "desaccord", level: int = 0, offset: int = 0, limit: int = 12):
    """Paires Flickr8k-Expert : note des experts vs score du VLM-juge (notebook 04)."""
    runs = _runs()
    sub = DATA_DIR / "subset_judge.csv"
    if not sub.exists() or not runs:
        return {"total": 0, "configs": list(runs), "items": []}
    config = config if config in runs else next(iter(runs))
    df = pd.read_csv(sub)
    df["caption"] = df["caption_id"].str.strip().map(_flickr()["caption_by_id"])
    df["human"] = df[["e1", "e2", "e3"]].mean(axis=1)
    r = runs[config]
    df["vlm"] = r["judge_scores"][:len(df)]
    df["mass"] = r["judge_digit_mass"][:len(df)]
    df["dist"] = r["judge_dist"][:len(df)]
    df["ecart"] = df["vlm"] - df["human"]
    if level in (1, 2, 3, 4):
        df = df[df["human"].round().clip(1, 4) == level]
    if sort == "desaccord":
        df = df.reindex(df["ecart"].abs().sort_values(ascending=False).index)
    elif sort == "sous-note":
        df = df.sort_values("ecart")
    elif sort == "sur-note":
        df = df.sort_values("ecart", ascending=False)
    page = df.iloc[offset:offset + limit]
    items = [{"image": x.image, "caption": x.caption, "experts": [int(x.e1), int(x.e2), int(x.e3)],
              "human": x.human, "vlm": x.vlm, "mass": x.mass, "dist": x.dist} for x in page.itertuples()]
    return {"total": int(len(df)), "config": config, "configs": list(runs), "items": items}


@app.get("/api/images/{name}")
def image(name: str):
    img_dir = _flickr()["img_dir"]
    safe = Path(name).name
    if img_dir is None or safe != name or not safe.lower().endswith(".jpg"):
        raise HTTPException(404)
    p = img_dir / safe
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "max-age=86400"})


@app.get("/api/examples")
def examples(n: int = 12):
    sub = DATA_DIR / "subset_caption.txt"
    names = sub.read_text().split()[:n] if sub.exists() else []
    return {"images": names if _flickr()["img_dir"] else []}


# ------------------------------------------------------------------ frontend compilé
DIST = HERE.parent / "frontend" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="front")
