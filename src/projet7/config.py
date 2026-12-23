"""Configuration unique des expériences, chemins du dépôt et utilitaires communs.

Tous les notebooks importent ce module : une valeur changée ici vaut pour tout le projet.
Les notebooks peuvent aussi modifier CFG à la volée (ex. CFG["force_rerun"] = True).
"""
import json
import os
import random
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ chemins
def _find_root() -> Path:
    """Racine du dépôt : variable PROJET7_ROOT, sinon le dossier qui contient src/projet7."""
    env = os.environ.get("PROJET7_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    return here.parents[2]          # src/projet7/config.py -> racine


ROOT = _find_root()
DATA_DIR = ROOT / "data"            # images et textes Flickr8k (jamais versionnés)
RESULTS_DIR = ROOT / "results"      # tableaux CSV, figures, sorties brutes run_*.json
CONFIG_DIR = ROOT / "configs"       # paramètres des expériences
DOCS_DIR = ROOT / "docs"            # fiche du modèle, licences, éthique
MODELS_DIR = ROOT / "models"        # adaptateur LoRA (jamais versionné)
for _d in (DATA_DIR, RESULTS_DIR, CONFIG_DIR, DOCS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ matériel
HAS_CUDA = torch.cuda.is_available()
DEVICE = "cuda" if HAS_CUDA else "cpu"

# ------------------------------------------------------------------ expériences
QUICK = os.environ.get("P7_QUICK", "0") == "1"   # essai rapide : 100 images, 300 paires

CFG = {
    "seed": 42,
    "n_caption": 100 if QUICK else 500,     # images de test Flickr8k à légender
    "n_judge": 300 if QUICK else 1000,      # paires (image, légende) notées par des experts
    "image_size": 448,                      # côté max des images avant le VLM
    "max_new_tokens": 40,
    "batch_size": {"fp16": 8, "int8": 8, "nf4": 8},
    "precisions": ["fp16", "int8", "nf4"],
    "models": {
        "Qwen2-VL-2B": {"hf_id": "Qwen/Qwen2-VL-2B-Instruct", "nested_images": False},
        "SmolVLM-500M": {"hf_id": "HuggingFaceTB/SmolVLM-500M-Instruct", "nested_images": True},
    },
    "clip_id": "openai/clip-vit-base-patch32",
    "vram_budget_gb": 12.0,
    "force_rerun": False,
    "caption_prompt": "Describe this image in one short sentence.",
    # Échelle reprise mot pour mot du protocole Flickr8k-Expert (Hodosh et al., 2013)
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

# Extension LoRA légère (notebook 03, partie B) : seuls des adaptateurs de rang 16 sont appris,
# le VLM reste gelé (≈ 1,7 % des paramètres de SmolVLM-500M).
TRAIN = {
    "model": "SmolVLM-500M",          # ou "Qwen2-VL-2B" : precision="nf4", grad_ckpt=True, batch_size=4, grad_accum=4
    "precision": "fp16",              # précision du modèle de base gelé : "fp16" (LoRA) ou "nf4" (QLoRA)
    "epochs": 1 if QUICK else 2,
    "captions_per_image": 1,          # légendes de référence tirées par image et par époque (1 à 5)
    "batch_size": 8, "grad_accum": 2, # lot effectif = 16 paires
    "lr": 2e-4, "warmup_ratio": 0.05, "weight_decay": 0.0, "max_grad_norm": 1.0,
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    # LoRA sur le modèle de langue seulement : tout module dont le nom contient « vision » ou « visual » est exclu
    "target_modules": r"^(?!.*(vision|visual)).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
    "grad_ckpt": False,
    "n_train_max": 300 if QUICK else None,   # None = tout le split train ; un entier = petit échantillon
    "n_dev": 50 if QUICK else 250,
    "eval_every": 10 if QUICK else 50,       # mises à jour entre deux mesures sur dev
    "patience": 4,                           # arrêt après 4 mesures dev sans amélioration
    "eval_precisions": ["fp16", "nf4"] if HAS_CUDA else ["fp16"],
    "num_workers": 2,
    "force_retrain": False,
}

# Couleurs fixes par précision (même couleur = même précision dans toutes les figures)
PREC_COLOR = {"fp16": "#257de0", "int8": "#f47230", "nf4": "#00b894"}
GRAY = "#8c8c8c"


def set_seed(seed: int = CFG["seed"]):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_configs():
    """Écrit configs/config.json et configs/config_lora.json (paramètres réellement utilisés)."""
    (CONFIG_DIR / "config.json").write_text(json.dumps(CFG, indent=2, ensure_ascii=False))
    (CONFIG_DIR / "config_lora.json").write_text(json.dumps(TRAIN, indent=2, ensure_ascii=False))


def setup_plots():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True, "font.size": 10})


def describe_env():
    import transformers
    transformers.logging.set_verbosity_error()
    print(f"torch {torch.__version__} | transformers {transformers.__version__} | racine : {ROOT}")
    if HAS_CUDA:
        p = torch.cuda.get_device_properties(0)
        print(f"GPU : {p.name} | VRAM totale : {p.total_memory / 1e9:.1f} Go")
    else:
        print("Aucun GPU détecté : seules les versions FP16/FP32 sur CPU tourneront (très lent). Activez un GPU T4.")
