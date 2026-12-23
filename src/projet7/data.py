"""Flickr8k et Flickr8k-Expert : téléchargement, lecture, sous-ensembles d'évaluation, prétraitement."""
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from . import config as C

# Miroir public du jeu Flickr8k original (≈ 1 Go d'images + 2 Mo de textes)
BASE_URL = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/"
ARCHIVES = ["Flickr8k_text.zip", "Flickr8k_Dataset.zip"]

IMG_DIR: Path | None = None     # fixé par load_flickr8k()


def _download(url: str, dst: Path):
    if dst.exists():
        return
    tmp = dst.with_suffix(".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        with tqdm(total=total, unit="B", unit_scale=True, desc=dst.name) as bar:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dst)


def download_flickr8k(data_dir: Path = C.DATA_DIR):
    """Télécharge et extrait les deux archives (une seule fois)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES:
        zpath, marker = data_dir / name, data_dir / f".{name}.extracted"
        if not marker.exists():
            _download(BASE_URL + name, zpath)
            with zipfile.ZipFile(zpath) as z:
                z.extractall(data_dir)
            marker.touch()
            zpath.unlink()          # on ne garde que les fichiers extraits
    print("Données prêtes dans", data_dir.resolve())


def find_file(name: str, data_dir: Path = C.DATA_DIR) -> Path:
    hits = [p for p in data_dir.rglob(name) if "__MACOSX" not in p.parts]
    if not hits:
        raise FileNotFoundError(f"{name} introuvable dans {data_dir} : lancez data/download_flickr8k.py")
    return hits[0]


@dataclass
class Flickr8k:
    img_dir: Path
    available: set
    caption_by_id: dict            # "image.jpg#k" -> légende
    refs: dict                     # image -> [5 légendes]
    test_images: list
    expert: pd.DataFrame           # toutes les paires expertes
    cap_names: list                # sous-ensemble légendage
    judge_df: pd.DataFrame         # sous-ensemble jugement
    extra: dict = field(default_factory=dict)

    @property
    def human_scores(self) -> np.ndarray:
        return self.judge_df["human"].to_numpy(float)


def load_flickr8k(cfg: dict = C.CFG, data_dir: Path = C.DATA_DIR) -> Flickr8k:
    """Lit les légendes, les annotations expertes et tire les sous-ensembles (graine fixe)."""
    global IMG_DIR
    token_file = find_file("Flickr8k.token.txt", data_dir)
    expert_file = find_file("ExpertAnnotations.txt", data_dir)
    test_file = find_file("Flickr_8k.testImages.txt", data_dir)
    img_dir = next(p for p in data_dir.rglob("*.jpg") if "__MACOSX" not in p.parts).parent
    IMG_DIR = img_dir
    load_image.cache_clear()
    available = {p.name for p in img_dir.glob("*.jpg")}

    caption_by_id, refs = {}, defaultdict(list)
    for line in token_file.read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        cid, cap = line.split("\t", 1)
        caption_by_id[cid.strip()] = cap.strip()
        img = cid.split("#")[0]
        if img in available:
            refs[img].append(cap.strip())

    test_images = [l.strip() for l in test_file.read_text().splitlines()
                   if l.strip() in available and len(refs.get(l.strip(), [])) >= 5]

    expert = pd.read_csv(expert_file, sep="\t", header=None, names=["image", "caption_id", "e1", "e2", "e3"])
    expert["caption"] = expert["caption_id"].str.strip().map(caption_by_id)
    expert = expert.dropna(subset=["caption"])
    expert = expert[expert["image"].isin(available)].reset_index(drop=True)
    expert["human"] = expert[["e1", "e2", "e3"]].mean(axis=1)
    expert["own_caption"] = expert["caption_id"].str.split("#").str[0] == expert["image"]

    rng = np.random.default_rng(cfg["seed"])
    cap_names = sorted(rng.choice(test_images, size=min(cfg["n_caption"], len(test_images)), replace=False).tolist())
    judge_df = expert.sample(n=min(cfg["n_judge"], len(expert)), random_state=cfg["seed"]).reset_index(drop=True)
    return Flickr8k(img_dir, available, caption_by_id, dict(refs), test_images, expert, cap_names, judge_df)


@lru_cache(maxsize=4096)
def load_image(name: str) -> Image.Image:
    """Image RGB, côté max = CFG['image_size'] (bicubique, ratio conservé)."""
    if IMG_DIR is None:
        raise RuntimeError("Appelez d'abord data.load_flickr8k()")
    im = Image.open(IMG_DIR / name).convert("RGB")
    im.thumbnail((C.CFG["image_size"], C.CFG["image_size"]), Image.BICUBIC)
    return im


def eval_images(ds: Flickr8k):
    """Images et légendes utilisées par toutes les configurations (identiques d'un notebook à l'autre)."""
    cap_imgs = [load_image(n) for n in tqdm(ds.cap_names, desc="images légendage")]
    judge_imgs = [load_image(n) for n in tqdm(ds.judge_df["image"], desc="images jugement")]
    return cap_imgs, judge_imgs, ds.judge_df["caption"].tolist()


def save_subsets(ds: Flickr8k, data_dir: Path = C.DATA_DIR):
    (data_dir / "subset_caption.txt").write_text("\n".join(ds.cap_names))
    ds.judge_df[["image", "caption_id", "e1", "e2", "e3"]].to_csv(data_dir / "subset_judge.csv", index=False)
