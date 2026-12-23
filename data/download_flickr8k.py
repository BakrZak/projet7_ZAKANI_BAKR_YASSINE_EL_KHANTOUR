"""Télécharge Flickr8k et Flickr8k-Expert dans data/ (≈ 1 Go d'images + 2 Mo de textes).

usage : python data/download_flickr8k.py
Les fichiers téléchargés ne doivent jamais être ajoutés à Git (voir .gitignore et data/README.md).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from projet7 import data as D  # noqa: E402

if __name__ == "__main__":
    D.download_flickr8k()
    ds = D.load_flickr8k()
    D.save_subsets(ds)
    print(f"{len(ds.available)} images, {len(ds.test_images)} images de test, {len(ds.expert)} paires expertes")
    print("Sous-ensembles écrits : data/subset_caption.txt, data/subset_judge.csv")
