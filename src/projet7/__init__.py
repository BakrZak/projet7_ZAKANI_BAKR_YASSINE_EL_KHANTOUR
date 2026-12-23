"""Projet 7 — VLMs légers pour légender ou juger des images.

Modules :
    config   configuration des expériences et chemins du dépôt
    data     Flickr8k et Flickr8k-Expert
    vlm      chargement FP16 / INT8 / NF4, légendage, VLM-juge
    metrics  BLEU, METEOR, ROUGE-L, CIDEr, CLIPScore, Kendall τc, bootstrap
    lora     extension LoRA légère (VLM gelé, ≈ 1,7 % des paramètres)
    demo     démo Gradio et lancement de l'interface React
"""
__version__ = "1.0.0"
