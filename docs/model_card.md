# Fiche du modèle — Projet 7

## Système

| Élément | Valeur |
|---|---|
| Modèles | Qwen2-VL-2B-Instruct (`Qwen/Qwen2-VL-2B-Instruct`), SmolVLM-500M-Instruct (`HuggingFaceTB/SmolVLM-500M-Instruct`) |
| Précisions | FP16 ; INT8 (LLM.int8()) ; NF4 (4 bits, double quantification), via bitsandbytes |
| Extension | adaptateur LoRA de rang 16 sur le modèle de langue de SmolVLM-500M : 8,68 M paramètres appris sur 516,2 M (1,7 %), encodeur visuel gelé, adaptateur de 35 Mo |
| Tâches | légendage d'images en anglais ; note de 1 à 4 d'une paire image-légende (VLM-juge, score continu) |
| Matériel | Google Colab, NVIDIA Tesla T4 (15,6 Go), budget fixé à 12 Go |
| Évaluation | Flickr8k test (500 images, 5 références chacune) ; Flickr8k-Expert (1 000 paires, 3 experts) |

## Résultats (exécution du 22/12/2026)

| Configuration | Pic VRAM (Go) | CIDEr | CLIPScore | τc juge | Masse 1–4 |
|---|---|---|---|---|---|
| Qwen2-VL-2B FP16 | 4,89 | 0,942 | 0,830 | 0,481 | 99,0 % |
| Qwen2-VL-2B INT8 | 2,99 | 0,943 | 0,830 | 0,481 | 99,1 % |
| Qwen2-VL-2B NF4 | 2,00 | 1,050 | 0,816 | 0,473 | 99,7 % |
| SmolVLM-500M FP16 | 1,32 | 0,610 | 0,781 | 0,147 | 0,0 % |
| SmolVLM-500M INT8 | 0,98 | 0,616 | 0,784 | 0,066 | 0,0 % |
| SmolVLM-500M NF4 | 0,71 | 0,501 | 0,757 | 0,281 | 0,0 % |
| SmolVLM-500M + LoRA FP16 | 1,68 | 0,912 | 0,776 | 0,231 | 0,0 % |
| Références | — | humain 0,792 | humain 0,792 | experts 0,624, CLIPScore 0,539 | — |

Tableaux régénérés à chaque exécution : `results/tableau_synthese.csv` et `docs/model_card_auto.md`.

## Usage prévu

- Pré-annoter des images en anglais (par exemple des légendes pour entraîner une LoRA texte-image, option A), **avec relecture humaine**.
- Classer en moyenne des systèmes de légendage ou pré-filtrer des paires image-texte (Qwen2-VL-2B comme juge).

## Usages non prévus

- Décisions sensibles fondées sur une description automatique : médical, judiciaire, identification de personnes.
- Accessibilité sans contrôle humain.
- Note définitive d'une légende isolée : un τc de 0,48 signifie des erreurs fréquentes au cas par cas.
- SmolVLM-500M comme juge : il ne répond pas par un chiffre (masse ≈ 0 %).

## Limites connues

- Le gain de l'adaptateur LoRA porte sur le style des légendes Flickr8k (CIDEr +0,30) et non sur la fidélité à l'image (CLIPScore inchangé en FP16).
- Une seule graine d'entraînement ; résultats valables pour l'anglais, des photos du quotidien et une consigne fixe.
- Voir `docs/ethique.md`.
