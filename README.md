# Projet 7 — VLMs légers pour légender ou juger des images

**Équipe :** Bakr ZAKANI · Yassine EL KHANTOUR
**Module :** IA générative visuelle · Google Colab (GPU T4, budget ≤ 12 Go de VRAM)

Nous comparons deux petits modèles vision-langage, **Qwen2-VL-2B-Instruct** et **SmolVLM-500M-Instruct**, en précision normale (**FP16**), **8 bits** (INT8, LLM.int8()) et **4 bits** (NF4), sur les mêmes images de Flickr8k et pour deux tâches :

1. **légender** une image ;
2. **juger** une légende sur l'échelle 1–4 de Flickr8k-Expert, et comparer ce jugement à celui d'**experts humains** (option B du sujet).

En extension, un adaptateur **LoRA léger** (VLM gelé, 1,7 % des paramètres) spécialise SmolVLM-500M sur le style des légendes Flickr8k.

## Résultats principaux

Exécution complète du 22/12/2026 sur un GPU Tesla T4 (500 images de test, 1 000 paires expertes).

| Configuration | Poids (Go) | Pic VRAM (Go) | s / image | CIDEr | CLIPScore | τc juge |
|---|---|---|---|---|---|---|
| Qwen2-VL-2B FP16 | 4,42 | 4,89 | 0,274 | 0,942 | 0,830 | 0,481 |
| Qwen2-VL-2B INT8 | 2,45 | 2,99 | 0,717 | 0,943 | 0,830 | 0,481 |
| Qwen2-VL-2B NF4 | 1,46 | 2,00 | 0,306 | 1,050 | 0,816 | 0,473 |
| SmolVLM-500M FP16 | 1,02 | 1,32 | 0,231 | 0,610 | 0,781 | 0,147\* |
| SmolVLM-500M INT8 | 0,60 | 0,98 | 0,732 | 0,616 | 0,784 | 0,066\* |
| SmolVLM-500M NF4 | 0,40 | 0,71 | 0,340 | 0,501 | 0,757 | 0,281\* |
| SmolVLM-500M + LoRA FP16 | 1,02 | 1,68 | 0,166 | 0,912 | 0,776 | 0,231\* |
| *Références* | | | | *humain 0,792* | *humain 0,792* | *experts 0,624 · CLIPScore 0,539* |

\* Masse ≈ 0 % sur les chiffres 1–4 : SmolVLM ne répond pas par un chiffre, son τc n'est pas interprétable.

- **Quantification** : le NF4 divise la mémoire des poids par 3 et ne coûte que 12 à 47 % de temps ; l'INT8 ne change pas la qualité mais ralentit l'inférence de 2,6 à 3,2 fois.
- **Taille** : sans adaptation, Qwen2-VL-2B devance SmolVLM-500M de 0,33 point de CIDEr et de 0,05 de CLIPScore.
- **VLM-juge** : Qwen2-VL-2B atteint 77 % de l'accord entre experts (τc 0,481 contre 0,624), sans dépasser CLIPScore (0,539) ; le NF4 ne le dégrade pas.
- **Extension LoRA** : +0,30 de CIDEr pour SmolVLM-500M (70 % des images améliorées, p < 0,001) mais CLIPScore inchangé en FP16 : le gain porte sur le style des légendes, pas sur la lecture de l'image.

Détails : `report/` (rapport et soutenance) et `results/`.

## Démarrer

**Sur Google Colab** (recommandé) :
1. Pousser ce dépôt sur GitHub, puis remplacer `REPO_URL` dans la première cellule de chaque notebook par son adresse.
2. Ouvrir `notebooks/01_donnees.ipynb` dans Colab (*Fichier → Ouvrir un notebook → GitHub*), choisir *Exécution → Modifier le type d'exécution → GPU T4*.
3. Exécuter les notebooks **dans l'ordre**. Chacun clone le dépôt, installe `requirements.txt` et reprend les sorties déjà calculées.

| Notebook | Rôle |
|---|---|
| `01_donnees.ipynb` | téléchargement de Flickr8k (≈ 1 Go), sous-ensembles, statistiques, exemples |
| `02_baseline.ipynb` | les deux VLM en FP16, plafond humain, CLIPScore |
| `03_modele.ipynb` | A : INT8 et NF4 · B : extension LoRA légère |
| `04_evaluation.ipynb` | tableaux, figures, tests statistiques, exemples visuels |
| `05_demo.ipynb` | démo Gradio et interface React |

Toutes les sorties sont sauvegardées au fur et à mesure dans `results/` : relancer un notebook reprend là où il s'était arrêté, tant que la session Colab est ouverte. À la fin de la session, `/content` est effacé ; seul l'adaptateur LoRA est copié sur Google Drive.

Essai rapide (100 images, 300 paires, LoRA sur 300 images) : `P7_QUICK=1` dans l'environnement, ou `C.CFG` / `C.TRAIN` modifiés en tête de notebook.

**En local** (GPU NVIDIA requis pour INT8 et NF4) :

```bash
git clone <url-du-dépôt> && cd projet7-vlm-legers
pip install -r requirements.txt
python data/download_flickr8k.py
jupyter lab notebooks/
```

## Organisation du dépôt

```
README.md               présentation, installation, résultats principaux
requirements.txt        dépendances Python
notebooks/              01_donnees → 05_demo, à exécuter dans l'ordre
src/projet7/            code réutilisable : config, data, vlm, metrics, lora, demo
configs/                config.json (expériences) et config_lora.json (extension LoRA)
data/                   script de téléchargement et fiche des données (aucune image versionnée)
results/                tableaux et figures ; execution_2026-12-22/ = chiffres du rapport
demo/                   interface React + FastAPI, captures, script de la vidéo
report/                 rapport final (PDF) et support de soutenance (PPTX)
docs/                   licences, fiche du modèle, réflexion éthique
```

Ne sont jamais versionnés (voir `.gitignore`) : les images Flickr8k, les poids et l'adaptateur LoRA (`models/`), les sorties brutes `results/run_*.json`.

## Correspondance avec le sujet

| Consigne | Où |
|---|---|
| Deux petits VLM sur le même jeu d'images | notebooks 02 et 03 : mêmes 500 images, mêmes 1 000 paires |
| Précision normale, 8 bits et 4 bits | notebook 03, partie A ; tableaux du notebook 04 |
| Option B : jugement du VLM contre jugement humain | notebook 04, §4.5 (Kendall τc, Flickr8k-Expert) |
| Flickr8k, sous-ensemble de 500 à 2 000 images | 500 images de test + 1 000 paires expertes |
| Pas d'affinage complet du VLM | inférence pour tout le cœur du projet ; extension LoRA : VLM gelé, 1,7 % des paramètres |
| Colab, ≤ 12 Go de VRAM | pic maximal mesuré : 4,89 Go (3,74 Go pendant l'entraînement LoRA) |
| Mesures chiffrées et exemples visuels | notebook 04 : IC 95 %, tests de Wilcoxon, figures d'exemples et catalogue d'erreurs |
| Démo : image → légende ou score, choix de la quantification | notebook 05 et `demo/` |
| Bonus option A : légendes pour entraîner une LoRA texte-image | `results/lora_captions/metadata.jsonl` (notebook 04, §4.8) |

## Travail en équipe

| Membre | Contributions |
|---|---|
| Bakr ZAKANI | *à compléter* |
| Yassine EL KHANTOUR | *à compléter* |

Les tâches sont suivies dans les *issues* GitHub, et chaque commit décrit précisément son changement.

## Références

Hodosh et al. (2013), *Flickr8k* · Wang et al. (2024), *Qwen2-VL* · Marafioti et al. (2025), *SmolVLM* · Dettmers et al. (2022), *LLM.int8()* · Dettmers et al. (2023), *QLoRA* · Hu et al. (2022), *LoRA* · Vedantam et al. (2015), *CIDEr* · Hessel et al. (2021), *CLIPScore* · Liu et al. (2023), *G-Eval*. Liste complète dans le rapport.
