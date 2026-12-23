# Démonstration interactive

On charge une image pour obtenir **une légende ou un score de 1 à 4**, avec le **choix du modèle et du niveau de quantification** (FP16, INT8, NF4). Le modèle adapté par LoRA (`SmolVLM-500M-LoRA`, notebook 03) est présélectionné s'il existe ; les modèles d'origine restent disponibles pour comparer.

| Onglet | Contenu |
|---|---|
| **Démo** | image → légende, ou score 1–4 d'une légende ; plusieurs configurations lancées à la suite ; temps, pic de VRAM, distribution p(1..4), masse sur les chiffres, CLIPScore |
| **Résultats** | conclusions chiffrées, mémoire et vitesse, qualité contre mémoire, τc du juge avec IC 95 %, extension LoRA |
| **Explorateur** | légendes des 8 configurations image par image ; paires où le juge et les experts divergent le plus |
| **Méthode** | modèles, quantification, score continu, limites |

## Lancer

**Depuis Colab** : `notebooks/05_demo.ipynb`, cellule « Interface React ». Elle démarre le serveur dans un processus séparé et affiche le lien d'accès. La version Gradio, plus simple, est dans la cellule précédente.

**En local** :

```bash
pip install -r demo/backend/requirements.txt
cd demo/backend && uvicorn app:app --port 8000     # sert l'API et l'interface compilée (frontend/dist)
```

Le serveur lit les tableaux de `results/`, les sous-ensembles de `data/` et l'adaptateur de `models/` à la racine du dépôt (variable `PROJET7_ROOT` pour un autre dossier).

**Modifier l'interface** : `cd demo/frontend && npm install && npm run dev` (développement) ou `npm run build` (régénère `frontend/dist`).

## Fichiers

```
backend/app.py         API FastAPI (santé, légende, jugement, résultats, explorateur)
backend/vlm.py         chargement des modèles et inférence (mêmes fonctions que src/projet7/vlm.py)
backend/images.py      lecture robuste des images : EXIF, transparence, PNG 16 bits, CMJN, HEIC, fichiers abîmés
backend/test_images.py 17 cas de test : python test_images.py (et --api pour tester l'API sans GPU)
frontend/              interface React + Vite ; frontend/dist = version compilée servie par le backend
captures/              captures d'écran de l'interface en fonctionnement sur Colab
SCRIPT_VIDEO.md        déroulé de la vidéo de démonstration
video/                 emplacement de la vidéo (à ajouter)
```

Sans backend joignable, l'interface passe en **mode démonstration** (bandeau rouge, données simulées) : aucune image déposée n'y est analysée.
