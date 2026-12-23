# Résultats

Les notebooks écrivent ici leurs sorties :

| Fichier | Produit par | Contenu |
|---|---|---|
| `run_<modèle>_<précision>.json` | 02, 03 | sorties brutes : légendes, scores du juge, mesures de temps et de mémoire (non versionnées) |
| `tableau_baseline_*.csv` | 02 | qualité et jugement de la baseline FP16 |
| `tableau_efficacite.csv` | 04 | mémoire des poids, pic de VRAM, temps de chargement et d'inférence |
| `tableau_qualite_legendes.csv` | 04 | BLEU, METEOR, ROUGE-L, CIDEr, CLIPScore, IC 95 % |
| `tableau_fidelite_quantification.csv` | 04 | légendes identiques au FP16, ΔCIDEr, test de Wilcoxon |
| `tableau_correlation_humains.csv` | 04 | Kendall τc, Spearman, Pearson, masse sur 1–4 |
| `tableau_synthese.csv` | 04 | une ligne par configuration |
| `tableau_lora.csv`, `tableau_lora_tests.csv`, `lora_train_log.json` | 03, 04 | extension LoRA : avant / après, tests appariés, journal d'entraînement |
| `fig_*.png` | 01, 03, 04 | figures, dont les exemples visuels (`fig_exemples_legendes.png`) et le catalogue d'erreurs |
| `lora_captions/metadata.jsonl` | 04 | bonus option A : légendes au format d'un entraînement LoRA texte-image |

## Chiffres du rapport

`execution_2026-12-22/` conserve les tableaux de l'exécution complète sur GPU Tesla T4 (22 décembre 2026) qui servent au rapport et à la soutenance. Ces fichiers ont été relevés depuis la session Colab : séparateur `;`, intervalles notés `[bas / haut]`, noms de colonnes sans accents. Une nouvelle exécution des notebooks régénère les tableaux au format d'origine à la racine de ce dossier.

`figures_rapport/` contient les graphiques du rapport, tracés à partir de ces tableaux.
