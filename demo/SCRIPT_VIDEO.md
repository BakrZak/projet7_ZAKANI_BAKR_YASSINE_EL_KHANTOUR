# Script de la vidéo de démonstration (≈ 1 min 30)

**Avant d'enregistrer** : lancer `notebooks/05_demo.ipynb` sur Colab (GPU T4), ouvrir le lien de l'interface React, préparer une photo personnelle (par exemple une photo de téléphone) et une légende volontairement fausse. Fenêtre du navigateur en 1280 × 720, zoom à 100 %.

| Temps | À l'écran | À dire |
|---|---|---|
| 0:00 – 0:10 | En-tête de l'interface, modèle par défaut affiché | « Projet 7 : deux petits modèles vision-langage, testés en 16, 8 et 4 bits, pour légender une image ou juger une légende. » |
| 0:10 – 0:30 | Onglet **Démo**, tâche *Légender* : choisir une image d'exemple Flickr8k, cocher SmolVLM-500M-LoRA FP16, Qwen2-VL-2B NF4 et SmolVLM-500M FP16, lancer | « Même image, trois configurations. Pour chacune : la légende, le temps et la mémoire GPU utilisée. » |
| 0:30 – 0:45 | Déposer la photo personnelle, relancer avec Qwen2-VL-2B **NF4** puis **FP16** | « On choisit le niveau de quantification : en 4 bits, Qwen occupe trois fois moins de mémoire, pour une qualité de légende équivalente sur nos 500 images de test. » |
| 0:45 – 1:05 | Tâche **Juger** : taper la légende fausse, puis une légende correcte, avec Qwen2-VL-2B FP16 | « Le modèle note la légende de 1 à 4. On voit sa distribution de probabilité et le CLIPScore en comparaison, et on compare la note de la légende fausse à celle de la bonne. » |
| 1:05 – 1:20 | Onglet **Résultats** : faire défiler mémoire, qualité, accord avec les experts | « Sur 500 images et 1 000 paires notées par des experts, Qwen atteint un τc de 0,48 ; SmolVLM ne répond pas par un chiffre. » |
| 1:20 – 1:30 | Onglet **Explorateur** : un désaccord du juge | « L'explorateur montre les cas où le juge se trompe : ici, une légende fluide mais hors sujet, sur-notée. » |

**Enregistrement** : outil de capture d'écran du système (Windows : Win + Alt + R ; macOS : Cmd + Maj + 5), exporter en MP4 720p, puis placer le fichier dans `demo/video/demo_projet7.mp4` (moins de 50 Mo, sinon déposer la vidéo sur un service de partage et mettre le lien ici).

Lien de la vidéo : *à compléter*
