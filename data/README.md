# Fiche des données

| Élément | Valeur |
|---|---|
| Source | Flickr8k et Flickr8k-Expert (Hodosh, Young et Hockenmaier, *JAIR* 47, 2013) |
| Téléchargement | `python data/download_flickr8k.py`, depuis le miroir public `github.com/jbrownlee/Datasets` (archives `Flickr8k_Dataset.zip`, `Flickr8k_text.zip`) |
| Contenu | 8 091 photos Flickr, 5 légendes humaines en anglais par image ; découpage officiel 6 000 / 1 000 / 1 000 |
| Annotations humaines | 5 822 paires (image, légende) notées de 1 à 4 par 3 experts (`ExpertAnnotations.txt`) |
| Légendage | 500 images du split **test** tirées au hasard (graine 42) → `subset_caption.txt` |
| Jugement (option B) | 1 000 paires expertes tirées au hasard (graine 42) → `subset_judge.csv` ; note humaine = moyenne des 3 experts |
| Extension LoRA | split **train** (6 000 images) et 250 images du split **dev** ; aucune image de test ni de Flickr8k-Expert, aucune légende notée par les experts |
| Prétraitement | RGB, côté max 448 px (bicubique), proportions conservées |
| Taille sur disque | ≈ 1,1 Go après extraction |

## Licence et usage

Les images restent la propriété de leurs auteurs Flickr. Le jeu est distribué pour la **recherche non commerciale** uniquement. Les images ne sont **jamais versionnées** dans ce dépôt : seuls ce fichier et le script de téléchargement le sont.

## Limites connues

- Scènes majoritairement nord-américaines : personnes, chiens, sport, plage.
- Légendes uniquement en anglais.
- Les légendes humaines contiennent des inférences de genre et d'âge (« a man », « a young girl ») que les modèles reproduisent.
- Photos de personnes identifiables : ne pas redistribuer, ne pas utiliser pour identifier quelqu'un.
