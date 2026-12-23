# Réflexion éthique

1. **Hallucinations.** Un VLM peut décrire des objets absents de l'image (catalogue d'erreurs du notebook 04). Une légende générée ne doit pas être publiée sans relecture, surtout si elle sert à entraîner un autre modèle : les erreurs se propageraient à la LoRA texte-image (option A).

2. **Biais.** Flickr8k surreprésente certaines scènes et populations, et ses légendes humaines déduisent le genre et l'âge de l'apparence (« a man », « a young girl »). Les VLM reproduisent ces inférences, qui peuvent être fausses ou blessantes ; l'adaptateur LoRA, appris sur ces légendes, les renforce. Piste : mesurer la fréquence des termes genrés dans les sorties et dans les références.

3. **VLM-juge.** Un τc de 0,48 suffit pour classer des systèmes en moyenne, pas pour noter une légende isolée. Le juge sur-note des légendes fluides mais hors sujet (notebook 04, §4.5). Il peut aussi favoriser les légendes proches de son propre style : ne pas l'utiliser pour juger ses propres sorties sans contrôle.

4. **Vie privée.** Les photos contiennent des personnes identifiables : ne pas les redistribuer, ne pas utiliser le système pour identifier quelqu'un. Les images déposées dans la démo ne sont pas conservées par le serveur.

5. **Licences.** Les images Flickr8k sont réservées à la recherche non commerciale ; l'adaptateur LoRA hérite de cette restriction et ne doit pas être publié comme un modèle généraliste.

6. **Coût environnemental.** La quantification réduit la mémoire mais pas toujours le temps : l'INT8 multiplie le temps d'inférence par 2,6 à 3,2. Le temps GPU de l'étude se calcule à partir de `results/tableau_efficacite.csv`.

7. **Validité.** Les conclusions valent pour l'anglais, des photos du quotidien et une consigne fixe. La sensibilité à la formulation de la consigne n'a pas été étudiée.
