# Détection de la somnolence au volant

Une caméra filme le conducteur. À chaque image, le programme trouve les yeux, un réseau de neurones (CNN) dit s'ils sont ouverts ou fermés, et on calcule le PERCLOS : la part du temps où les yeux sont fermés. Une alarme sonne quand les yeux restent fermés trop longtemps ou quand le PERCLOS devient trop élevé.

## Fonctionnement

1. Haar (OpenCV) trouve le visage, puis Dlib place 68 points dessus.
2. Chaque oeil est découpé en une imagette de 40x28 pixels en gris.
3. Le CNN donne la probabilité que les yeux soient fermés. On le compare à l'EAR (Eye Aspect Ratio), un calcul simple sur 6 points de chaque oeil.
4. Sur les 30 dernières secondes, on calcule le PERCLOS et on compte les clignements.
5. L'alarme sonne dans deux cas :
   1. les yeux restent fermés **2 secondes** ou plus. Un clignement dure de 0,1 à 0,4 s : 2 s, c'est 5 fois le plus long clignement. À 130 km/h, on parcourt environ 72 m en 2 s sans voir la route.
   2. le PERCLOS dépasse **0,25**, ou il est entre **0,15 et 0,20** avec moins de **10 clignements par minute** .

Tous les réglages sont dans `config.yaml`.

## Les fichiers

| Fichier | Rôle |
| --- | --- |
| `config.yaml` | tous les réglages |
| `collecter_yeux.py` | séance photo guidée des yeux ouverts et fermés |
| `donnees.py` | prépare les imagettes et répartit les personnes en 5 groupes |
| `modele.py` | les deux CNN |
| `entrainer.py` | entraînement, validation croisée par personne, réglage fin |
| `mesures.py` | précision, rappel des yeux fermés, aire ROC, intervalles de confiance |
| `yeux.py` | visage, 68 points, découpe des yeux, EAR |
| `somnolence.py` | PERCLOS, clignements, alarme |
| `temps_reel.py` | démonstration en direct avec la webcam |
| `enregistrer.py` | séance filmée guidée par des bips |
| `annoter.py` | annotation des vidéos, image par image |
| `comparer.py` | comparaison du CNN et de l'EAR sur les vidéos annotées |
| `gradcam.py` | où le CNN regarde pour décider |
| `cartes.py` | ce que voit chaque filtre du CNN |
| `figures.py` | figures du rapport, faites avec nos images |
| `tests.py` | tests automatiques |
| `installer.sh` | installation sur Mac |

## Installation

Sur un Mac à puce Apple, avec Anaconda, depuis le dossier du projet :

```
bash installer.sh
conda activate somnolence
```

Le script crée l'environnement `somnolence`, télécharge le modèle des 68 points de Dlib et lance les tests.

Les deux CNN déjà entraînés sont dans `modeles` (`article.pt` et `ameliore.pt`) : la démonstration marche sans refaire l'entraînement.

## Utilisation

| Étape | Commande |
| --- | --- |
| Photos des yeux (s01 = code de la personne) | `python collecter_yeux.py s01 normale` |
| Préparer les données | `python donnees.py` |
| CNN de référence | `python entrainer.py article` |
| Notre CNN | `python entrainer.py ameliore` |
| Mesurer les deux CNN sur nos photos | `python entrainer.py evaluer` |
| Réglage fin sur nos photos | `python entrainer.py reglage_fin` |
| Démonstration en direct (q pour quitter) | `python temps_reel.py` |
| Démonstration avec les 68 points | `python temps_reel.py --points` |
| Filmer une séance guidée | `python enregistrer.py s01 normale` |
| Annoter une vidéo | `python annoter.py videos/<nom>.mp4` |
| Comparer le CNN et l'EAR | `python comparer.py` |
| Grad CAM | `python gradcam.py` |
| Cartes des filtres | `python cartes.py` |
| Grille de l'oeil et de 15 cartes | `python cartes.py --grille` |
| Figures du rapport (dans `docs/figures`) | `python figures.py` |
| Tests | `python -m pytest tests.py` |

## Données

1. **MRL Eye Dataset** : 84 898 images d'yeux de 37 personnes, en infrarouge, à télécharger sur http://mrl.cs.vsb.cz/eyedataset et à décompresser dans `donnees/brut/mrl` (un dossier par personne, de s0001 à s0037).
2. **Nos photos** : prises avec `collecter_yeux.py`, rangées dans `donnees/brut/mes_yeux`.
3. **Nos vidéos** : filmées avec `enregistrer.py`, annotées avec `annoter.py`, rangées dans `videos`.

Nos photos et nos vidéos ne sont pas publiées : ce sont des données personnelles.



## Résultats

Le CNN de référence reprend l'architecture de Zhang et al. (2017). Notre CNN garde la même forme et ajoute : une normalisation de chaque imagette, des images modifiées au hasard pendant l'entraînement, une couche BatchNorm après chaque couche de filtres, et un seuil de décision choisi sur des personnes de contrôle.

Précision équilibrée : moyenne entre la part des yeux fermés reconnus et la part des yeux ouverts reconnus. Sur le MRL, chaque personne est testée par un CNN qui ne l'a jamais vue (validation croisée sur 5 groupes de personnes). Entre parenthèses : intervalle de confiance à 95 %.

| Précision équilibrée | CNN de référence | Notre CNN |
| --- | --- | --- |
| MRL, 37 personnes | 94,9 % (93,3 à 96,1) | 96,3 % (94,9 à 97,6) |
| MRL, personnes avec lunettes | 90,2 % | 93,8 % |
| Nos photos, lumière normale (1 107 yeux) | 99,2 % | 99,3 % |
| Nos photos, lumière faible (1 191 yeux) | 94,8 % | 94,2 % |
| Nos photos, avec lunettes de vue (1 177 yeux) | 88,1 % | 87,7 % |

Sur un Mac à puce Apple, calcul sur le processeur, une image est traitée en 7,1 à 7,7 ms (médiane de 5 essais) : le programme suit la webcam à 30 images par seconde.

Comparaison du CNN et de l'EAR sur 3 vidéos guidées, annotées image par image (20 393 images, 173 fermetures) :

| Précision équilibrée | Notre CNN | EAR, seuil fixe 0,2 | EAR, seuil réglé sur la personne |
| --- | --- | --- | --- |
| Lumière normale (6 868 images) | 95,3 % | 87,7 % | 86,7 % |
| Lumière faible (6 749 images) | 93,2 % | 86,5 % | 85,5 % |
| Avec lunettes de vue (6 776 images) | 93,0 % | 70,2 % | 70,1 % |
| Les 3 vidéos | 93,9 % | 80,3 % | 79,8 % |

![Précision équilibrée du CNN et de l'EAR sur les 3 vidéos](resultats/comparaison.png)

Sur les 3 vidéos, l'aire ROC est de 99,0 % pour le CNN et de 84,9 % pour l'EAR. L'erreur moyenne sur le PERCLOS (fenêtres de 30 s) est de 0,10 pour le CNN, contre 0,19 et 0,20 pour l'EAR.

L'EAR prend les yeux mi clos pour fermés dans 84 % des images (le CNN dans 6 %) et ne trouve que 73 % des images fermées pendant les clignements lents (le CNN 99,8 %). Regarder vers le bas trompe les deux méthodes : le CNN y voit des yeux fermés dans 84 % des images ouvertes, l'EAR dans 73 %.

Grad CAM montre où le CNN regarde pour décider. Pour dire « ouvert », notre CNN regarde surtout la pupille : 46,8 % de la chaleur est dans le rectangle central de l'imagette, contre 30,6 % pour le CNN de référence (25 % si la chaleur était répartie au hasard, mesure sur 200 yeux du MRL par classe).

![Grad CAM de notre CNN sur des yeux du MRL](resultats/gradcam_ameliore.png)

La date, la machine et les versions de chaque mesure sont dans `resultats/`.

## Références

1. Zhang et al., *Driver Fatigue Detection Based on Eye State Recognition*, International Conference on Machine Vision and Information Technology (CMVIT), IEEE, 2017. doi:10.1109/CMVIT.2017.25
2. T. Soukupová, J. Čech, *Real Time Eye Blink Detection using Facial Landmarks*, Computer Vision Winter Workshop, 2016.
3. R. Fusek, *Pupil Localization Using Geodesic Distance*, Advances in Visual Computing (ISVC), Springer, 2018. MRL Eye Dataset.
4. P. Viola, M. Jones, *Rapid Object Detection using a Boosted Cascade of Simple Features*, CVPR, 2001.
5. V. Kazemi, J. Sullivan, *One Millisecond Face Alignment with an Ensemble of Regression Trees*, CVPR, 2014.
6. R. R. Selvaraju et al., *Grad CAM: Visual Explanations from Deep Networks via Gradient based Localization*, ICCV, 2017.
7. Harvard BioNumbers, durée moyenne d'un clignement : 0,1 à 0,4 s (BNID 100706).
