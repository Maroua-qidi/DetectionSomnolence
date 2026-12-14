"""Préparation des données : toutes les images d'yeux deviennent des imagettes 40x28 en niveaux de gris.

Lancer :  python donnees.py

On prépare deux jeux :
  1. le MRL Eye Dataset (37 personnes, environ 85 000 yeux en infrarouge) ;
  2. nos propres images d'yeux (dossiers "open" et "closed").
Ensuite on répartit les personnes du MRL en 5 groupes (plis) pour la validation croisée.
Une même personne n'est jamais à la fois dans l'entraînement et dans le test.
"""

import re
import time

import cv2
import numpy as np

from outils import chemin, fixer_hasard, lire_config, lire_json, sauver_json

# Nom d'une image du MRL : personne, numéro, genre, lunettes, état, reflets, éclairage, capteur.
# Exemple : s0001_00001_0_0_0_0_0_01.png  (état 0 = fermé, 1 = ouvert)
NOM_MRL = re.compile(r"s(\d{4})_(\d{5})_([01])_([01])_([01])_([012])_([01])_(\d{2})\.png$")

# Nom d'une de nos images : personne, séance (date et heure), numéro, côté.
# Exemple : s01_AAAAMMJJhhmmss_00067_right.png (AAAAMMJJhhmmss : date et heure de la séance)
NOM_MES_YEUX = re.compile(r"(s\d+)_(\d{14})_(\d{5})_(left|right)\.png$")


def decouper_imagette(gris, largeur, hauteur):
    """Recadre l'image au centre aux proportions 40 sur 28, puis la réduit à 40x28.

    On recadre avant de réduire pour ne pas déformer l'oeil.
    """
    h, l = gris.shape[:2]
    rapport = largeur / hauteur
    if l / h > rapport:                        # image trop large : on coupe les côtés
        nouvelle_l = round(h * rapport)
        debut = (l - nouvelle_l) // 2
        gris = gris[:, debut:debut + nouvelle_l]
    else:                                      # image trop haute : on coupe en haut et en bas
        nouvelle_h = round(l / rapport)
        debut = (h - nouvelle_h) // 2
        gris = gris[debut:debut + nouvelle_h, :]
    # INTER_AREA est le meilleur choix pour réduire, INTER_LINEAR pour agrandir.
    methode = cv2.INTER_AREA if gris.shape[1] > largeur else cv2.INTER_LINEAR
    return cv2.resize(gris, (largeur, hauteur), interpolation=methode)


def preparer_mrl(config):
    """Prépare le MRL personne par personne : un fichier par personne dans donnees/mrl.

    Si le programme s'arrête en route, il reprend là où il en était au lancement suivant.
    """
    source = chemin(config, "mrl")
    if not source.exists():
        print(f"MRL introuvable : {source}")
        return
    sortie = chemin(config, "donnees") / "mrl"
    sortie.mkdir(exist_ok=True)
    l, h = config["image"]["largeur"], config["image"]["hauteur"]
    dossiers = sorted(d for d in source.iterdir() if d.is_dir() and d.name.startswith("s"))
    for dossier in dossiers:
        fichier = sortie / f"{dossier.name}.npz"
        if fichier.exists():
            continue
        debut = time.time()
        imagettes, infos = [], []
        for image in sorted(dossier.glob("*.png")):
            trouve = NOM_MRL.match(image.name)
            gris = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
            if trouve is None or gris is None:
                continue                       # nom inattendu ou image illisible : on l'ignore
            imagettes.append(decouper_imagette(gris, l, h))
            infos.append([int(x) for x in trouve.groups()])
        infos = np.array(infos)
        # On écrit d'abord un fichier temporaire, puis on le renomme : pas de fichier à moitié écrit.
        temporaire = sortie / f"{dossier.name}.tmp.npz"
        np.savez_compressed(temporaire, images=np.array(imagettes, dtype=np.uint8),
                            etat=infos[:, 4], lunettes=infos[:, 3], reflets=infos[:, 5],
                            eclairage=infos[:, 6], capteur=infos[:, 7])
        temporaire.replace(fichier)
        print(f"{dossier.name} : {len(imagettes)} images en {time.time() - debut:.0f} s")


def charger_mrl(config):
    """Rassemble les fichiers de toutes les personnes du MRL en un seul jeu."""
    dossier = chemin(config, "donnees") / "mrl"
    fichiers = sorted(f for f in dossier.glob("s*.npz") if ".tmp" not in f.name)
    if not fichiers:
        raise FileNotFoundError("Lancez d'abord : python donnees.py")
    morceaux = {"images": [], "etiquette": [], "personne": [], "lunettes": [], "reflets": [], "eclairage": []}
    for fichier in fichiers:
        d = np.load(fichier)
        morceaux["images"].append(d["images"])
        morceaux["etiquette"].append(d["etat"])
        morceaux["personne"].append(np.full(len(d["etat"]), fichier.stem))
        for cle in ("lunettes", "reflets", "eclairage"):
            morceaux[cle].append(d[cle])
    return {cle: np.concatenate(valeurs) for cle, valeurs in morceaux.items()}


def preparer_mes_yeux(config):
    """Prépare nos images d'yeux en un seul fichier donnees/mes_yeux.npz."""
    source = chemin(config, "mes_yeux")
    l, h = config["image"]["largeur"], config["image"]["hauteur"]
    # Condition de chaque séance (normale, faible, lunettes), notée par collecter_yeux.py.
    conditions = {}
    for fichier in (source / "seances").glob("*.json"):
        info = lire_json(fichier)
        conditions[(info["personne"], info["seance"])] = info["condition"]
    imagettes, etiquettes, personnes, seances = [], [], [], []
    for etiquette, classe in ((0, "closed"), (1, "open")):    # 0 fermé, 1 ouvert, comme le MRL
        for image in sorted((source / classe).glob("*.png")):
            trouve = NOM_MES_YEUX.match(image.name)
            gris = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
            if trouve is None or gris is None:
                continue
            imagettes.append(decouper_imagette(gris, l, h))
            etiquettes.append(etiquette)
            personnes.append(trouve.group(1))
            seances.append(trouve.group(2))
    if not imagettes:
        print(f"Aucune image trouvée dans {source}")
        return
    np.savez_compressed(chemin(config, "donnees") / "mes_yeux.npz",
                        images=np.array(imagettes, dtype=np.uint8), etiquette=np.array(etiquettes),
                        personne=np.array(personnes), seance=np.array(seances),
                        condition=np.array([conditions.get(ps, "inconnue") for ps in zip(personnes, seances)]))
    print(f"Nos images : {len(imagettes)} yeux, personnes {sorted(set(personnes))}")


def charger_mes_yeux(config):
    d = np.load(chemin(config, "donnees") / "mes_yeux.npz")
    return {cle: d[cle] for cle in d.files}


def repartir_personnes(config):
    """Répartit les personnes du MRL en plis de taille proche. Le résultat est sauvé et ne bouge plus."""
    fichier = chemin(config, "donnees") / "plis_mrl.json"
    if fichier.exists():
        return lire_json(fichier)
    mrl = charger_mrl(config)
    noms, nombres = np.unique(mrl["personne"], return_counts=True)
    rng = np.random.default_rng(config["graine"])
    ordre = rng.permutation(len(noms))                          # hasard fixe pour départager
    ordre = sorted(ordre, key=lambda i: -nombres[i])            # puis les plus grosses personnes d'abord
    nb_plis = config["donnees"]["nb_plis"]
    plis = [[] for _ in range(nb_plis)]
    taille = np.zeros(nb_plis)
    for i in ordre:                                             # chaque personne va dans le pli le moins rempli
        k = int(np.argmin(taille))
        plis[k].append(str(noms[i]))
        taille[k] += nombres[i]
    resultat = {"plis": [sorted(p) for p in plis], "images_par_pli": taille.astype(int).tolist()}
    sauver_json(resultat, fichier)
    return resultat


if __name__ == "__main__":
    config = lire_config()
    fixer_hasard(config["graine"])
    preparer_mes_yeux(config)
    preparer_mrl(config)
    plis = repartir_personnes(config)
    print("Images par pli :", plis["images_par_pli"])
