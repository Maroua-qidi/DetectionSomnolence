"""Cartes d'une couche de filtres : ce que chaque filtre du CNN voit dans un oeil.

Lancer :  python cartes.py                      (CNN amélioré, première couche, un oeil ouvert et un oeil fermé)
          python cartes.py --couche 2           (deuxième couche de filtres)
          python cartes.py --modele modeles/article.pt
          python cartes.py --grille             (grille 4x4 : l'oeil ouvert puis 15 cartes, sans texte)

Chaque petite image est la sortie d'un filtre après la fonction ReLU : blanc = le filtre a trouvé son motif,
noir = il n'a rien trouvé. Chaque carte a sa propre échelle de gris.
Les yeux viennent de nos photos (condition choisie dans config.yaml), sinon du MRL,
tirés au hasard avec la graine de config.yaml. Figure : resultats/cartes_<modele>_couche<n>.png.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                         # on enregistre l'image sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
import torch

from donnees import charger_mes_yeux, charger_mrl
from modele import charger_modele, normaliser
from outils import chemin, lire_config
from temps_reel import choisir_fichier_modele

# Fin de chaque couche dans modele.couches : convolution, normalisation, ReLU.
FIN_DE_COUCHE = {1: 3, 2: 7}


def choisir_yeux(config):
    """Un oeil ouvert et un oeil fermé : de nos photos si elles existent, sinon du MRL."""
    rng = np.random.default_rng(config["graine"])
    try:
        d = charger_mes_yeux(config)
        garde = d["condition"] == config["cartes"]["condition"]
        source = f"nos photos, lumière {config['cartes']['condition']}"
    except FileNotFoundError:
        d = charger_mrl(config)
        garde = np.ones(len(d["etiquette"]), dtype=bool)
        source = "MRL"
    yeux = {}
    for classe, nom in ((1, "Oeil ouvert"), (0, "Oeil fermé")):
        i = rng.choice(np.flatnonzero(garde & (d["etiquette"] == classe)))
        yeux[nom] = d["images"][i]
    return yeux, source


def dessiner_grille(image, cartes, sortie, cote, largeur, trait):
    """Grille cote x cote : l'oeil, puis les cartes les plus contrastées, séparées par un trait gris."""
    hauteur = int(round(largeur * cartes.shape[1] / cartes.shape[2]))
    choisies = np.argsort([c.std() for c in cartes])[::-1][:cote * cote - 1]
    vues = [image.astype(np.float32) / 255]
    for k in choisies:
        c = cartes[k]
        vues.append((c - c.min()) / (c.max() - c.min() + 1e-8))
    planche = np.full((cote * hauteur + (cote + 1) * trait, cote * largeur + (cote + 1) * trait), 0.5, np.float32)
    for n, vue in enumerate(vues):
        ligne, colonne = divmod(n, cote)
        y, x = trait + ligne * (hauteur + trait), trait + colonne * (largeur + trait)
        h, l = vue.shape
        lignes_choisies = (np.arange(hauteur) * h) // hauteur      # agrandissement sans lissage
        colonnes_choisies = (np.arange(largeur) * l) // largeur
        planche[y:y + hauteur, x:x + largeur] = vue[lignes_choisies][:, colonnes_choisies]
    plt.imsave(sortie, planche, cmap="gray", vmin=0, vmax=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modele", help="fichier .pt du modèle")
    parser.add_argument("--couche", type=int, choices=sorted(FIN_DE_COUCHE), default=1, help="couche de filtres")
    parser.add_argument("--grille", action="store_true", help="grille : l'oeil ouvert puis les cartes (taille dans config.yaml)")
    args = parser.parse_args()
    config = lire_config()
    fichier_modele = Path(choisir_fichier_modele(config, args.modele))
    modele, normalisation, _ = charger_modele(fichier_modele, config)
    yeux, source = choisir_yeux(config)

    with torch.no_grad():
        cartes = {nom: modele.couches[:FIN_DE_COUCHE[args.couche]](normaliser(image, normalisation))[0].numpy()
                  for nom, image in yeux.items()}
    nombre = len(next(iter(cartes.values())))
    if args.grille:
        sortie = chemin(config, "resultats") / f"cartes_{fichier_modele.stem}_couche{args.couche}_grille.png"
        dessiner_grille(yeux["Oeil ouvert"], cartes["Oeil ouvert"], sortie, **config["cartes"]["grille"])
        print(f"Figure enregistrée : {sortie}")
        return
    colonnes = 8
    lignes = nombre // colonnes                       # lignes de cartes pour un oeil
    figure = plt.figure(figsize=(colonnes + 3, 2 * lignes * 0.75 + 1))
    grille = figure.add_gridspec(2 * lignes, colonnes + 2, width_ratios=[3, 0.3] + [1] * colonnes)
    for k, (nom, image) in enumerate(yeux.items()):
        haut = k * lignes
        case = figure.add_subplot(grille[haut:haut + lignes, 0])
        case.imshow(image, cmap="gray")
        case.set_title(nom, fontsize=11)
        case.axis("off")
        for j, carte in enumerate(cartes[nom]):
            case = figure.add_subplot(grille[haut + j // colonnes, 2 + j % colonnes])
            case.imshow(carte, cmap="gray", vmin=0, vmax=max(float(carte.max()), 1e-6))
            case.axis("off")
    figure.suptitle(f"Couche {args.couche} du CNN : {nombre} cartes ({source}, modèle {fichier_modele.stem})")
    sortie = chemin(config, "resultats") / f"cartes_{fichier_modele.stem}_couche{args.couche}.png"
    figure.savefig(sortie, dpi=config["figures"]["dpi"], bbox_inches="tight")
    print(f"Figure enregistrée : {sortie}")


if __name__ == "__main__":
    main()
