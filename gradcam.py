"""Grad CAM : où le CNN regarde il pour décider qu'un oeil est fermé ?

Lancer :  `python gradcam.py`   (autre modèle : `python gradcam.py --modele modeles/article.pt`)

Idée : on regarde la dernière couche de convolution. Chaque carte de cette couche reçoit un poids
égal à son influence sur la décision (le gradient). La somme pondérée donne une carte de chaleur :
rouge = zone importante pour la décision. On l'agrandit à la taille de l'imagette (40x28).
Images utilisées : des yeux du MRL du pli 0, que le modèle final n'a jamais appris.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                         # on enregistre l'image sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F

from donnees import charger_mrl, repartir_personnes
from modele import charger_modele, normaliser
from outils import chemin, lire_config, relatif, sauver_json
from temps_reel import choisir_fichier_modele


def carte_gradcam(modele, x, classe):
    """Carte de chaleur (valeurs de 0 à 1) pour une imagette x de forme 1 x 1 x 28 x 40."""
    couche = modele.couches[6]                # ReLU après la deuxième convolution : cartes de 8 x 14
    memoire = {}
    poignee_av = couche.register_forward_hook(lambda m, e, s: memoire.update(activation=s))
    poignee_ar = couche.register_full_backward_hook(lambda m, ge, gs: memoire.update(gradient=gs[0]))
    modele.zero_grad()
    modele(x)[0, classe].backward()
    poignee_av.remove()
    poignee_ar.remove()
    poids = memoire["gradient"].mean(dim=(2, 3), keepdim=True)          # importance de chaque carte
    carte = F.relu((poids * memoire["activation"]).sum(dim=1, keepdim=True))
    carte = F.interpolate(carte, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    return (carte / (carte.max() + 1e-8)).detach().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modele", help="fichier .pt du modèle")
    parser.add_argument("--nombre", type=int, help="images par classe sur la figure (sinon config.yaml)")
    args = parser.parse_args()
    config = lire_config()
    fichier_modele = Path(choisir_fichier_modele(config, args.modele))
    modele, normalisation, seuil = charger_modele(fichier_modele, config)
    modele.eval()
    reglages = config["gradcam"]
    nombre = args.nombre or reglages["exemples"]

    mrl = charger_mrl(config)
    pli0 = np.flatnonzero(np.isin(mrl["personne"], repartir_personnes(config)["plis"][0]))
    rng = np.random.default_rng(config["graine"])
    figure, cases = plt.subplots(2, nombre, figsize=(2.2 * nombre, 4.4))
    parts_centre = {}
    for ligne, (classe, nom, titre) in enumerate(((0, "ferme", "Oeil fermé"), (1, "ouvert", "Oeil ouvert"))):
        choix = rng.choice(pli0[mrl["etiquette"][pli0] == classe], reglages["images_par_classe"], replace=False)
        cartes = []
        for k, i in enumerate(choix):
            x = normaliser(mrl["images"][i], normalisation).requires_grad_(True)
            carte = carte_gradcam(modele, x, classe)
            cartes.append(carte)
            if k < nombre:
                cases[ligne, k].imshow(mrl["images"][i], cmap="gray")
                cases[ligne, k].imshow(carte, cmap="jet", alpha=0.45)
                cases[ligne, k].set_title(titre, fontsize=9)
                cases[ligne, k].axis("off")
        # Part de la chaleur dans le rectangle central, où est l'oeil (taille choisie dans config.yaml).
        cartes = np.array(cartes)
        h, l = cartes.shape[1:]
        bord_h, bord_l = round(h * (1 - reglages["centre"]) / 2), round(l * (1 - reglages["centre"]) / 2)
        centre = cartes[:, bord_h:h - bord_h, bord_l:l - bord_l].sum(axis=(1, 2))
        parts_centre[nom] = float(np.mean(centre / (cartes.sum(axis=(1, 2)) + 1e-8)))
    figure.suptitle(f"Grad CAM, modèle {fichier_modele.stem}")
    figure.tight_layout()
    sortie = chemin(config, "resultats") / f"gradcam_{fichier_modele.stem}.png"
    figure.savefig(sortie, dpi=reglages["dpi"])
    hasard = reglages["centre"] ** 2              # part de la surface couverte par le rectangle central
    sauver_json({"modele": relatif(fichier_modele), "images_par_classe": reglages["images_par_classe"],
                 "part_de_chaleur_au_centre": parts_centre,
                 "note": f"le rectangle central couvre {hasard:g} de la surface : {hasard:g} = chaleur répartie au hasard"},
                sortie.with_suffix(".json"))
    print(f"Figure : {sortie}")
    print(f"Part de la chaleur au centre ({hasard:g} si répartie au hasard) :", parts_centre)


if __name__ == "__main__":
    main()
