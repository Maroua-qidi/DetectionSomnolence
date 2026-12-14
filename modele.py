"""Le réseau de neurones (CNN) qui dit si un oeil est ouvert ou fermé.

Entrée : une imagette 40x28 en niveaux de gris.  Sortie : 2 scores (0 = fermé, 1 = ouvert).
"""

import numpy as np
import torch
from torch import nn


class CNNArticle(nn.Module):
    """CNN de référence : architecture de Zhang et al. (2017), sans remplissage (padding).

    28x40 → conv 5x5, 32 filtres → 24x36 → max pooling → 12x18
          → conv 5x5, 64 filtres → 8x14  → max pooling → 4x7
          → couche de 256 neurones → dropout → 2 sorties
    """

    def __init__(self, dropout=0.5, normaliser_couches=False):
        super().__init__()
        # normaliser_couches = True donne notre version améliorée (BatchNorm après chaque convolution).
        norme1 = nn.BatchNorm2d(32) if normaliser_couches else nn.Identity()
        norme2 = nn.BatchNorm2d(64) if normaliser_couches else nn.Identity()
        self.couches = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5), norme1, nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=5), norme2, nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 4 * 7, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        return self.couches(x)


def creer_modele(nom, config):
    """nom vaut "article" ou "ameliore"."""
    return CNNArticle(config["modeles"]["dropout"], normaliser_couches=(nom == "ameliore"))


def vers_tenseur(images):
    """Imagettes (entiers de 0 à 255) vers un tenseur de nombres entre 0 et 1, de forme N x 1 x 28 x 40."""
    x = torch.as_tensor(np.asarray(images), dtype=torch.float32)
    if x.dim() == 2:
        x = x[None]                                   # une seule imagette
    return x[:, None] / 255.0


def appliquer_normalisation(x, mode):
    """simple       : on garde les pixels entre 0 et 1 (CNN de référence).
    par_imagette : chaque imagette est centrée (moyenne 0) et mise à l'échelle (écart type 1).
                   Une image sombre et une image claire du même oeil deviennent presque pareilles.
    """
    if mode == "par_imagette":
        moyenne = x.mean(dim=(2, 3), keepdim=True)
        ecart = x.std(dim=(2, 3), keepdim=True)
        x = (x - moyenne) / (ecart + 1e-6)
    return x


def normaliser(images, mode):
    """Imagettes brutes vers l'entrée du CNN."""
    return appliquer_normalisation(vers_tenseur(images), mode)


@torch.no_grad()
def proba_ferme(modele, images, mode, appareil="cpu", taille_lot=1024):
    """Probabilité que chaque oeil soit fermé (classe 0)."""
    modele.eval()
    probas = []
    for debut in range(0, len(images), taille_lot):
        x = normaliser(images[debut:debut + taille_lot], mode).to(appareil)
        probas.append(torch.softmax(modele(x), dim=1)[:, 0].cpu())
    return torch.cat(probas).numpy()


def sauver_modele(modele, fichier, nom, normalisation, seuil):
    """On sauve les poids avec tout ce qu'il faut pour réutiliser le modèle plus tard."""
    torch.save({"poids": modele.state_dict(), "modele": nom, "normalisation": normalisation,
                "seuil": float(seuil)}, fichier)


def charger_modele(fichier, config, appareil="cpu"):
    """Renvoie (modele, normalisation, seuil)."""
    sauvegarde = torch.load(fichier, map_location=appareil)
    modele = creer_modele(sauvegarde["modele"], config)
    modele.load_state_dict(sauvegarde["poids"])
    modele.to(appareil).eval()
    return modele, sauvegarde["normalisation"], sauvegarde["seuil"]
