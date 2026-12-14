"""Tests automatiques : ils vérifient en quelques secondes que les briques de base marchent.

Lancer :  `python -m pytest tests.py`
"""

import numpy as np
import torch

import mesures
from donnees import decouper_imagette
from entrainer import augmenter
from modele import CNNArticle, normaliser
from outils import lire_config
from somnolence import Surveillance
from yeux import ear

CONFIG = lire_config()


def test_imagette_40x28():
    image = np.random.randint(0, 255, (90, 90), dtype=np.uint8)       # image carrée comme dans le MRL
    assert decouper_imagette(image, 40, 28).shape == (28, 40)


def test_cnn_de_reference():
    modele = CNNArticle()
    assert sum(p.numel() for p in modele.parameters()) == 511618     # 511 618 poids
    assert modele(torch.zeros(3, 1, 28, 40)).shape == (3, 2)


def test_normalisation_par_imagette():
    sombre = np.full((28, 40), 20, np.uint8)
    sombre[10:18, 15:25] = 60
    clair = sombre * 3                                                 # même oeil, trois fois plus clair
    a, b = normaliser(sombre, "par_imagette"), normaliser(clair, "par_imagette")
    assert torch.allclose(a, b, atol=1e-4)


def test_augmentation_garde_la_forme():
    x = torch.rand(8, 1, 28, 40)
    y = augmenter(x, CONFIG["augmentation"])
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1


def test_mesures():
    etiquettes = np.array([0, 0, 1, 1])
    assert mesures.aire_roc(etiquettes, np.array([0.9, 0.8, 0.2, 0.1])) == 1.0
    m = mesures.calculer(etiquettes, np.array([0.9, 0.2, 0.2, 0.1]), 0.5)
    assert m["rappel_ferme"] == 0.5 and m["rappel_ouvert"] == 1.0


def test_ear():
    ouvert = np.array([[0, 0], [1, 1], [2, 1], [3, 0], [2, -1], [1, -1]], float)
    ferme = ouvert * [1, 0.1]
    assert ear(ouvert) > 0.6 and ear(ferme) < 0.1


def test_perclos_et_fermeture_longue():
    s = Surveillance(CONFIG)
    etat = None
    for i in range(30 * 35):                    # 35 secondes à 30 images par seconde
        t = i / 30
        ferme = (t % 10) < 3                    # yeux fermés 3 s toutes les 10 s : PERCLOS 0.3
        etat = s.mettre_a_jour(t, ferme)
    assert abs(etat["perclos"] - 0.3) < 0.02
    assert etat["somnolent"]
    assert s.fermetures_longues >= 3
