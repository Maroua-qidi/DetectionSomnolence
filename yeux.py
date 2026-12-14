"""Trouver les yeux dans une image de la caméra.

Étapes :
  1. détecteur de Haar : il trouve le visage ;
  2. Dlib : il place 68 points sur le visage (6 points par oeil) ;
  3. on découpe chaque oeil (largeur = 1.6 fois la distance entre ses coins) et on le réduit en 40x28.
On calcule aussi l'EAR (rapport hauteur sur largeur de l'oeil), la méthode classique sans réseau de neurones.
"""

import bz2
import hashlib
import urllib.request

import cv2
import dlib
import numpy as np

from donnees import decouper_imagette
from outils import chemin


def ear(points):
    """EAR de Soukupová et Čech (2016) avec les 6 points d'un oeil.

    points 0 et 3 : les deux coins ; 1 et 2 : paupière du haut ; 5 et 4 : paupière du bas.
    EAR = (hauteur 1 + hauteur 2) / (2 x largeur). Environ 0.3 oeil ouvert, proche de 0 oeil fermé.
    """
    largeur = np.linalg.norm(points[0] - points[3])
    if largeur == 0:
        return float("nan")
    hauteurs = np.linalg.norm(points[1] - points[5]) + np.linalg.norm(points[2] - points[4])
    return float(hauteurs / (2 * largeur))


def telecharger_modele_dlib(config):
    """Télécharge le modèle des 68 points (environ 100 Mo) la première fois, et vérifie qu'il est intact."""
    v = config["vision"]
    fichier = chemin(config, "modeles") / v["modele_dlib"]
    if fichier.exists():
        return fichier
    print("Téléchargement du modèle des 68 points (une seule fois)...")
    with urllib.request.urlopen(v["url_dlib"], timeout=120) as reponse:
        contenu = bz2.decompress(reponse.read())
    if hashlib.sha256(contenu).hexdigest() != v["sha256_dlib"]:
        raise RuntimeError("Le fichier téléchargé est abîmé, relancez le programme.")
    fichier.write_bytes(contenu)
    return fichier


class DetecteurYeux:
    def __init__(self, config):
        self.v = config["vision"]
        self.largeur, self.hauteur = config["image"]["largeur"], config["image"]["hauteur"]
        # Le fichier du détecteur de Haar est fourni avec OpenCV.
        self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.points68 = dlib.shape_predictor(str(telecharger_modele_dlib(config)))

    def trouver_visage(self, gris):
        """Cadre (x, y, largeur, hauteur) du plus grand visage, ou None."""
        echelle = self.v["largeur_detection"] / gris.shape[1]
        petit = cv2.equalizeHist(cv2.resize(gris, None, fx=echelle, fy=echelle))   # plus rapide sur une petite image
        taille_min = int(self.v["taille_min_visage"] * petit.shape[0])
        visages = self.haar.detectMultiScale(petit, scaleFactor=self.v["haar_facteur"],
                                             minNeighbors=self.v["haar_voisins"], minSize=(taille_min, taille_min))
        if len(visages) == 0:
            return None
        x, y, l, h = max(visages, key=lambda v: v[2] * v[3])
        return tuple(int(round(c / echelle)) for c in (x, y, l, h))

    def cadre_oeil(self, points, forme_image):
        """Cadre centré entre les deux coins, de largeur 1.6 fois leur distance, aux proportions 40 sur 28."""
        centre = (points[0] + points[3]) / 2
        largeur = self.v["facteur_largeur"] * np.linalg.norm(points[3] - points[0])
        hauteur = largeur * self.hauteur / self.largeur
        x0, y0 = int(round(centre[0] - largeur / 2)), int(round(centre[1] - hauteur / 2))
        x1, y1 = int(round(centre[0] + largeur / 2)), int(round(centre[1] + hauteur / 2))
        if x0 < 0 or y0 < 0 or x1 > forme_image[1] or y1 > forme_image[0] or x1 - x0 < 4:
            return None                                       # oeil au bord de l'image ou trop petit
        return x0, y0, x1, y1

    def trouver(self, image_bgr):
        """Renvoie None si pas de visage, sinon un dictionnaire avec le visage, les 68 points et les deux yeux."""
        gris = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        visage = self.trouver_visage(gris)
        if visage is None:
            return None
        x, y, l, h = visage
        forme = self.points68(gris, dlib.rectangle(x, y, x + l, y + h))
        points = np.array([[p.x, p.y] for p in forme.parts()], dtype=np.float32)
        yeux = []
        for cote, numeros in (("droit", self.v["points_oeil_droit"]), ("gauche", self.v["points_oeil_gauche"])):
            p = points[numeros]
            cadre = self.cadre_oeil(p, gris.shape)
            if cadre is None:
                return {"visage": visage, "points": points, "yeux": []}
            x0, y0, x1, y1 = cadre
            yeux.append({"cote": cote, "cadre": cadre, "ear": ear(p), "brut": gris[y0:y1, x0:x1].copy(),
                         "imagette": decouper_imagette(gris[y0:y1, x0:x1], self.largeur, self.hauteur)})
        return {"visage": visage, "points": points, "yeux": yeux}
