"""Outil d'annotation : on dit, pour chaque image de la vidéo, si les yeux sont ouverts ou fermés (la vérité).

Lancer :  python annoter.py videos/s01_normale_20261210_140318.mp4

L'écran montre une page de petites images des yeux, dans l'ordre de la vidéo : de gauche à droite,
puis ligne par ligne. Cadre vert : ouvert. Cadre rouge : fermé. Cadre gris : exclu (yeux invisibles).
Règle : fermé = on ne voit plus la pupille.

Souris : un clic sur une image, ou un glisser de la première à la dernière image d'une fermeture,
         fait passer ces images de ouvert à fermé (ou de fermé à ouvert, pour corriger).
Touches (modifiables dans config.yaml) :
  Espace : page suivante        a : page précédente
  x : mode « exclu » (les clics marquent les images où on ne voit pas les yeux) ; x encore pour revenir
  w : quitter
Tout est sauvé à chaque clic dans videos/<nom>_annotation.json. En relançant, on reprend à la même page.
Au premier lancement, le programme cherche les yeux dans toute la vidéo (une seule fois, c'est gardé).
Aucune méthode testée (ni le CNN, ni l'EAR) n'est utilisée ici : la vérité vient seulement de nos yeux.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

from outils import lire_config, lire_json, sauver_json
from yeux import DetecteurYeux

COULEURS = {"ouvert": (0, 170, 0), "ferme": (0, 0, 230), "exclu": (150, 150, 150)}
SELECTION = (0, 220, 255)
POLICE = cv2.FONT_HERSHEY_SIMPLEX
BORD, BANDEAU, ECART, HAUT, BAS = 3, 15, 5, 52, 24     # tailles en pixels de la page


def cadres_des_yeux(fichier_video, detecteur):
    """Pour chaque image : le cadre qui contient les deux yeux (x0, y0, x1, y1), ou -1 s'ils ne sont pas trouvés.

    Calculé une fois puis gardé dans videos/<nom>_yeux.npy.
    """
    cache = fichier_video.with_name(fichier_video.stem + "_yeux.npy")
    if cache.exists():
        return np.load(cache)
    capture = cv2.VideoCapture(str(fichier_video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    cadres = []
    while True:
        lu, image = capture.read()
        if not lu:
            break
        r = detecteur.trouver(image)
        if r and r["yeux"]:
            c = np.array([o["cadre"] for o in r["yeux"]])
            cadres.append([c[:, 0].min(), c[:, 1].min(), c[:, 2].max(), c[:, 3].max()])
        else:
            cadres.append([-1, -1, -1, -1])
        if len(cadres) % 500 == 0:
            print(f"  recherche des yeux : {len(cadres)} / {total} images")
    cadres = np.array(cadres, dtype=int).reshape(-1, 4)
    np.save(cache, cadres)
    return cadres


def zones_a_montrer(cadres, forme_image, marge):
    """Une zone de même taille pour toutes les images, centrée sur les yeux.

    Si les yeux ne sont pas trouvés sur une image, on garde le centre de la dernière image où ils l'étaient.
    """
    hauteur_image, largeur_image = forme_image
    trouves = cadres[:, 0] >= 0
    if not trouves.any():
        taille = np.array([largeur_image / 3, largeur_image / 10])
        centres = np.tile([largeur_image / 2, hauteur_image / 2.5], (len(cadres), 1))
    else:
        taille = (1 + marge) * np.median(cadres[trouves, 2:] - cadres[trouves, :2], axis=0)
        source = np.maximum.accumulate(np.where(trouves, np.arange(len(cadres)), -1))
        source[source < 0] = np.argmax(trouves)                    # avant la première image trouvée
        centres = ((cadres[:, :2] + cadres[:, 2:]) / 2)[source]
    return np.round(np.hstack([centres - taille / 2, centres + taille / 2])).astype(int)


def vignette(image, zone, largeur, hauteur):
    x0, y0, x1, y1 = zone
    l, h = x1 - x0, y1 - y0
    x0 = int(np.clip(x0, 0, max(0, image.shape[1] - l)))
    y0 = int(np.clip(y0, 0, max(0, image.shape[0] - h)))
    return cv2.resize(image[y0:y0 + h, x0:x0 + l], (largeur, hauteur), interpolation=cv2.INTER_AREA)


def etiquette_a(changements, i):
    """Étiquette de l'image i : celle du dernier changement avant i."""
    etiquette = "ouvert"
    for debut, valeur in changements:
        if debut > i:
            break
        etiquette = valeur
    return etiquette


def etiquettes_toutes(changements, total):
    """Étiquette de chaque image : celle du dernier changement avant elle ("ouvert" au début).

    Les changements doivent être triés par numéro d'image.
    """
    debuts = np.array([c[0] for c in changements], dtype=int)
    valeurs = np.array(["ouvert"] + [c[1] for c in changements])
    return valeurs[np.searchsorted(debuts, np.arange(total), side="right")]


def vers_changements(etiquettes):
    """Liste des changements [image, étiquette], dans le même format que celui lu par comparer.py."""
    avant = np.concatenate([["ouvert"], etiquettes[:-1]])
    return [[int(i), str(etiquettes[i])] for i in np.flatnonzero(etiquettes != avant)]


def phases_de_la_seance(fichier_video, total):
    """Nom de la phase de la séance guidée pour chaque image (vide s'il n'y a pas de fichier json)."""
    noms = [""] * total
    infos = fichier_video.with_suffix(".json")
    if infos.exists():
        seance = lire_json(infos)
        for i, t in enumerate(seance["temps_images"][:total]):
            for p in seance["phases"]:
                if p["debut"] <= t < p["fin"]:
                    noms[i] = p["nom"]
                    break
    return noms


class Annotation:
    def __init__(self, fichier, config):
        self.fichier = fichier
        r = config["annotation"]
        self.colonnes, self.lignes = r["colonnes"], r["lignes"]
        self.par_page = self.colonnes * self.lignes
        self.sortie = fichier.with_name(fichier.stem + "_annotation.json")
        cadres = cadres_des_yeux(fichier, DetecteurYeux(config))
        self.total = len(cadres)
        if self.total == 0:
            sys.exit("Vidéo illisible.")
        self.capture = cv2.VideoCapture(str(fichier))
        forme = (int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        self.zones = zones_a_montrer(cadres, forme, r["marge"])
        z = self.zones[0]
        self.largeur = r["largeur_vignette"]
        self.hauteur = int(round(self.largeur * (z[3] - z[1]) / (z[2] - z[0])))
        self.cellule = (self.largeur + 2 * BORD + ECART, self.hauteur + 2 * BORD + BANDEAU + ECART)
        self.phases = phases_de_la_seance(fichier, self.total)
        self.pages = (self.total + self.par_page - 1) // self.par_page
        precedente = lire_json(self.sortie) if self.sortie.exists() else {}
        self.etiquettes = etiquettes_toutes(sorted(precedente.get("changements", [])), self.total).astype("<U6")
        self.page = min(precedente.get("page", 0), self.pages - 1)
        self.mode = "ferme"
        self.vignettes, self.page_lue, self.position = [], None, 0
        self.debut_glisser, self.fin_glisser = None, None

    def sauver(self):
        sauver_json({"video": self.fichier.name, "images": self.total,
                     "changements": vers_changements(self.etiquettes), "page": self.page}, self.sortie)

    def lire_page(self):
        """Petites images de la page en cours (on ne relit la vidéo que si la page a changé)."""
        if self.page_lue == self.page:
            return
        debut = self.page * self.par_page
        if self.position != debut:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, debut)
        self.vignettes = []
        for i in range(debut, min(debut + self.par_page, self.total)):
            lu, image = self.capture.read()
            if not lu:
                image = np.zeros((int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                                  int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)), 3), np.uint8)
            self.vignettes.append(vignette(image, self.zones[i], self.largeur, self.hauteur))
        self.position = debut + len(self.vignettes)
        self.page_lue = self.page

    def image_sous(self, x, y):
        """Numéro de l'image de la vidéo sous la souris, ou None."""
        colonne, ligne = (x - ECART) // self.cellule[0], (y - HAUT) // self.cellule[1]
        if not (0 <= colonne < self.colonnes and 0 <= ligne < self.lignes) or y < HAUT:
            return None
        i = self.page * self.par_page + ligne * self.colonnes + colonne
        return i if i < min((self.page + 1) * self.par_page, self.total) else None

    def souris(self, evenement, x, y, drapeaux, parametre):
        i = self.image_sous(x, y)
        if evenement == cv2.EVENT_LBUTTONDOWN and i is not None:
            self.debut_glisser = self.fin_glisser = i
        elif evenement == cv2.EVENT_MOUSEMOVE and self.debut_glisser is not None and i is not None:
            self.fin_glisser = i
        elif evenement == cv2.EVENT_LBUTTONUP and self.debut_glisser is not None:
            a, b = sorted((self.debut_glisser, self.fin_glisser if i is None else i))
            nouvelle = "ouvert" if self.etiquettes[self.debut_glisser] == self.mode else self.mode
            self.etiquettes[a:b + 1] = nouvelle
            self.debut_glisser = self.fin_glisser = None
            self.sauver()

    def dessiner(self, aide):
        self.lire_page()
        l = ECART + self.colonnes * self.cellule[0]
        h = HAUT + self.lignes * self.cellule[1] + BAS
        page = np.full((h, l, 3), 40, np.uint8)
        debut = self.page * self.par_page
        choisies = set()
        if self.debut_glisser is not None:
            a, b = sorted((self.debut_glisser, self.fin_glisser))
            choisies = set(range(a, b + 1))
        for k, petite in enumerate(self.vignettes):
            i = debut + k
            x = ECART + (k % self.colonnes) * self.cellule[0]
            y = HAUT + (k // self.colonnes) * self.cellule[1]
            couleur = SELECTION if i in choisies else COULEURS[str(self.etiquettes[i])]
            cv2.rectangle(page, (x, y), (x + self.largeur + 2 * BORD - 1, y + self.hauteur + 2 * BORD - 1), couleur, -1)
            page[y + BORD:y + BORD + self.hauteur, x + BORD:x + BORD + self.largeur] = petite
            cv2.putText(page, str(i), (x + 2, y + self.hauteur + 2 * BORD + BANDEAU - 4), POLICE, 0.42,
                        (230, 230, 230), 1)
        fin = debut + len(self.vignettes) - 1
        phase = self.phases[debut] or "?"
        mode = "FERME (clic : ouvert <-> ferme)" if self.mode == "ferme" else "EXCLU (clic : ouvert <-> exclu)"
        cv2.putText(page, f"Page {self.page + 1}/{self.pages}   images {debut} a {fin}   phase {phase}   mode {mode}",
                    (ECART, 22), POLICE, 0.55, (255, 255, 255), 1)
        cv2.putText(page, aide, (ECART, 43), POLICE, 0.45, (200, 200, 200), 1)
        # Barre du temps de toute la vidéo, avec la page en cours en blanc.
        colonnes = self.etiquettes[(np.arange(l) * self.total) // l]
        for nom, couleur in COULEURS.items():
            page[h - BAS + 6:h - 4, colonnes == nom] = couleur
        x0, x1 = int(debut * l / self.total), max(int((fin + 1) * l / self.total), int(debut * l / self.total) + 2)
        page[h - BAS + 2:h - BAS + 6, x0:x1] = 255
        return page


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage : python annoter.py videos/ma_video.mp4")
    config = lire_config()
    lettres = config["annotation"]["touches"]
    touches = {nom: ord(t) for nom, t in lettres.items()}
    nom_espace = lambda t: "Espace" if t == " " else t
    aide = (f"{nom_espace(lettres['suivante'])} : page suivante   {nom_espace(lettres['precedente'])} : precedente   "
            f"{lettres['exclu']} : mode exclu   {lettres['quitter']} : quitter (tout est sauve a chaque clic)")
    annotation = Annotation(Path(sys.argv[1]), config)
    print(f"{annotation.total} images, {annotation.pages} pages. Règle : fermé = on ne voit plus la pupille.")
    fenetre = "Annotation"
    cv2.namedWindow(fenetre)
    cv2.setMouseCallback(fenetre, annotation.souris)
    while True:
        cv2.imshow(fenetre, annotation.dessiner(aide))
        touche = cv2.waitKey(30) & 0xFF                     # on redessine souvent pour suivre la souris
        if touche == touches["suivante"]:
            annotation.page = min(annotation.pages - 1, annotation.page + 1)
            annotation.sauver()
        elif touche == touches["precedente"]:
            annotation.page = max(0, annotation.page - 1)
            annotation.sauver()
        elif touche == touches["exclu"]:
            annotation.mode = "exclu" if annotation.mode == "ferme" else "ferme"
        elif touche == touches["quitter"]:
            break
    annotation.sauver()
    print(f"Annotation sauvée : {annotation.sortie}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
