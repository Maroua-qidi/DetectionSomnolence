"""Séance photo : on prend des images de nos yeux ouverts et fermés pour entraîner et tester le CNN.

Lancer :  python collecter_yeux.py s01 normale
  s01     : code de la personne (jamais son nom)
  normale : condition, parmi celles de config.yaml (normale, faible, lunettes)

La séance dure environ 2 minutes (8 phases, chacune annoncée 3 secondes avant). On alterne : yeux ouverts (on regarde l'écran, en haut, en bas, sur les côtés)
et yeux fermés (bip aigu : on ferme, bip grave : on rouvre).
Les yeux sont découpés exactement comme dans la démo en direct (même code), donc le CNN voit à l'entraînement
les mêmes imagettes qu'en conditions réelles.

Nettoyage automatique, à la fin :
  1. on ignore la première seconde de chaque phase (le temps de fermer ou de rouvrir les yeux) ;
  2. en phase « ouvert », une image avec un EAR très bas est un clignement : on la jette ;
  3. en phase « fermé », une image avec un EAR normal veut dire que l'oeil n'était pas fermé : on la jette.
Les images vont dans donnees/brut/mes_yeux/open et .../closed. Ensuite : python donnees.py

Touches : espace pour commencer ; q pour tout arrêter (rien n'est gardé, on peut relancer).
Avant chaque phase, l'écran annonce la consigne en orange (rien n'est pris pendant ce temps).
"""

import sys
import time
from datetime import datetime

import cv2
import numpy as np

from outils import chemin, creer_bip, jouer_son, lire_config, sauver_json
from yeux import DetecteurYeux

BLANC, VERT, ROUGE, ORANGE = (255, 255, 255), (0, 200, 0), (0, 0, 255), (0, 140, 255)
NOM_COTE = {"droit": "right", "gauche": "left"}       # noms de fichiers en anglais, comme les anciennes images


def ecrire_texte(image, lignes, couleur=BLANC):
    for i, texte in enumerate(lignes):
        cv2.putText(image, texte, (20, 50 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, couleur, 2)


def arreter(camera):
    """q pendant la séance : on arrête tout et on ne garde aucune image (une séance coupée n'est pas fiable)."""
    camera.release()
    cv2.destroyAllWindows()
    sys.exit("Séance arrêtée, aucune image gardée. Relancez la même commande pour recommencer.")


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage : python collecter_yeux.py s01 normale")
    personne, condition = sys.argv[1], sys.argv[2]
    config = lire_config()
    if condition not in config["enregistrement"]["conditions"]:
        sys.exit(f"Condition inconnue. Choix : {config['enregistrement']['conditions']}")
    reglages = config["collecte"]
    detecteur = DetecteurYeux(config)
    bip_fermer, bip_ouvrir = creer_bip(config, "bip_fermer"), creer_bip(config, "bip_ouvrir")

    c = config["camera"]
    camera = cv2.VideoCapture(c["numero"])
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, c["largeur"])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, c["hauteur"])
    for _ in range(c["images_ignorees"]):
        camera.read()

    # 1. Placement.
    while True:
        lu, image = camera.read()
        if not lu:
            sys.exit("Caméra impossible à lire. Sur Mac : autoriser le Terminal à utiliser la caméra.")
        r = detecteur.trouver(image)
        ok = bool(r and r["yeux"])
        apercu = image.copy()
        ecrire_texte(apercu, ["Placez votre visage au centre", "Yeux trouves : " + ("oui" if ok else "non"),
                              "Espace : commencer   q : quitter"], VERT if ok else ROUGE)
        cv2.imshow("Seance photo", apercu)
        touche = cv2.waitKey(1) & 0xFF
        if touche == ord(" "):
            break
        if touche == ord("q"):
            sys.exit()

    # 2. Les phases. On garde en mémoire les yeux trouvés avec leur EAR, on trie à la fin.
    recoltes = []                                        # (état, numéro d'image, côté, image brute, EAR)
    numero = 0
    for k, phase in enumerate(reglages["phases"], start=1):
        # Annonce de la phase : 3 secondes pour se préparer, aucune image gardée.
        consigne = "FERMEZ LES YEUX au bip aigu" if phase["etat"] == "ferme" else "Gardez les yeux OUVERTS"
        fin_annonce = time.monotonic() + reglages["preparation_secondes"]
        while time.monotonic() < fin_annonce:
            lu, image = camera.read()
            if not lu:
                continue
            apercu = image.copy()
            ecrire_texte(apercu, [f"Phase {k} sur {len(reglages['phases'])} dans {fin_annonce - time.monotonic():.0f} s",
                                  consigne, phase["texte"], "q : tout arreter"], ORANGE)
            cv2.imshow("Seance photo", apercu)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                arreter(camera)
        if phase["etat"] == "ferme":
            jouer_son(bip_fermer)
        debut = time.monotonic()
        while time.monotonic() - debut < phase["secondes"]:
            lu, image = camera.read()
            if not lu:
                continue
            numero += 1
            ecoule = time.monotonic() - debut
            if numero % reglages["une_image_sur"] == 0 and ecoule >= reglages["marge_secondes"]:
                r = detecteur.trouver(image)
                if r and r["yeux"]:
                    for oeil in r["yeux"]:
                        recoltes.append((phase["etat"], numero, oeil["cote"], oeil["brut"], oeil["ear"]))
            apercu = image.copy()
            ecrire_texte(apercu, ["YEUX FERMES" if phase["etat"] == "ferme" else "YEUX OUVERTS", phase["texte"],
                                  f"Encore {phase['secondes'] - ecoule:.0f} s", "q : tout arreter"],
                         ROUGE if phase["etat"] == "ferme" else VERT)
            cv2.imshow("Seance photo", apercu)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                arreter(camera)
        if phase["etat"] == "ferme":
            jouer_son(bip_ouvrir)
    camera.release()
    cv2.destroyAllWindows()

    # 3. Nettoyage avec l'EAR, puis enregistrement des images.
    ears_ouverts = [e for etat, _, _, _, e in recoltes if etat == "ouvert"]
    if not ears_ouverts:
        sys.exit("Aucun oeil trouvé pendant la séance.")
    limite = reglages["ratio_ear_filtre"] * float(np.median(ears_ouverts))
    seance = datetime.now().strftime("%Y%m%d%H%M%S")
    dossier = chemin(config, "mes_yeux")
    compte = {"open": 0, "closed": 0, "jetes": 0}
    for etat, num, cote, brut, e in recoltes:
        if (etat == "ouvert" and e < limite) or (etat == "ferme" and e >= limite):
            compte["jetes"] += 1
            continue
        classe = "open" if etat == "ouvert" else "closed"
        (dossier / classe).mkdir(exist_ok=True)
        cv2.imwrite(str(dossier / classe / f"{personne}_{seance}_{num:05d}_{NOM_COTE[cote]}.png"), brut)
        compte[classe] += 1
    sauver_json({"personne": personne, "condition": condition, "seance": seance, "limite_ear": limite,
                 "images": compte}, dossier / "seances" / f"{personne}_{seance}.json")
    print(f"Images gardées : {compte['open']} ouvertes, {compte['closed']} fermées ({compte['jetes']} jetées).")
    if compte["closed"] < 0.3 * compte["open"]:
        print("Attention : peu d'yeux fermés gardés. Les yeux étaient ils bien fermés pendant les phases rouges ?")
    print("Quand toutes les séances sont faites : python donnees.py")


if __name__ == "__main__":
    main()
