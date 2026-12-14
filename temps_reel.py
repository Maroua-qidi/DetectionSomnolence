"""Détection de somnolence en direct avec la webcam, ou sur une vidéo enregistrée.

Lancer :
  python temps_reel.py                          webcam du Mac
  python temps_reel.py videos/s01_normale.mp4   une vidéo
Options : `--modele modeles/article.pt`  (sinon on prend le meilleur modèle disponible)
          `--sans-fenetre`                 (traite une vidéo sans l'afficher, plus rapide)
          `--points`                       (affiche les 68 points de Dlib sur le visage, pour une figure)
Touche q pour quitter.

Chaque image passe par : visage (Haar) → 68 points (Dlib) → 2 yeux 40x28 → CNN → PERCLOS → alarme.
On mesure le temps de chaque étape et on écrit un journal image par image dans resultats/temps_reel/.
"""

import argparse
import csv
import time
from datetime import datetime

import cv2
import numpy as np

from modele import charger_modele, proba_ferme
from outils import chemin, conditions_de_mesure, creer_bip, jouer_son, lire_config, relatif, sauver_json
from somnolence import Surveillance
from yeux import DetecteurYeux

VERT, ROUGE, BLANC = (0, 200, 0), (0, 0, 255), (255, 255, 255)


def choisir_fichier_modele(config, demande=None):
    """Le modèle demandé, sinon notre CNN, sinon le CNN de référence.

    Le modèle du réglage fin n'est pas pris par défaut : ses mesures (resultats/reglage_fin.json)
    ne montrent pas de gain net. On peut le choisir avec `--modele modeles/reglage_fin.pt`.
    """
    if demande:
        return demande
    for nom in ("ameliore", "article"):
        fichier = chemin(config, "modeles") / f"{nom}.pt"
        if fichier.exists():
            return fichier
    raise FileNotFoundError("Aucun modèle. Lancez d'abord : python entrainer.py article")


def analyser_image(image, detecteur, modele, normalisation, seuil):
    """Une image → yeux trouvés, EAR, probabilité de fermeture et état (fermé, ouvert ou inconnu)."""
    debut = time.perf_counter()
    resultat = detecteur.trouver(image)
    temps_yeux = time.perf_counter() - debut
    sortie = {"resultat": resultat, "ear": float("nan"), "proba": float("nan"), "ferme": None,
              "ms_yeux": 1000 * temps_yeux, "ms_cnn": 0.0}
    if resultat and resultat["yeux"]:
        debut = time.perf_counter()
        imagettes = np.stack([oeil["imagette"] for oeil in resultat["yeux"]])
        probas = proba_ferme(modele, imagettes, normalisation)
        sortie["ms_cnn"] = 1000 * (time.perf_counter() - debut)
        for oeil, p in zip(resultat["yeux"], probas):
            oeil["proba"] = float(p)
        sortie["proba"] = float(probas.mean())          # moyenne des deux yeux
        sortie["ear"] = float(np.mean([oeil["ear"] for oeil in resultat["yeux"]]))
        sortie["ferme"] = bool(sortie["proba"] >= seuil)
    return sortie


def dessiner(image, mesure, etat, ips, points=False):
    """Cadres des yeux (rouge fermé, vert ouvert) et informations en haut à gauche.

    points = True : on dessine aussi les 68 points de Dlib (jaunes, et bleus pour les 12 points des yeux).
    """
    resultat = mesure["resultat"]
    if resultat and points:
        for numero, (px, py) in enumerate(resultat["points"]):
            couleur = (255, 160, 0) if 36 <= numero <= 47 else (0, 220, 255)
            cv2.circle(image, (int(px), int(py)), 2, couleur, -1)
    if resultat:
        x, y, l, h = resultat["visage"]
        cv2.rectangle(image, (x, y), (x + l, y + h), BLANC, 1)
        for oeil in resultat["yeux"]:
            x0, y0, x1, y1 = oeil["cadre"]
            couleur = ROUGE if mesure["ferme"] else VERT
            cv2.rectangle(image, (x0, y0), (x1, y1), couleur, 2)
    lignes = [f"Yeux : {'inconnus' if mesure['ferme'] is None else 'fermes' if mesure['ferme'] else 'ouverts'}",
              f"PERCLOS : {'attente 30 s' if etat['perclos'] is None else round(etat['perclos'], 2)}",
              f"Clignements : {etat['clignements']}",
              f"Images par seconde : {ips:.1f}"]
    for i, texte in enumerate(lignes):
        cv2.putText(image, texte, (12, 34 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, BLANC, 2)
    if etat["alerte"]:
        message = "ALERTE : yeux fermes trop longtemps" if etat["fermeture_longue"] else "ALERTE : somnolence"
        cv2.putText(image, message, (12, image.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, ROUGE, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?", help="fichier vidéo ; sans rien, la webcam")
    parser.add_argument("--modele", help="fichier .pt du modèle à utiliser")
    parser.add_argument("--sans-fenetre", action="store_true", help="ne pas afficher la vidéo")
    parser.add_argument("--points", action="store_true", help="dessiner les 68 points du visage")
    args = parser.parse_args()

    config = lire_config()
    fichier_modele = choisir_fichier_modele(config, args.modele)
    modele, normalisation, seuil = charger_modele(fichier_modele, config)
    print(f"Modèle : {fichier_modele} (seuil {seuil:.2f})")
    detecteur = DetecteurYeux(config)
    surveillance = Surveillance(config)
    alarme = creer_bip(config, "alarme")

    if args.video:
        capture = cv2.VideoCapture(args.video)
        ips_video = capture.get(cv2.CAP_PROP_FPS) or 30
    else:
        c = config["camera"]
        capture = cv2.VideoCapture(c["numero"])
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, c["largeur"])
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, c["hauteur"])
        capture.set(cv2.CAP_PROP_FPS, c["ips"])
        for _ in range(c["images_ignorees"]):            # premières images souvent noires
            capture.read()
    if not capture.isOpened():
        raise SystemExit("Caméra ou vidéo impossible à ouvrir. Sur Mac : autoriser le Terminal à utiliser la caméra.")

    dossier = chemin(config, "resultats") / "temps_reel"
    dossier.mkdir(exist_ok=True)
    nom = datetime.now().strftime("%Y%m%d_%H%M%S")
    journal = open(dossier / f"{nom}.csv", "w", newline="", encoding="utf-8")
    ecrivain = csv.writer(journal)
    ecrivain.writerow(["image", "temps_s", "ferme", "proba_fermee", "ear", "perclos", "alerte", "ms_yeux", "ms_cnn", "ms_total"])

    numero, debut, durees = 0, time.monotonic(), []
    while True:
        lu, image = capture.read()
        if not lu:
            break
        depart = time.perf_counter()
        t = numero / ips_video if args.video else time.monotonic() - debut
        mesure = analyser_image(image, detecteur, modele, normalisation, seuil)
        etat = surveillance.mettre_a_jour(t, mesure["ferme"])
        if etat["sonner"]:
            jouer_son(alarme)
        duree = time.perf_counter() - depart
        durees.append(duree)
        ips = 1 / max(np.mean(durees[-30:]), 1e-6)       # moyenne sur les 30 dernières images
        ecrivain.writerow([numero, round(t, 3), mesure["ferme"], round(mesure["proba"], 4), round(mesure["ear"], 4),
                           etat["perclos"], etat["alerte"], round(mesure["ms_yeux"], 2), round(mesure["ms_cnn"], 2),
                           round(1000 * duree, 2)])
        numero += 1
        if args.sans_fenetre:
            continue
        dessiner(image, mesure, etat, ips, args.points)
        cv2.imshow("Detection de somnolence (q pour quitter)", image)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    journal.close()
    if not args.sans_fenetre:
        cv2.destroyAllWindows()
    if durees:
        resume = {"source": args.video or "webcam", "modele": relatif(fichier_modele), "images": numero,
                  "ms_par_image_moyen": round(1000 * float(np.mean(durees)), 2),
                  "images_par_seconde_traitement": round(1 / float(np.mean(durees)), 2),
                  "conditions": conditions_de_mesure("cpu")}
        sauver_json(resume, dossier / f"{nom}.json")
        print(f"{numero} images, {resume['images_par_seconde_traitement']} images par seconde de traitement.")


if __name__ == "__main__":
    main()
