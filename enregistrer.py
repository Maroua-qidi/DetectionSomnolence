"""Séance filmée guidée (environ 4 minutes) pour tester le système sur de vraies vidéos.

Lancer :  python enregistrer.py s01 normale
  s01     : code de la personne (jamais son nom)
  normale : condition, parmi celles de config.yaml (normale, faible, lunettes)

Le programme affiche une consigne par phase. Pendant certaines phases, des bips guident :
bip aigu = fermez les yeux, bip grave = ouvrez les yeux.
La vidéo enregistrée ne contient pas les consignes. Les temps des phases et des bips
sont sauvés dans un fichier json à côté de la vidéo.
"""

import sys
import time
from datetime import datetime

import cv2

from outils import chemin, creer_bip, jouer_son, lire_config, sauver_json

BLANC, VERT = (255, 255, 255), (0, 200, 0)


def ecrire_texte(image, lignes, couleur=BLANC):
    for i, texte in enumerate(lignes):
        cv2.putText(image, texte, (20, 50 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, couleur, 2)


def ouvrir_enregistreur(base, ips, taille):
    """Essaie plusieurs formats vidéo jusqu'à en trouver un qui marche sur cette machine."""
    for code, extension in (("avc1", ".mp4"), ("mp4v", ".mp4"), ("MJPG", ".avi")):
        fichier = base.with_suffix(extension)
        ecrivain = cv2.VideoWriter(str(fichier), cv2.VideoWriter_fourcc(*code), ips, taille)
        if ecrivain.isOpened():
            return ecrivain, fichier
    raise SystemExit("Impossible d'écrire une vidéo sur cette machine.")


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage : python enregistrer.py s01 normale")
    personne, condition = sys.argv[1], sys.argv[2]
    config = lire_config()
    if condition not in config["enregistrement"]["conditions"]:
        sys.exit(f"Condition inconnue. Choix : {config['enregistrement']['conditions']}")
    phases = config["enregistrement"]["phases"]
    bip_fermer, bip_ouvrir = creer_bip(config, "bip_fermer"), creer_bip(config, "bip_ouvrir")

    c = config["camera"]
    camera = cv2.VideoCapture(c["numero"])
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, c["largeur"])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, c["hauteur"])
    camera.set(cv2.CAP_PROP_FPS, c["ips"])
    for _ in range(c["images_ignorees"]):
        camera.read()
    lu, image = camera.read()
    if not lu:
        sys.exit("Caméra impossible à lire. Sur Mac : autoriser le Terminal à utiliser la caméra.")
    hauteur, largeur = image.shape[:2]

    # 1. Placement : la personne se met face à la caméra et appuie sur espace.
    while True:
        lu, image = camera.read()
        apercu = image.copy()
        ecrire_texte(apercu, ["Placez votre visage au centre", "Espace : commencer   q : quitter"])
        cv2.imshow("Enregistrement", apercu)
        touche = cv2.waitKey(1) & 0xFF
        if touche == ord(" "):
            break
        if touche == ord("q"):
            sys.exit()

    # 2. Enregistrement des phases.
    nom = f"{personne}_{condition}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ecrivain, fichier = ouvrir_enregistreur(chemin(config, "videos") / nom, c["ips"], (largeur, hauteur))
    temps_images, infos_phases, bips = [], [], []
    debut = time.monotonic()
    arret = False
    for phase in phases:
        if arret:
            break
        debut_phase = time.monotonic() - debut
        prochains_bips = []
        if "bip_toutes" in phase:                         # instants des bips dans cette phase
            for t in range(phase["bip_toutes"], phase["secondes"], phase["bip_toutes"]):
                prochains_bips += [(debut_phase + t, "fermer"), (debut_phase + t + phase["bip_duree"], "ouvrir")]
        while time.monotonic() - debut < debut_phase + phase["secondes"]:
            lu, image = camera.read()
            if not lu:
                continue
            t = time.monotonic() - debut
            ecrivain.write(image)                         # la vidéo est enregistrée sans texte
            temps_images.append(round(t, 4))
            while prochains_bips and t >= prochains_bips[0][0]:
                instant, type_bip = prochains_bips.pop(0)
                jouer_son(bip_fermer if type_bip == "fermer" else bip_ouvrir)
                bips.append({"temps": round(t, 3), "type": type_bip})
            reste = debut_phase + phase["secondes"] - t
            apercu = image.copy()
            ecrire_texte(apercu, [phase["texte"], f"Phase {phase['nom']} : encore {reste:.0f} s"], VERT)
            cv2.imshow("Enregistrement", apercu)
            if cv2.waitKey(1) & 0xFF == ord("q"):     # q : on arrête la séance (la vidéo est gardée)
                arret = True
                break
        infos_phases.append({"nom": phase["nom"], "debut": round(debut_phase, 3), "fin": round(time.monotonic() - debut, 3)})

    ecrivain.release()
    camera.release()
    cv2.destroyAllWindows()
    duree = temps_images[-1] - temps_images[0] if len(temps_images) > 1 else 0
    sauver_json({"personne": personne, "condition": condition, "video": fichier.name,
                 "images": len(temps_images), "ips_mesure": round((len(temps_images) - 1) / duree, 2) if duree else None,
                 "phases": infos_phases, "bips": bips, "temps_images": temps_images},
                fichier.with_suffix(".json"))
    print(f"Vidéo enregistrée : {fichier}")


if __name__ == "__main__":
    main()
