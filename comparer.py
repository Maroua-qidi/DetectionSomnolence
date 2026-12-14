"""Comparaison du CNN et de l'EAR sur nos vidéos annotées.

Lancer :  `python comparer.py`   (autre modèle : `python comparer.py --modele modeles/article.pt`)

Pour chaque vidéo qui a une annotation (videos/*_annotation.json), on compare à la vérité :
  1. le CNN (probabilité de fermeture >= seuil du modèle) ;
  2. l'EAR avec un seuil fixe de 0.2, la valeur la plus courante ;
  3. l'EAR calibré : 75 % de l'EAR médian de la personne pendant la phase "ecran" (yeux ouverts).
On mesure image par image, puis fermeture par fermeture, puis l'erreur sur le PERCLOS.
L'aire ROC ne dépend d'aucun seuil : elle dit si la méthode sépare bien fermé et ouvert,
quel que soit le seuil choisi (pour l'EAR, fixe ou calibré, c'est donc la même).
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

import mesures
from annoter import etiquettes_toutes
from modele import charger_modele
from outils import chemin, conditions_de_mesure, lire_config, lire_json, relatif, sauver_json
from temps_reel import analyser_image, choisir_fichier_modele
from yeux import DetecteurYeux


def mesurer_video(fichier, fichier_modele, config):
    """Probabilité CNN et EAR pour chaque image de la vidéo. Calculé une fois puis gardé."""
    cache = fichier.with_name(f"{fichier.stem}_mesures_{Path(fichier_modele).stem}.npz")
    if cache.exists():
        return dict(np.load(cache))
    modele, normalisation, seuil = charger_modele(fichier_modele, config)
    detecteur = DetecteurYeux(config)
    capture = cv2.VideoCapture(str(fichier))
    probas, ears = [], []
    while True:
        lu, image = capture.read()
        if not lu:
            break
        m = analyser_image(image, detecteur, modele, normalisation, seuil)
        probas.append(m["proba"])
        ears.append(m["ear"])
    resultat = {"proba": np.array(probas), "ear": np.array(ears), "seuil": np.array(seuil)}
    np.savez(cache, **resultat)
    return resultat


def segments(ferme):
    """Liste des fermetures (début, fin) dans un tableau de vrai ou faux."""
    bords = np.diff(np.concatenate([[0], ferme.astype(int), [0]]))
    return list(zip(np.flatnonzero(bords == 1), np.flatnonzero(bords == -1)))


def fermetures_trouvees(vrai, predit):
    """Part des vraies fermetures touchées par une fermeture prédite, et part des prédites qui sont vraies."""
    seg_vrai, seg_predit = segments(vrai), segments(predit)
    chevauche = lambda a, b: a[0] < b[1] and b[0] < a[1]
    rappel = np.mean([any(chevauche(v, p) for p in seg_predit) for v in seg_vrai]) if seg_vrai else float("nan")
    precision = np.mean([any(chevauche(p, v) for v in seg_vrai) for p in seg_predit]) if seg_predit else float("nan")
    return {"vraies_fermetures": len(seg_vrai), "fermetures_predites": len(seg_predit),
            "rappel_fermetures": float(rappel), "precision_fermetures": float(precision)}


def erreur_perclos(vrai, predit, temps, fenetre):
    """Erreur moyenne sur le PERCLOS, calculé sur des fenêtres de 30 s qui se suivent."""
    erreurs = []
    for debut in np.arange(temps[0], temps[-1] - fenetre + 1e-9, fenetre):
        dans = (temps >= debut) & (temps < debut + fenetre)
        if dans.sum() > 0:
            erreurs.append(abs(predit[dans].mean() - vrai[dans].mean()))
    return float(np.mean(erreurs)) if erreurs else float("nan")


def dessiner_comparaison(resultats, sortie, reglages, dpi, ordre=()):
    """Histogramme de la précision équilibrée de chaque méthode, vidéo par vidéo puis sur toutes.

    reglages : couleurs, taille et axe du graphique (config.yaml, comparaison, graphique).
    ordre : les conditions dans l'ordre voulu (les autres vidéos viennent après).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    condition = lambda v: (Path(v).stem.split("_") + [Path(v).stem])[1]   # nom : personne, condition, puis date ; on garde la condition
    rang = lambda v: (list(ordre).index(condition(v)) if condition(v) in ordre else len(ordre), v)
    videos = sorted((v for v in resultats if v.endswith((".mp4", ".avi"))), key=rang)
    groupes = [(condition(v), resultats[v]) for v in videos]
    groupes.append(("les 3 vidéos" if len(videos) == 3 else "toutes", resultats["toutes_les_videos"]))
    methodes = [("CNN", "Notre CNN"), ("EAR fixe", "EAR, seuil fixe"), ("EAR calibre", "EAR, seuil réglé")]
    figure, ax = plt.subplots(figsize=tuple(reglages["taille"]))
    largeur = 0.26
    for k, (cle, nom) in enumerate(methodes):
        x = np.arange(len(groupes)) + (k - 1) * largeur
        valeurs = [100 * g[cle]["precision_equilibree"] for _, g in groupes]
        barres = ax.bar(x, valeurs, largeur, label=nom, color=reglages["couleurs"][cle])
        for b, v in zip(barres, valeurs):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}".replace(".", ","), ha="center",
                    va="bottom", fontsize=9)
    ax.set_xticks(np.arange(len(groupes)), [nom for nom, _ in groupes])
    ax.set_ylim(*reglages["axe"])
    ax.set_ylabel("Précision équilibrée (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout()
    figure.savefig(sortie, dpi=dpi)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modele", help="fichier .pt du modèle à utiliser")
    args = parser.parse_args()
    config = lire_config()
    fichier_modele = choisir_fichier_modele(config, args.modele)
    c = config["comparaison"]
    annotations = sorted(chemin(config, "videos").glob("*_annotation.json"))
    if not annotations:
        raise SystemExit("Aucune vidéo annotée. Lancez d'abord : python annoter.py videos/ma_video.mp4")

    noms = ("CNN", "EAR fixe", "EAR calibre")
    resultats, tout = {}, {"verite": [], **{nom: {"score": [], "predit": []} for nom in noms}}
    erreurs_perclos = {nom: [] for nom in noms}
    for fichier_annotation in annotations:
        annotation = lire_json(fichier_annotation)
        video = fichier_annotation.with_name(annotation["video"])
        print(f"Vidéo {video.name}")
        m = mesurer_video(video, fichier_modele, config)
        n = len(m["proba"])
        verite = etiquettes_toutes(sorted(annotation["changements"]), n)
        # Temps de chaque image, et phase "ecran" pour calibrer l'EAR.
        infos = video.with_suffix(".json")
        if infos.exists():
            seance = lire_json(infos)
            temps = np.array(seance["temps_images"][:n])
            if len(temps) < n:                                        # temps incomplets : temps théoriques
                temps = np.arange(n) / config["camera"]["ips"]
            phase = next(p for p in seance["phases"] if p["nom"] == c["phase_calibration"])
            calibration = (temps >= phase["debut"]) & (temps < phase["fin"])
        else:
            temps = np.arange(n) / config["camera"]["ips"]
            calibration = verite == "ouvert"
        seuil_calibre = c["ratio_ear_calibre"] * np.nanmedian(m["ear"][calibration])

        garde = (verite != "exclu") & ~np.isnan(m["ear"])           # yeux trouvés et image utilisable
        vrai = verite[garde] == "ferme"
        # Score de fermeture de chaque méthode (plus il est haut, plus l'oeil est fermé) et son seuil.
        # Pour l'EAR, un petit EAR veut dire fermé : le score est donc moins l'EAR.
        methodes = {
            "CNN": (m["proba"][garde], float(m["seuil"]), float(m["seuil"])),
            "EAR fixe": (-m["ear"][garde], -c["seuil_ear_fixe"], c["seuil_ear_fixe"]),
            "EAR calibre": (-m["ear"][garde], -seuil_calibre, float(seuil_calibre)),
        }
        etiquettes = np.where(vrai, 0, 1)                            # 0 fermé, 1 ouvert
        resultats[video.name] = {"images": n, "images_gardees": int(garde.sum())}
        for nom, (score, seuil_score, seuil) in methodes.items():
            predit = score >= seuil_score
            erreur = erreur_perclos(vrai, predit, temps[garde], config["somnolence"]["fenetre_secondes"])
            resultats[video.name][nom] = {
                **mesures.calculer(etiquettes, score, seuil_score), "seuil": seuil,
                **fermetures_trouvees(vrai, predit), "erreur_perclos": erreur,
            }
            tout[nom]["score"].append(score)
            tout[nom]["predit"].append(predit)
            erreurs_perclos[nom].append(erreur)
        tout["verite"].append(vrai)

    etiquettes = np.where(np.concatenate(tout["verite"]), 0, 1)
    resultats["toutes_les_videos"] = {}
    for nom in noms:
        r = mesures.calculer(etiquettes, np.concatenate(tout[nom]["predit"]).astype(float), 0.5)
        r["aire_roc"] = mesures.aire_roc(etiquettes, np.concatenate(tout[nom]["score"]))
        r["seuil"] = None                                            # le seuil peut changer d'une vidéo à l'autre
        r["erreur_perclos_moyenne"] = float(np.nanmean(erreurs_perclos[nom]))
        resultats["toutes_les_videos"][nom] = r
    resultats["modele"] = relatif(fichier_modele)
    resultats["conditions"] = conditions_de_mesure()
    sauver_json(resultats, chemin(config, "resultats") / "comparaison.json")
    dessiner_comparaison(resultats, chemin(config, "resultats") / "comparaison.png", c["graphique"],
                         config["figures"]["dpi"], config["enregistrement"]["conditions"])
    print("Toutes les vidéos :")
    for nom, r in resultats["toutes_les_videos"].items():
        print(f"  {nom:12s} précision équilibrée {r['precision_equilibree']:.3f}   fermés trouvés {r['rappel_ferme']:.3f}   "
              f"aire ROC {r['aire_roc']:.3f}   erreur PERCLOS {r['erreur_perclos_moyenne']:.3f}")


if __name__ == "__main__":
    main()
