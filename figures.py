"""Figures du rapport et de la présentation, faites avec nos propres images (textes en français).

Lancer :  python figures.py                          (dernière vidéo en lumière normale du dossier videos)
          python figures.py videos/<nom>.mp4         (une autre vidéo)
          python figures.py chemin/vers/photo.png    (une photo)
Option :  --modele modeles/article.pt                (modèle utilisé pour la figure du CNN)

Trois figures, dans docs/figures :
  1. schema_algorithme.png : les étapes, du visage à la détection de la somnolence ;
  2. zone_des_yeux.png     : le cadre de l'oeil (X_e, Y_e, W_e, H_e) et les 6 points de l'EAR ;
  3. structure_cnn.png     : les couches du CNN, avec les vraies cartes calculées sur notre oeil.
Dans une vidéo, on cherche dans les phases choisies dans config.yaml une image aux yeux bien ouverts
(EAR au dessus de la médiane) où les deux yeux ont presque le même EAR : rien ne cache le visage.
On ajoute deux images voisines, à une seconde d'écart, pour le schéma.
Option :  --image 1120   (pour imposer une image précise de la vidéo)
"""

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                         # on enregistre l'image sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import patheffects
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from modele import charger_modele, normaliser, proba_ferme
from outils import chemin, lire_config, lire_json
from temps_reel import choisir_fichier_modele
from yeux import DetecteurYeux

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})
JAUNE_BGR = (0, 215, 255)
JAUNE, VIOLET, ORANGE, BLEU, VERT, ROUGE = "#f2c230", "#c07ad6", "#f08a24", "#2f7fd0", "#2e9d5b", "#e0453a"
BLEU_CLAIR = "#d8ecf3"
CONTOUR = [patheffects.withStroke(linewidth=3, foreground="black")]   # texte blanc lisible sur tout fond
# Fin de chaque couche dans modele.couches (voir modele.py).
FIN = {"C1": 3, "S1": 4, "C2": 7, "S2": 8}


def video_par_defaut(config):
    dossier = chemin(config, "videos")
    videos = sorted(f for f in dossier.iterdir()
                    if f.suffix in (".mp4", ".avi") and f"_{config['figures']['condition']}_" in f.name)
    if not videos:
        raise SystemExit(f"Aucune vidéo « {config['figures']['condition']} » dans {dossier}.")
    return videos[-1]                                         # la plus récente (la date est dans le nom)


def choisir_images(source, config, detecteur, imposee=None):
    """Trois (image, détection) avec les deux yeux trouvés. La dernière est l'image principale."""
    if source.suffix.lower() in (".png", ".jpg", ".jpeg"):
        image = cv2.imread(str(source))
        r = detecteur.trouver(image) if image is not None else None
        if not (r and len(r["yeux"]) == 2):
            raise SystemExit("Pas de visage avec les deux yeux sur cette photo.")
        return [(image, r)] * 3
    reglages = config["figures"]
    capture = cv2.VideoCapture(str(source))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    ips = capture.get(cv2.CAP_PROP_FPS) or config["camera"]["ips"]
    debut, fin = 0, total
    infos = source.with_suffix(".json")
    if infos.exists():                                        # on se limite à la phase choisie
        seance = lire_json(infos)
        phases = [p for p in seance["phases"] if p["nom"] in reglages["phases"]]
        if phases:
            temps = np.array(seance["temps_images"])
            dans = np.flatnonzero((temps >= min(p["debut"] for p in phases)) & (temps < max(p["fin"] for p in phases)))
            if len(dans):
                debut, fin = int(dans[0]), int(dans[-1]) + 1
    ears = {}
    capture.set(cv2.CAP_PROP_POS_FRAMES, debut)
    for i in range(debut, fin):
        lu, image = capture.read()
        if not lu:
            break
        if (i - debut) % reglages["une_image_sur"] == 0:
            r = detecteur.trouver(image)
            if r and len(r["yeux"]) == 2:
                ears[i] = [o["ear"] for o in r["yeux"]]
    if not ears:
        raise SystemExit("Aucune image avec les deux yeux dans cette vidéo.")
    mediane = float(np.median([np.mean(e) for e in ears.values()]))
    ouvertes = [i for i, e in ears.items() if np.mean(e) >= mediane]
    meilleure = imposee if imposee is not None else min(ouvertes, key=lambda i: (abs(ears[i][0] - ears[i][1]),
                                                                                 -np.mean(ears[i])))
    ears.setdefault(meilleure, [0.0, 0.0])
    cibles = (meilleure - ips, meilleure + ips, meilleure)
    choisies = []
    for cible in cibles:
        i = min(ears, key=lambda j: abs(j - cible))
        capture.set(cv2.CAP_PROP_POS_FRAMES, i)
        lu, image = capture.read()
        r = detecteur.trouver(image) if lu else None
        if r and len(r["yeux"]) == 2:
            choisies.append((image, r))
    if not choisies:
        raise SystemExit("Images illisibles dans cette vidéo.")
    while len(choisies) < 3:
        choisies.insert(0, choisies[0])
    print(f"Image principale de {source.name} : image {meilleure}, EAR des deux yeux "
          f"{choisies[-1][1]['yeux'][0]['ear']:.2f} et {choisies[-1][1]['yeux'][1]['ear']:.2f}")
    return choisies


def en_gris(image):
    """Image en gris (comme le voit le programme), sur 3 canaux pour y dessiner en couleur."""
    return cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def visage_annote(image, r, marge, points=True, yeux=False):
    """Carré autour du visage, en gris, avec le cadre du visage, les 68 points ou les cadres des yeux (RGB)."""
    dessin = en_gris(image)
    e = max(2, image.shape[1] // 450)
    x, y, l, h = r["visage"]
    cv2.rectangle(dessin, (x, y), (x + l, y + h), JAUNE_BGR, e)
    if points:
        for px, py in r["points"]:
            cv2.circle(dessin, (int(round(px)), int(round(py))), e + 1, (255, 255, 255), -1)
    if yeux:
        for o in r["yeux"]:
            x0, y0, x1, y1 = o["cadre"]
            cv2.rectangle(dessin, (x0, y0), (x1, y1), JAUNE_BGR, e)
    cote = int(max(l, h) * (1 + marge))
    cx, cy = x + l // 2, y + h // 2
    x0 = int(np.clip(cx - cote // 2, 0, max(0, image.shape[1] - cote)))
    y0 = int(np.clip(cy - cote // 2, 0, max(0, image.shape[0] - cote)))
    return cv2.cvtColor(dessin[y0:y0 + cote, x0:x0 + cote], cv2.COLOR_BGR2RGB)


def boite(ax, x, y, l, h, couleur, style="-", fond="none", lw=1.6, arrondi=1.5):
    ax.add_patch(FancyBboxPatch((x, y), l, h, boxstyle=f"round,pad=0,rounding_size={arrondi}",
                                fill=fond != "none", facecolor=fond, edgecolor=couleur, linestyle=style, linewidth=lw))


def etiquette(ax, x, y, l, h, texte, fond=BLEU_CLAIR, taille=11):
    ax.add_patch(Rectangle((x, y), l, h, facecolor=fond, edgecolor="black", linewidth=0.8))
    ax.text(x + l / 2, y + h / 2, texte, ha="center", va="center", fontsize=taille, linespacing=1.3)


def fleche_epaisse(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=22, linewidth=3, color="black"))


def pile(ax, images, x, y, l, h, decalage, bord=None):
    """Images empilées : la première est au fond (en haut à gauche), la dernière devant."""
    n = len(images)
    for k, image in enumerate(images):
        dx = dy = (n - 1 - k) * decalage
        x0, y0 = x - dx, y + dy
        ax.imshow(image, extent=(x0, x0 + l, y0, y0 + h), cmap="gray", interpolation="nearest", zorder=2 + k)
        ax.add_patch(Rectangle((x0, y0), l, h, fill=False, edgecolor=bord or "#555555",
                               linewidth=1.4 if bord else 0.6, zorder=2 + k))


def figure_algorithme(choisies, config, sortie):
    marge = config["figures"]["marge_visage"]
    figure, ax = plt.subplots(figsize=(15, 4.4))
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 44)
    ax.set_aspect("equal")
    ax.axis("off")
    figure.subplots_adjust(0, 0, 1, 1)
    boite(ax, 1, 1, 148, 42, "black", lw=1.2, arrondi=2.5)
    for x, l in ((4, 31), (44, 41), (94, 24), (127, 20)):
        boite(ax, x, 4, l, 36, ORANGE, style=(0, (4, 3)), lw=2, arrondi=2.5)
    fleche_epaisse(ax, 36.5, 42.5, 24)
    fleche_epaisse(ax, 86.5, 92.5, 24)
    fleche_epaisse(ax, 119.5, 125.5, 24)

    # 1. Visage et 68 points.
    pile(ax, [visage_annote(im, r, marge, points=True) for im, r in choisies], 11, 14, 20, 20, 2)
    etiquette(ax, 6.5, 6, 26, 6.5, "Détection du visage\net des 68 points")
    # 2. Zone des yeux et imagettes.
    pile(ax, [visage_annote(im, r, marge, points=False, yeux=True) for im, r in choisies], 51, 14, 20, 20, 2)
    yeux = [cv2.cvtColor(r["yeux"][0]["brut"], cv2.COLOR_GRAY2RGB) for _, r in choisies]
    pile(ax, yeux, 74.5, 19, 9, 6.3, 1.2)
    etiquette(ax, 50, 6, 29, 6.5, "Extraction de la zone des yeux")
    # 3. Réseau de neurones.
    couches = [(106, 17, 3), (106, 25.5, 4), (106, 34, 2)]
    noeuds = [[(cx + (k - (n - 1) / 2) * 4.6, cy) for k in range(n)] for cx, cy, n in couches]
    for bas, haut in zip(noeuds, noeuds[1:]):
        for a in bas:
            for b in haut:
                ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black",
                                                               shrinkA=8, shrinkB=8, mutation_scale=7))
    t = np.linspace(-1, 1, 20)
    for k, niveau in enumerate(noeuds):
        for cx, cy in niveau:
            ax.add_patch(Circle((cx, cy), 1.7, facecolor="white", edgecolor="black", linewidth=0.9, zorder=3))
            if k > 0:                                         # petite courbe en S : la fonction d'activation
                ax.plot(cx + 1.1 * t, cy + 1.0 * np.tanh(2.5 * t), color="black", lw=0.8, zorder=4)
    etiquette(ax, 95.5, 6, 21, 6.5, "Reconnaissance de\nl'état par le CNN", taille=10.5)
    # 4. PERCLOS, clignements, somnolence.
    etiquette(ax, 129, 30, 16, 5, "PERCLOS", fond="white", taille=10.5)
    etiquette(ax, 129, 20.5, 16, 6.5, "Fréquence des\nclignements", fond="white", taille=10.5)
    etiquette(ax, 128.5, 6, 17, 6.5, "Détection de\nla somnolence", taille=10.5)
    figure.savefig(sortie, dpi=config["figures"]["dpi"], bbox_inches="tight", pad_inches=0.05)
    plt.close(figure)


def double_fleche(ax, a, b, couleur, lw=1.2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>", mutation_scale=9, linewidth=lw, color=couleur,
                                 shrinkA=0, shrinkB=0, zorder=6))


def figure_zone_des_yeux(image, r, config, sortie):
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    p = r["points"]
    oeil = r["yeux"][0]                                       # l'oeil droit de la personne (à gauche sur l'image)
    numeros = config["vision"]["points_oeil_droit"]
    P = {k + 1: p[n] for k, n in enumerate(numeros)}          # P1 à P6
    x0, y0, x1, y1 = oeil["cadre"]
    X_e = float(np.linalg.norm(P[4] - P[1]))
    W_e = config["vision"]["facteur_largeur"] * X_e
    H_e = W_e * config["image"]["hauteur"] / config["image"]["largeur"]
    Y_e = H_e / 2
    centre = (P[1] + P[4]) / 2
    fx, fy, fl, fh = r["visage"]

    figure, (a, b) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.45, 1]})
    # (a) Visage : cadre, 68 points, cadres des yeux, et les mesures du cadre de l'oeil droit.
    gx0 = int(max(0, min(fx - 0.05 * fl, x0 - 0.75 * W_e)))
    gx1 = int(min(gris.shape[1], fx + 1.05 * fl))
    gy0 = int(max(0, min(fy - 0.06 * fh, p[17:27, 1].min() - 1.3 * H_e)))
    gy1 = int(min(gris.shape[0], y1 + 1.6 * H_e))
    a.imshow(gris[gy0:gy1, gx0:gx1], cmap="gray", extent=(gx0, gx1, gy1, gy0), interpolation="bicubic")
    a.add_patch(Rectangle((fx, fy), fl, fh, fill=False, edgecolor=JAUNE, linewidth=1.8))
    a.scatter(p[:, 0], p[:, 1], s=9, color="white", zorder=5)
    for o in r["yeux"]:
        c0, c1, c2, c3 = o["cadre"]
        a.add_patch(Rectangle((c0, c1), c2 - c0, c3 - c1, fill=False, edgecolor=JAUNE, linewidth=1.8))
    # X_e : entre les deux coins de l'oeil, au dessus du cadre.
    haut = y0 - 0.75 * H_e
    for P_coin in (P[1], P[4]):
        a.plot([P_coin[0], P_coin[0]], [P_coin[1], haut - 0.15 * H_e], color=BLEU, lw=1.1)
    double_fleche(a, (P[1][0], haut), (P[4][0], haut), BLEU)
    a.text(centre[0], haut - 0.25 * H_e, r"$X_e$", ha="center", va="bottom", fontsize=16, color="white",
           path_effects=CONTOUR)
    # W_e : largeur du cadre, en dessous.
    bas = y1 + 0.45 * H_e
    for xc in (x0, x1):
        a.plot([xc, xc], [y1, bas + 0.2 * H_e], color="black", lw=2.2)
    double_fleche(a, (x0, bas), (x1, bas), BLEU)
    a.text((x0 + x1) / 2, bas + 0.15 * H_e, r"$W_e$", ha="center", va="top", fontsize=16, color="white",
           path_effects=CONTOUR)
    # H_e : hauteur du cadre, à droite.
    droite = x1 + 0.13 * W_e
    for yc in (y0, y1):
        a.plot([x1, droite + 0.07 * W_e], [yc, yc], color="black", lw=1.6)
    double_fleche(a, (droite, y0), (droite, y1), BLEU)
    a.text(droite + 0.03 * W_e, (y0 + y1) / 2, r"$H_e$", ha="left", va="center", fontsize=16, color="white",
           path_effects=CONTOUR)
    # Y_e : de la ligne des coins au haut du cadre, à gauche.
    gauche = x0 - 0.32 * W_e
    for yc in (y0, centre[1]):
        a.plot([gauche - 0.1 * W_e, x0 + 0.25 * W_e], [yc, yc], color=BLEU, lw=1.1)
    double_fleche(a, (gauche, y0), (gauche, centre[1]), BLEU)
    a.text(gauche - 0.04 * W_e, (y0 + centre[1]) / 2, r"$Y_e$", ha="right", va="center", fontsize=16,
           color="white", path_effects=CONTOUR)
    a.set_xlim(gx0, gx1)
    a.set_ylim(gy1, gy0)
    a.axis("off")
    a.set_title("(a) Extraction de la zone des yeux", fontsize=13)
    a.text(0.5, -0.04, rf"$X_e = |P_1 - P_4| = {X_e:.0f}$ px     $W_e = 1{{,}}6\,X_e = {W_e:.0f}$ px     "
                       rf"$H_e = 0{{,}}7\,W_e = {H_e:.0f}$ px     $Y_e = H_e\,/\,2 = {Y_e:.0f}$ px",
           transform=a.transAxes, ha="center", va="top", fontsize=11.5)

    # (b) Zoom sur l'oeil : les 6 points et les trois distances de l'EAR.
    zx0, zx1 = int(max(0, x0 - 0.12 * W_e)), int(min(gris.shape[1], x1 + 0.12 * W_e))
    zy0, zy1 = int(max(0, y0 - 0.3 * H_e)), int(min(gris.shape[0], y1 + 0.45 * H_e))
    b.imshow(gris[zy0:zy1, zx0:zx1], cmap="gray", extent=(zx0, zx1, zy1, zy0), interpolation="bicubic")
    double_fleche(b, P[2], P[6], VERT, lw=1.6)
    double_fleche(b, P[3], P[5], VERT, lw=1.6)
    double_fleche(b, P[1], P[4], ORANGE, lw=1.6)
    for k, point in P.items():
        b.scatter(*point, s=40, color=ROUGE, edgecolor="white", linewidth=0.8, zorder=7)
    ecart = 0.07 * W_e
    positions = {1: (-ecart, 0, "right", "center"), 4: (ecart, 0, "left", "center"),
                 2: (0, -ecart, "center", "bottom"), 3: (0, -ecart, "center", "bottom"),
                 5: (0, ecart, "center", "top"), 6: (0, ecart, "center", "top")}
    for k, (dx, dy, ha, va) in positions.items():
        b.text(P[k][0] + dx, P[k][1] + dy, rf"$P_{k}$", ha=ha, va=va, fontsize=15, color="white", zorder=8,
               path_effects=CONTOUR)
    fond = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5)

    def sur_le_segment(A, B, y):
        """Abscisse du point du segment AB qui a l'ordonnée y."""
        return A[0] + (y - A[1]) / (B[1] - A[1] + 1e-9) * (B[0] - A[0])

    y26, y35 = (centre[1] + P[6][1]) / 2, (centre[1] + P[5][1]) / 2      # sous la ligne des coins
    b.text(sur_le_segment(P[2], P[6], y26) - 0.025 * W_e, y26, r"$|P_2 - P_6|$", ha="right", va="center",
           fontsize=12, color=VERT, bbox=fond, zorder=8)
    b.text(sur_le_segment(P[3], P[5], y35) + 0.025 * W_e, y35, r"$|P_3 - P_5|$", ha="left", va="center",
           fontsize=12, color=VERT, bbox=fond, zorder=8)
    b.text(centre[0], max(P[5][1], P[6][1]) + 0.32 * H_e, r"$|P_1 - P_4|$", ha="center", va="top", fontsize=12,
           color=ORANGE, bbox=fond, zorder=8)
    b.set_xlim(zx0, zx1)
    b.set_ylim(zy1, zy0)
    b.axis("off")
    b.set_title("(b) Les 6 points de l'EAR", fontsize=13)
    b.text(0.5, -0.04, r"$\mathrm{EAR} = \frac{|P_2 - P_6| + |P_3 - P_5|}{2\,|P_1 - P_4|}$" +
           rf"$\, = {oeil['ear']:.2f}$".replace(".", "{,}"), transform=b.transAxes, ha="center", va="top",
           fontsize=15)
    figure.tight_layout()
    figure.savefig(sortie, dpi=config["figures"]["dpi"], bbox_inches="tight", pad_inches=0.1)
    plt.close(figure)


def figure_cnn(r, modele, normalisation, seuil, config, sortie):
    imagette = r["yeux"][0]["imagette"]
    x = normaliser(imagette, normalisation)
    with torch.no_grad():
        cartes = {nom: modele.couches[:fin](x)[0].numpy() for nom, fin in FIN.items()}
    ferme = bool(proba_ferme(modele, imagette[None], normalisation)[0] >= seuil)

    def choix(nom, n=6):
        """Les n cartes les plus actives, de la moins active (au fond) à la plus active (devant)."""
        return list(np.argsort(cartes[nom].mean(axis=(1, 2)))[-n:])

    def vues(nom, numeros):
        sortie_vues = []
        for k in numeros:
            c = cartes[nom][k]
            sortie_vues.append((c - c.min()) / (c.max() - c.min() + 1e-8))
        return sortie_vues

    figure, ax = plt.subplots(figsize=(15, 4.0))
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 40)
    ax.set_aspect("equal")
    ax.axis("off")
    figure.subplots_adjust(0, 0, 1, 1)
    ax.add_patch(Polygon([(1, 2), (89, 2), (94, 28), (6, 28)], closed=True, fill=False, edgecolor="#1f2a80",
                         linestyle=(0, (4, 3)), linewidth=1.6))
    ax.add_patch(Polygon([(96, 0.5), (136, 0.5), (141, 32), (101, 32)], closed=True, fill=False, edgecolor=VIOLET,
                         linestyle=(0, (4, 3)), linewidth=1.6))
    # Entrée : notre imagette.
    ax.imshow(imagette, cmap="gray", extent=(6, 16, 15, 22), interpolation="nearest")
    ax.add_patch(Rectangle((6, 15), 10, 7, fill=False, edgecolor="#555555", linewidth=0.8))
    # Couches de convolution (jaune) et de sous échantillonnage (violet), avec les vraies cartes.
    n1, n2 = choix("C1"), choix("C2")
    decalage, fond_pile = 1.0, 5.0                            # 6 cartes : la dernière est 5 fois décalée
    couches = [("C1", n1, 25, 10, 12, 8, JAUNE), ("S1", n1, 46, 12, 6, 4, VIOLET),
               ("C2", n2, 62, 12, 7, 4, JAUNE), ("S2", n2, 78, 13, 4.2, 2.4, VIOLET)]
    for nom, numeros, x0, y0, l, h, couleur in couches:
        pile(ax, vues(nom, numeros), x0, y0, l, h, decalage, bord=couleur)
    lignes = dict(color="#999999", lw=0.5, zorder=1)
    for (_, _, xa, ya, la, ha, _), (_, _, xb, yb, lb, hb, _) in zip(couches, couches[1:]):
        ax.plot([xa + la, xb - fond_pile], [ya + ha, yb + fond_pile + hb], **lignes)   # haut
        ax.plot([xa + la, xb], [ya, yb], **lignes)                                     # bas
    ax.plot([16, 25 - fond_pile], [22, 10 + fond_pile + 8], **lignes)
    ax.plot([16, 25], [15, 10], **lignes)
    # Couche entièrement connectée (256 neurones, 9 dessinés) et sortie (2 classes).
    f1 = [(108, y) for y in np.linspace(4, 28, 9)]
    sorties = [(122, 20), (122, 12)]
    for a in f1:
        ax.plot([82.2, a[0]], [14.2, a[1]], color="#bbbbbb", lw=0.4, zorder=1)
        for s in sorties:
            ax.plot([a[0], s[0]], [a[1], s[1]], **lignes)
    for cx, cy in f1:
        ax.add_patch(Circle((cx, cy), 1.1, facecolor="#fbeeb0", edgecolor="#8a7a2a", linewidth=0.8, zorder=3))
    for k, (cx, cy) in enumerate(sorties):
        actif = (k == 0) == ferme
        ax.add_patch(Circle((cx, cy), 1.4, facecolor=JAUNE if actif else "white", edgecolor="#8a7a2a",
                            linewidth=1.0, zorder=3))
        ax.add_patch(FancyArrowPatch((cx + 1.6, cy), (cx + 5.5, cy), arrowstyle="-|>", mutation_scale=10,
                                     linewidth=1, color="black"))
        ax.text(cx + 6.3, cy, ["0 : fermé", "1 : ouvert"][k], ha="left", va="center", fontsize=11)
    # Textes du haut et du bas.
    hauts = [(11, "Entrée\n40x28"), (28.5, "C1 : cartes\n32 de 36x24"), (46.5, "S1 : cartes\n32 de 18x12"),
             (63, "C2 : cartes\n64 de 14x8"), (77.6, "S2 : cartes\n64 de 7x4"),
             (108, "F1 : entièrement\nconnectée, 256"), (127, "Sortie")]
    for x, texte in hauts:
        ax.text(x, 36, texte, ha="center", va="center", fontsize=11, linespacing=1.3)
    bas = [(31, "convolution\n5x5"), (49, "sous échantillonnage\n2x2"), (65.5, "convolution\n5x5"),
           (80.5, "sous échantillonnage\n2x2"), (127, "Dropout")]
    for x, texte in bas:
        ax.text(x, 5.5, texte, ha="center", va="center", fontsize=10.5, linespacing=1.2)
    figure.savefig(sortie, dpi=config["figures"]["dpi"], bbox_inches="tight", pad_inches=0.05)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", help="vidéo ou photo ; sans rien, la dernière vidéo en lumière normale")
    parser.add_argument("--modele", help="fichier .pt du modèle pour la figure du CNN")
    parser.add_argument("--image", type=int, help="numéro de l'image de la vidéo à utiliser")
    args = parser.parse_args()
    config = lire_config()
    source = Path(args.source) if args.source else video_par_defaut(config)
    detecteur = DetecteurYeux(config)
    choisies = choisir_images(source, config, detecteur, args.image)
    image, r = choisies[-1]
    modele, normalisation, seuil = charger_modele(choisir_fichier_modele(config, args.modele), config)
    dossier = chemin(config, "figures")
    figure_algorithme(choisies, config, dossier / "schema_algorithme.png")
    figure_zone_des_yeux(image, r, config, dossier / "zone_des_yeux.png")
    figure_cnn(r, modele, normalisation, seuil, config, dossier / "structure_cnn.png")
    print(f"Figures enregistrées dans {dossier}")


if __name__ == "__main__":
    main()
