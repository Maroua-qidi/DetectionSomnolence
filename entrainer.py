"""Entraînement et évaluation du CNN.

Lancer :
  python entrainer.py essai        petit test de 2 minutes pour vérifier que tout marche
  python entrainer.py article      CNN de référence (validation croisée sur le MRL, puis modèle final)
  python entrainer.py ameliore     notre CNN, mêmes mesures
  python entrainer.py reglage_fin  on adapte le CNN amélioré à nos propres images
  python entrainer.py evaluer      on mesure les CNN déjà entraînés sur nos images (après une séance photo)

Les résultats vont dans resultats/<nom>.json et les modèles dans modeles/<nom>.pt.
"""

import copy
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import mesures
from donnees import charger_mes_yeux, charger_mrl, repartir_personnes
from modele import appliquer_normalisation, creer_modele, proba_ferme, sauver_modele, charger_modele
from outils import chemin, choisir_appareil, conditions_de_mesure, fixer_hasard, lire_config, sauver_json


def augmenter(x, reglages):
    """Petites modifications aléatoires d'un lot d'imagettes (valeurs entre 0 et 1).

    Le CNN voit ainsi des yeux un peu tournés, décalés, plus clairs ou plus sombres,
    comme dans une vraie vidéo. Il apprend mieux à généraliser.
    """
    n = x.shape[0]
    appareil = x.device
    # Miroir gauche droite.
    miroir = torch.rand(n, device=appareil) < reglages["miroir"]
    x = torch.where(miroir[:, None, None, None], x.flip(3), x)
    # Petite rotation et petit décalage, faits en une seule transformation.
    angle = (torch.rand(n, device=appareil) * 2 - 1) * math.radians(reglages["rotation_degres"])
    decalage = (torch.rand(n, 2, device=appareil) * 2 - 1) * reglages["decalage_pixels"]
    hauteur, largeur = x.shape[2], x.shape[3]
    matrice = torch.zeros(n, 2, 3, device=appareil)
    matrice[:, 0, 0] = torch.cos(angle)
    matrice[:, 0, 1] = -torch.sin(angle)
    matrice[:, 1, 0] = torch.sin(angle)
    matrice[:, 1, 1] = torch.cos(angle)
    matrice[:, 0, 2] = decalage[:, 0] * 2 / largeur      # décalage dans des coordonnées qui vont de moins 1 à 1
    matrice[:, 1, 2] = decalage[:, 1] * 2 / hauteur
    grille = F.affine_grid(matrice, x.shape, align_corners=False)
    x = F.grid_sample(x, grille, padding_mode="border", align_corners=False)
    # Luminosité, contraste et bruit.
    lum = 1 + (torch.rand(n, 1, 1, 1, device=appareil) * 2 - 1) * reglages["luminosite"]
    con = 1 + (torch.rand(n, 1, 1, 1, device=appareil) * 2 - 1) * reglages["contraste"]
    moyenne = x.mean(dim=(2, 3), keepdim=True)
    x = (x - moyenne) * con + moyenne * lum
    x = x + torch.randn_like(x) * reglages["bruit"]
    return x.clamp(0, 1)


def predire(modele, images, normalisation, appareil):
    return proba_ferme(modele, images, normalisation, appareil)


def entrainer_cnn(experience, images_ent, etiq_ent, images_val, etiq_val, config, appareil,
                  modele=None, epoques=None, taux=None, patience=None):
    """Entraîne un CNN et garde la version qui a la plus petite erreur sur la validation."""
    reglages = config["entrainement"]
    if modele is None:
        modele = creer_modele(experience["modele"], config)
    modele.to(appareil)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=taux or reglages["taux_apprentissage"])
    epoques = epoques or reglages["max_epoques"]
    patience = patience or reglages["patience"]

    # On met toutes les images sur l'appareil une seule fois (rapide).
    x_ent = torch.as_tensor(images_ent).to(appareil)
    y_ent = torch.as_tensor(etiq_ent, dtype=torch.long).to(appareil)
    x_val = torch.as_tensor(images_val).to(appareil)
    y_val = torch.as_tensor(etiq_val, dtype=torch.long).to(appareil)
    taille = reglages["taille_lot"]

    meilleure_perte, meilleurs_poids, sans_progres, historique = float("inf"), None, 0, []
    for epoque in range(1, epoques + 1):
        debut = time.time()
        modele.train()
        ordre = torch.randperm(len(x_ent), device=appareil)
        for i in range(0, len(ordre), taille):
            lot = ordre[i:i + taille]
            x = x_ent[lot, None].float() / 255.0
            if experience.get("augmentation"):
                x = augmenter(x, config["augmentation"])
            x = appliquer_normalisation(x, experience["normalisation"])
            perte = F.cross_entropy(modele(x), y_ent[lot])
            optimiseur.zero_grad()
            perte.backward()
            optimiseur.step()

        # Erreur sur la validation, sans modifier le modèle.
        modele.eval()
        with torch.no_grad():
            pertes = []
            for i in range(0, len(x_val), 1024):
                x = appliquer_normalisation(x_val[i:i + 1024, None].float() / 255.0, experience["normalisation"])
                pertes.append(F.cross_entropy(modele(x), y_val[i:i + 1024], reduction="sum").item())
            perte_val = sum(pertes) / len(x_val)
        historique.append({"epoque": epoque, "perte_validation": perte_val, "secondes": time.time() - debut})
        print(f"  époque {epoque:2d} : perte validation {perte_val:.4f} ({time.time() - debut:.0f} s)", flush=True)

        if perte_val < meilleure_perte - 1e-4:
            meilleure_perte, meilleurs_poids, sans_progres = perte_val, copy.deepcopy(modele.state_dict()), 0
        else:
            sans_progres += 1
            if sans_progres >= patience:
                print("  arrêt : plus de progrès sur la validation")
                break
    modele.load_state_dict(meilleurs_poids)
    return modele, historique


def choisir_seuil(experience, modele, images_val, etiq_val, config, appareil):
    """0.5 pour le CNN de référence, ou le meilleur seuil sur la validation pour notre CNN."""
    if not experience.get("seuil_regle"):
        return config["entrainement"]["seuil_ferme"]
    return mesures.meilleur_seuil(etiq_val, predire(modele, images_val, experience["normalisation"], appareil))


def validation_croisee(nom, config, appareil, essai=False):
    """5 tours : à chaque tour un pli sert de test, le suivant de validation, les 3 autres d'entraînement."""
    experience = config["experiences"][nom]
    mrl = charger_mrl(config)
    plis = repartir_personnes(config)["plis"]
    proba = np.full(len(mrl["etiquette"]), np.nan)
    seuil = np.full(len(mrl["etiquette"]), np.nan)
    tours = []
    for k in range(len(plis)):
        test = np.isin(mrl["personne"], plis[k])
        val = np.isin(mrl["personne"], plis[(k + 1) % len(plis)])
        ent = ~(test | val)
        if essai:                                    # quelques images tirées au hasard suffisent
            tirage = np.random.default_rng(config["graine"]).choice(
                np.flatnonzero(ent), config["entrainement"]["essai_images"], replace=False)
            ent = np.zeros_like(ent)
            ent[tirage] = True
        print(f"Tour {k + 1}/{len(plis)} : {ent.sum()} images d'entraînement, {test.sum()} de test", flush=True)
        modele, historique = entrainer_cnn(experience, mrl["images"][ent], mrl["etiquette"][ent],
                                           mrl["images"][val], mrl["etiquette"][val], config, appareil,
                                           epoques=1 if essai else None)
        s = choisir_seuil(experience, modele, mrl["images"][val], mrl["etiquette"][val], config, appareil)
        proba[test] = predire(modele, mrl["images"][test], experience["normalisation"], appareil)
        seuil[test] = s
        tours.append({"pli_test": k, "seuil": s, "epoques": len(historique),
                      "mesures": mesures.calculer(mrl["etiquette"][test], proba[test], s)})
        if essai:
            break

    garde = ~np.isnan(proba)                         # en mode essai, seul le premier tour est fait
    e, p, s, pers = mrl["etiquette"][garde], proba[garde], seuil[garde], mrl["personne"][garde]
    m = config["mesures"]
    resultat = {
        "global": mesures.calculer(e, p, s),
        "intervalle_95": mesures.intervalle(e, p, pers, s, m["tirages_bootstrap"], m["niveau_confiance"], config["graine"]),
        "par_tour": tours,
    }
    for cle in ("lunettes", "reflets", "eclairage"):
        resultat["par_" + cle] = mesures.par_groupe(e, p, mrl[cle][garde], s, config["donnees"][cle])
    return resultat


def modele_final(nom, config, appareil):
    """Modèle final : entraîné sur tous les plis sauf le premier, qui sert de validation."""
    experience = config["experiences"][nom]
    mrl = charger_mrl(config)
    val = np.isin(mrl["personne"], repartir_personnes(config)["plis"][0])
    print("Modèle final", flush=True)
    modele, historique = entrainer_cnn(experience, mrl["images"][~val], mrl["etiquette"][~val],
                                       mrl["images"][val], mrl["etiquette"][val], config, appareil)
    s = choisir_seuil(experience, modele, mrl["images"][val], mrl["etiquette"][val], config, appareil)
    sauver_modele(modele, chemin(config, "modeles") / f"{nom}.pt", experience["modele"], experience["normalisation"], s)
    return modele, s, len(historique)


def tester_sur_mes_yeux(modele, normalisation, seuil, config, appareil):
    """Nos images : des personnes et une caméra que le CNN n'a jamais vues."""
    yeux = charger_mes_yeux(config)
    p = predire(modele, yeux["images"], normalisation, appareil)
    resultat = {"global": mesures.calculer(yeux["etiquette"], p, seuil),
                "par_personne": mesures.par_groupe(yeux["etiquette"], p, yeux["personne"], seuil)}
    if "condition" in yeux:
        resultat["par_condition"] = mesures.par_groupe(yeux["etiquette"], p, yeux["condition"], seuil)
    return resultat


def reglage_fin(config, appareil):
    """On part du CNN amélioré et on continue l'entraînement avec nos images.

    Test honnête : on garde un groupe d'images de côté, on entraîne sur les autres, puis on change de groupe.
    Avec plusieurs personnes, un groupe = une personne (on teste sur quelqu'un de jamais vu).
    Avec une seule personne, un groupe = une condition (normale, faible...) ou à défaut une séance :
    on mesure alors si le CNN s'adapte à une lumière qu'il n'a pas vue, pas s'il marche sur d'autres personnes.
    On ajoute autant d'images du MRL pour que le CNN n'oublie pas l'infrarouge.
    """
    fichier = chemin(config, "modeles") / "ameliore.pt"
    if not fichier.exists():
        sys.exit("Lancez d'abord : python entrainer.py ameliore")
    experience = dict(config["experiences"]["ameliore"])
    reglages = config["reglage_fin"]
    yeux = charger_mes_yeux(config)
    mrl = charger_mrl(config)
    # Pli 0 : jamais appris par le modèle final, mais il a servi à choisir son arrêt et son seuil.
    pli0 = np.isin(mrl["personne"], repartir_personnes(config)["plis"][0])
    rng = np.random.default_rng(config["graine"])

    def adapter(garde):
        """Réglage fin sur nos images choisies (garde) plus le même nombre d'images du MRL.

        On met 20 % de nos images de côté : elles servent à choisir le seuil.
        Choisir le seuil sur les images apprises donnerait un seuil trop optimiste.
        """
        modele, normalisation, _ = charger_modele(fichier, config, appareil)
        index = rng.permutation(np.flatnonzero(garde))
        coupe = int(len(index) * (1 - reglages["part_pour_seuil"]))
        appris, pour_seuil = index[:coupe], index[coupe:]
        tirage = rng.choice(np.flatnonzero(~pli0), len(appris), replace=False)
        images = np.concatenate([yeux["images"][appris], mrl["images"][tirage]])
        etiquettes = np.concatenate([yeux["etiquette"][appris], mrl["etiquette"][tirage]])
        modele, _ = entrainer_cnn(experience, images, etiquettes, yeux["images"][pour_seuil], yeux["etiquette"][pour_seuil],
                                  config, appareil, modele=modele, epoques=reglages["epoques"],
                                  taux=reglages["taux_apprentissage"], patience=reglages["epoques"])
        seuil = mesures.meilleur_seuil(yeux["etiquette"][pour_seuil],
                                       predire(modele, yeux["images"][pour_seuil], normalisation, appareil))
        return modele, normalisation, seuil

    avant, norm_avant, seuil_avant = charger_modele(fichier, config, appareil)
    # On choisit les groupes : personnes, sinon conditions, sinon séances.
    groupes, nom_groupe = yeux["personne"], "personne"
    if len(np.unique(groupes)) < 2 and "condition" in yeux and len(np.unique(yeux["condition"])) >= 2:
        groupes, nom_groupe = yeux["condition"], "condition"
    elif len(np.unique(groupes)) < 2:
        groupes, nom_groupe = yeux["seance"], "seance"
    if len(np.unique(groupes)) < 2:
        sys.exit("Il faut au moins deux séances photo pour un test honnête du réglage fin.")
    resultat = {"groupe_teste": nom_groupe, "par_groupe_teste": {}}
    for valeur in np.unique(groupes):
        test = groupes == valeur
        print(f"Réglage fin sans le groupe {valeur}, test sur {valeur}", flush=True)
        modele, normalisation, seuil = adapter(~test)
        resultat["par_groupe_teste"][str(valeur)] = {
            "avant": mesures.calculer(yeux["etiquette"][test], predire(avant, yeux["images"][test], norm_avant, appareil), seuil_avant),
            "apres": mesures.calculer(yeux["etiquette"][test], predire(modele, yeux["images"][test], normalisation, appareil), seuil),
        }
    # Modèle pour le temps réel : réglé avec toutes nos images.
    print("Réglage fin avec toutes nos images", flush=True)
    modele, normalisation, seuil = adapter(np.ones(len(yeux["etiquette"]), dtype=bool))
    sauver_modele(modele, chemin(config, "modeles") / "reglage_fin.pt", "ameliore", normalisation, seuil)
    # Le CNN sait il encore lire l'infrarouge ? On vérifie sur le pli 0 du MRL.
    resultat["mrl_pli0_avant"] = mesures.calculer(mrl["etiquette"][pli0], predire(avant, mrl["images"][pli0], norm_avant, appareil), seuil_avant)
    resultat["mrl_pli0_apres"] = mesures.calculer(mrl["etiquette"][pli0], predire(modele, mrl["images"][pli0], normalisation, appareil), seuil)
    return resultat


if __name__ == "__main__":
    nom = sys.argv[1] if len(sys.argv) > 1 else "essai"
    config = lire_config()
    fixer_hasard(config["graine"])
    torch.set_num_threads(os.cpu_count() or 1)
    appareil = choisir_appareil(config["entrainement"]["appareil"])
    print(f"Appareil : {appareil}")
    debut = time.time()

    if nom == "essai":
        resultat = validation_croisee("article", config, appareil, essai=True)
        print("Essai réussi. Précision équilibrée sur un pli :", round(resultat["global"]["precision_equilibree"], 3))
        sys.exit()
    if nom == "reglage_fin":
        resultat = reglage_fin(config, appareil)
    elif nom == "evaluer":
        # Le modèle réglé avec toutes nos images n'est pas mesuré ici : il les a déjà vues.
        resultat = {}
        for modele_nom in ("article", "ameliore"):
            fichier = chemin(config, "modeles") / f"{modele_nom}.pt"
            if fichier.exists():
                modele, normalisation, seuil = charger_modele(fichier, config, appareil)
                resultat[modele_nom] = tester_sur_mes_yeux(modele, normalisation, seuil, config, appareil)
    elif nom in config["experiences"]:
        resultat = {"validation_croisee": validation_croisee(nom, config, appareil)}
        modele, seuil, epoques = modele_final(nom, config, appareil)
        resultat["modele_final"] = {"seuil": seuil, "epoques": epoques}
        resultat["mes_yeux"] = tester_sur_mes_yeux(modele, config["experiences"][nom]["normalisation"], seuil, config, appareil)
    else:
        sys.exit(f"Nom inconnu : {nom}")

    resultat["conditions"] = conditions_de_mesure(appareil)
    resultat["conditions"]["duree_minutes"] = round((time.time() - debut) / 60, 1)
    sauver_json(resultat, chemin(config, "resultats") / f"{nom}.json")
    print(f"Fini en {resultat['conditions']['duree_minutes']} min. Résultats : resultats/{nom}.json")
