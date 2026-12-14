"""Mesures de qualité du CNN. Convention : 0 = oeil fermé, 1 = oeil ouvert.

On regarde surtout les yeux fermés : rater un oeil fermé, c'est rater un endormissement.
"""

import numpy as np


def aire_roc(etiquettes, proba_ferme):
    """Aire sous la courbe ROC : chance qu'un oeil fermé ait une proba de fermeture plus haute qu'un oeil ouvert.

    1.0 = séparation parfaite, 0.5 = hasard. Calcul par les rangs (test de Mann Whitney).
    """
    ferme = etiquettes == 0
    n_f, n_o = ferme.sum(), (~ferme).sum()
    if n_f == 0 or n_o == 0:
        return float("nan")
    # Rang de chaque proba ; en cas d'égalité, on donne le rang moyen.
    valeurs, inverse, nombres = np.unique(proba_ferme, return_inverse=True, return_counts=True)
    rang_fin = np.cumsum(nombres)
    rang_moyen = rang_fin - (nombres - 1) / 2.0
    rangs = rang_moyen[inverse]
    return float((rangs[ferme].sum() - n_f * (n_f + 1) / 2.0) / (n_f * n_o))


def calculer(etiquettes, proba_ferme, seuil):
    """Toutes les mesures pour un seuil donné."""
    etiquettes = np.asarray(etiquettes)
    predit_ferme = np.asarray(proba_ferme) >= seuil
    ferme = etiquettes == 0
    rappel_ferme = predit_ferme[ferme].mean() if ferme.any() else float("nan")       # fermés bien trouvés
    rappel_ouvert = (~predit_ferme[~ferme]).mean() if (~ferme).any() else float("nan")  # ouverts bien trouvés
    return {
        "images": int(len(etiquettes)),
        "exactitude": float((predit_ferme == ferme).mean()),
        "precision_equilibree": float(np.nanmean([rappel_ferme, rappel_ouvert])),
        "rappel_ferme": float(rappel_ferme),
        "rappel_ouvert": float(rappel_ouvert),
        "aire_roc": aire_roc(etiquettes, proba_ferme),
        "seuil": float(seuil) if np.isscalar(seuil) else None,   # None : un seuil par pli
    }


def meilleur_seuil(etiquettes, proba_ferme):
    """Seuil qui donne la meilleure précision équilibrée. À choisir sur la validation, jamais sur le test."""
    seuils = np.linspace(0.02, 0.98, 49)
    scores = [calculer(etiquettes, proba_ferme, s)["precision_equilibree"] for s in seuils]
    return float(seuils[int(np.argmax(scores))])


def intervalle(etiquettes, proba_ferme, personnes, seuil, tirages, niveau, graine):
    """Intervalle de confiance de la précision équilibrée et du rappel des fermés.

    On tire les personnes au hasard (avec remise), pas les images : deux images d'une même
    personne se ressemblent trop pour compter comme deux essais indépendants.
    """
    rng = np.random.default_rng(graine)
    noms = np.unique(personnes)
    index = {nom: np.flatnonzero(personnes == nom) for nom in noms}
    resultats = {"precision_equilibree": [], "rappel_ferme": []}
    for _ in range(tirages):
        choix = np.concatenate([index[nom] for nom in rng.choice(noms, len(noms))])
        s = seuil if np.isscalar(seuil) else seuil[choix]
        m = calculer(etiquettes[choix], proba_ferme[choix], s)
        for cle in resultats:
            resultats[cle].append(m[cle])
    bas, haut = (1 - niveau) / 2 * 100, (1 + niveau) / 2 * 100
    return {cle: [float(np.nanpercentile(v, bas)), float(np.nanpercentile(v, haut))] for cle, v in resultats.items()}


def par_groupe(etiquettes, proba_ferme, groupes, seuil, noms=None):
    """Mesures séparées pour chaque groupe (par exemple avec et sans lunettes)."""
    sortie = {}
    for valeur in np.unique(groupes):
        garde = groupes == valeur
        nom = noms.get(int(valeur), str(valeur)) if noms else str(valeur)
        s = seuil if np.isscalar(seuil) else seuil[garde]
        sortie[nom] = calculer(etiquettes[garde], proba_ferme[garde], s)
    return sortie
