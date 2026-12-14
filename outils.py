"""Petites fonctions utilisées partout : lire les réglages, fixer le hasard, choisir le processeur, sauver."""

import json
import platform
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

DOSSIER_PROJET = Path(__file__).resolve().parent


def lire_config():
    """Lit config.yaml et renvoie un dictionnaire."""
    with open(DOSSIER_PROJET / "config.yaml", encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def relatif(fichier):
    """Chemin d'un fichier à partir du dossier du projet (sans le chemin complet de l'ordinateur)."""
    fichier = Path(fichier).resolve()
    try:
        return str(fichier.relative_to(DOSSIER_PROJET))
    except ValueError:
        return fichier.name


def chemin(config, nom):
    """Chemin complet d'un dossier de la config, créé s'il n'existe pas encore."""
    dossier = (DOSSIER_PROJET / config["chemins"][nom]).resolve()
    if nom != "mrl":
        dossier.mkdir(parents=True, exist_ok=True)
    return dossier


def fixer_hasard(graine):
    """Même graine partout : on obtient les mêmes résultats à chaque lancement."""
    random.seed(graine)
    np.random.seed(graine)
    try:
        import torch          # pas besoin de torch pour préparer les données
        torch.manual_seed(graine)
    except ImportError:
        pass


def choisir_appareil(choix="auto"):
    """mps (puce Apple), cuda (carte Nvidia) ou cpu."""
    import torch
    if choix != "auto":
        return torch.device(choix)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def conditions_de_mesure(appareil=None):
    """Où et comment une mesure a été faite : on l'écrit à côté de chaque résultat."""
    import torch
    infos = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "machine": platform.platform(),
        "processeur": platform.processor() or platform.machine(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    if appareil is not None:
        infos["appareil"] = str(appareil)
    return infos


def sauver_json(donnees, fichier):
    """Écrit un dictionnaire dans un fichier json lisible."""
    fichier = Path(fichier)
    fichier.parent.mkdir(parents=True, exist_ok=True)
    with open(fichier, "w", encoding="utf-8") as sortie:
        json.dump(donnees, sortie, indent=2, ensure_ascii=False)


def lire_json(fichier):
    with open(fichier, encoding="utf-8") as entree:
        return json.load(entree)


def creer_bip(config, nom):
    """Fabrique un son (une note pure) et le sauve en fichier wav. Renvoie son chemin."""
    import wave

    reglage = config["son"][nom]
    taux = config["son"]["frequence_echantillon"]
    t = np.arange(int(taux * reglage["duree"])) / taux
    onde = np.sin(2 * np.pi * reglage["frequence"] * t)
    # Début et fin en douceur (10 ms) pour éviter un clic.
    rampe = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.01)
    echantillons = (onde * rampe * config["son"]["volume"] * 32767).astype(np.int16)
    fichier = chemin(config, "resultats") / "sons" / f"{nom}.wav"
    fichier.parent.mkdir(exist_ok=True)
    with wave.open(str(fichier), "wb") as sortie:
        sortie.setnchannels(1)
        sortie.setsampwidth(2)
        sortie.setframerate(taux)
        sortie.writeframes(echantillons.tobytes())
    return fichier


def jouer_son(fichier):
    """Joue un fichier wav sans bloquer le programme (afplay sur Mac, aplay sur Linux)."""
    commande = ["afplay"] if platform.system() == "Darwin" else ["aplay", "-q"]
    try:
        subprocess.Popen(commande + [str(fichier)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        print("\a", end="", flush=True)   # pas de lecteur de son : bip du terminal
