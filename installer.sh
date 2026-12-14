#!/bin/bash
# Installation sur le Mac : environnement Python, modèle des 68 points, tests, petit entraînement d'essai.
# Lancer depuis le Terminal :
#   `bash ~/Documents/"projet 2A- detection de la somnolence"/installer.sh`
# On peut le relancer sans risque.
set -e
cd "$(dirname "$0")"

# conda est fourni par Anaconda, déjà installé sur ce Mac.
CONDA=$(command -v conda || echo "$HOME/anaconda3/bin/conda")
if [ ! -x "$CONDA" ]; then
  echo "conda introuvable. Installer Anaconda ou Miniforge, puis relancer."
  exit 1
fi
if [ "$(uname -m)" != "arm64" ]; then
  echo "Ce Terminal tourne sous Rosetta. Ouvrir un Terminal normal (sans Rosetta) puis relancer."
  exit 1
fi

echo "1 sur 4 : création de l'environnement somnolence (le plus long)"
# Une ancienne version de l'environnement utilisait OpenBLAS : on la supprime pour repartir proprement.
if "$CONDA" list -n somnolence 2>/dev/null | grep -q libopenblas; then
  "$CONDA" remove -n somnolence --all --yes > /dev/null
fi
if "$CONDA" env list | awk '{print $1}' | grep -qx somnolence; then
  "$CONDA" env update -n somnolence -f environnement.yml --prune
else
  "$CONDA" env create -f environnement.yml
fi
"$CONDA" clean --tarballs --yes > /dev/null     # libère la place prise par les fichiers téléchargés

LANCER="$CONDA run -n somnolence --no-capture-output python"

echo "2 sur 4 : modèle des 68 points de Dlib (100 Mo, une seule fois)"
$LANCER -c "from outils import lire_config; from yeux import telecharger_modele_dlib; telecharger_modele_dlib(lire_config())"

echo "Vérification : les bibliothèques se chargent ensemble"
$LANCER -c "import numpy, torch, cv2, dlib; print('numpy', numpy.__version__, 'torch', torch.__version__, 'mps', torch.backends.mps.is_available())"

echo "3 sur 4 : tests automatiques"
$LANCER -m pytest -q tests.py

echo "4 sur 4 : petit entraînement d'essai sur la puce du Mac"
if ls donnees/mrl/s*.npz > /dev/null 2>&1; then
  $LANCER entrainer.py essai
else
  echo "Données du MRL pas encore préparées : essai sauté (voir le README, partie Données)."
fi

echo
echo "Installation terminée."
echo "Pour travailler : conda activate somnolence, puis par exemple : python temps_reel.py"
