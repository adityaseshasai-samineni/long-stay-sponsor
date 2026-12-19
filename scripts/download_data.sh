#!/usr/bin/env bash
# Downloads the two PetFinder.my starter datasets from Kaggle into data/raw/.
# Prerequisites (do these yourself on kaggle.com):
#   1. Join https://www.kaggle.com/competitions/petfinder-ai-fur-good
#   2. Accept the rules of both older competitions:
#        https://www.kaggle.com/competitions/petfinder-adoption-prediction/rules
#        https://www.kaggle.com/competitions/petfinder-pawpularity-score/rules
#   3. Log the CLI in once:  uv run kaggle auth login
#      (or put a token from kaggle.com/settings/api in ~/.kaggle/access_token)
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data/raw/adoption data/raw/pawpularity

uv run kaggle competitions download -c petfinder-adoption-prediction -p data/raw/adoption
uv run kaggle competitions download -c petfinder-pawpularity-score -p data/raw/pawpularity

for d in data/raw/adoption data/raw/pawpularity; do
  for z in "$d"/*.zip; do
    [ -e "$z" ] || continue
    unzip -q -o "$z" -d "$d" && rm "$z"
  done
done

echo "Done. Contents:"
ls data/raw/adoption data/raw/pawpularity
