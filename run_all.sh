#!/usr/bin/env bash
# Full reproduction from the raw competition zips -> submission.csv
# Put both zips (competition + test set) into data/ first, or extract them anywhere under data/.
set -euo pipefail
cd "$(dirname "$0")"

pip install -r requirements.txt

# 1. unzip anything sitting in data/
for z in data/*.zip; do
  [ -e "$z" ] || continue
  d="data/$(basename "$z" .zip)"
  [ -d "$d" ] || unzip -q "$z" -d "$d"
done

# 2. pretrained CLIP weights (GitHub releases, SHA-256 verified)
python download_weights.py --out weights

# 3. features (GPU used automatically if available; ~30 min on a 2-core CPU, ~3 min on a T4)
python extract_clip.py --data data --model ViT-B-16 --weights weights/vit_b_16-laion400m_e32-55e67d44.pt --out feats/clip_b16.npz
python extract_clip.py --data data --model ViT-L-14 --weights weights/vit_l_14-laion400m_e32-3d133497.pt --out feats/clip_l14.npz

# 4. cross-validation report + final submission
python model.py --data data --feats feats --cv --out .
