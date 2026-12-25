#!/bin/sh
# Public training pictures (about 540 MB). Licences: see README.
cd "$(dirname "$0")/.." && mkdir -p data/raw/bare data/raw/assembly || exit 1
B=https://huggingface.co/datasets
for f in test-00000-of-00001-4dc44108f28f34ba validation-00000-of-00001-5b48ea7c0f6e9e06 train-00000-of-00002-665e251d9f74419d; do
  curl -fL --retry 5 -C - -o data/raw/bare/$f.parquet $B/itsyoboieltr/pcb/resolve/main/data/$f.parquet || exit 1
done
for f in train valid test; do
  curl -fL --retry 5 -o data/raw/assembly/$f.zip $B/keremberke/pcb-defect-segmentation/resolve/main/data/$f.zip || exit 1
done
