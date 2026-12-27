#!/bin/sh
# Public training pictures (about 1 GB). Licences: see README.
cd "$(dirname "$0")/.." && mkdir -p data/raw/bare data/raw/assembly || exit 1
B=https://huggingface.co/datasets
for f in test-00000-of-00001-4dc44108f28f34ba validation-00000-of-00001-5b48ea7c0f6e9e06 train-00000-of-00002-665e251d9f74419d; do
  curl -fL --retry 5 -C - -o data/raw/bare/$f.parquet $B/itsyoboieltr/pcb/resolve/main/data/$f.parquet || exit 1
done
for f in data.yaml LICENSE.md images_and_labels.zip; do
  curl -fL --retry 5 -C - -o data/raw/assembly/$f $B/ParsaVictor/pcb-solder-defect-detection/resolve/main/$f || exit 1
done
# Three free photographs of corroded boards from Wikimedia Commons (credits in README.md)
mkdir -p data/raw/assembly/oxidation
W=https://upload.wikimedia.org/wikipedia/commons
for f in 2/2c/PCB_corrosion.jpg=commons_pcb_corrosion d/d2/Polysix_Battery_corroded_KLM367A_board_n.jpg=commons_polysix a/a1/NiCd_VARTA_battery_leakage_on_circuit_board_%28IMG_3313%29.jpg=commons_varta; do
  curl -fL -A "INSPECTRA training download" --retry 5 -o "data/raw/assembly/oxidation/${f#*=}.jpg" "$W/${f%%=*}" || exit 1
  sleep 2
done
