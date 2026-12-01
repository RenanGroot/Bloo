#!/usr/bin/env bash
# Baixa o White Blood Cells Dataset do Kaggle para data/wbc.
# Requer a CLI do Kaggle (pip install kaggle) e o token em ~/.kaggle/kaggle.json
# (Kaggle → Settings → API → Create New Token).
set -euo pipefail

DEST="${1:-data/wbc}"
DATASET="masoudnickparvar/white-blood-cells-dataset"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "CLI do Kaggle não encontrada. Instale com: pip install kaggle" >&2
  exit 1
fi

mkdir -p "$DEST"
kaggle datasets download -d "$DATASET" -p "$DEST" --unzip
echo "Dataset em $DEST"
bloo dataset-info --data "$DEST" 2>/dev/null || python -m bloo dataset-info --data "$DEST"
