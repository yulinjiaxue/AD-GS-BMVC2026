#!/usr/bin/env bash
# Download all pretrained checkpoints required by AD-GS.
#
# AD-GS only needs two files:
#   1. MedSAM2_latest.pt   (~149 MB) -- the zero-shot MedSAM2 backbone used for
#      semantic regularization (SSR).
#   2. sam2.1_hiera_tiny.pt (~39 MB) -- the matching SAM2.1 tiny backbone
#      shipped with MedSAM2 (transitively required at import time by the
#      sam2.*.yaml config referenced from get_feature.py).
#
# Both files are mirrored on the official Hugging Face repo:
#   https://huggingface.co/<YOUR_ORG>/AD-GS
# Override the source by exporting ADGS_CKPT_REPO before running this script.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SAM_DIR="${REPO_ROOT}/r2_gaussian/SAM/MedSAM2"
CKPT_DIR="${SAM_DIR}/checkpoints"
SAM2_CKPT_DIR="${SAM_DIR}/sam2/checkpoints"

ADGS_CKPT_REPO="${ADGS_CKPT_REPO:-<YOUR_HF_ORG>/AD-GS}"

mkdir -p "${CKPT_DIR}" "${SAM2_CKPT_DIR}"

if ! command -v huggingface-cli >/dev/null 2>&1; then
  echo "[download_ckpts] 'huggingface-cli' not found. Install it via:" >&2
  echo "    pip install -U \"huggingface_hub[cli]\"" >&2
  exit 1
fi

echo "[download_ckpts] Fetching checkpoints from ${ADGS_CKPT_REPO} ..."

# 1. MedSAM2 backbone (the only model actually used by the SSR module).
huggingface-cli download \
    "${ADGS_CKPT_REPO}" \
    "MedSAM2_latest.pt" \
    --local-dir "${CKPT_DIR}"

# 2. SAM 2.1 tiny backbone required by the MedSAM2 config.
huggingface-cli download \
    "${ADGS_CKPT_REPO}" \
    "sam2.1_hiera_tiny.pt" \
    --local-dir "${SAM2_CKPT_DIR}"

echo "[download_ckpts] Done. Checkpoints placed at:"
echo "  - ${CKPT_DIR}/MedSAM2_latest.pt"
echo "  - ${SAM2_CKPT_DIR}/sam2.1_hiera_tiny.pt"
