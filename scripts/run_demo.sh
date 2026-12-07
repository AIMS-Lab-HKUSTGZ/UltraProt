#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEIGHTS_DIR="${1:-${REPO_ROOT}/weights}"
OUTPUT_DIR="${2:-${REPO_ROOT}/outputs/demo_run}"
PYTHON_BIN="${PYTHON_BIN:-python}"

echo "Running pi-UltraProt end-to-end demo..."
echo "  Repository : ${REPO_ROOT}"
echo "  Weights    : ${WEIGHTS_DIR}"
echo "  Output     : ${OUTPUT_DIR}"

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_demo.py" \
  --weights-dir "${WEIGHTS_DIR}" \
  --mgf "${REPO_ROOT}/examples/demo_igg1_trypsin.mgf" \
  --fasta "${REPO_ROOT}/examples/demo_database.fasta" \
  --model-config "${REPO_ROOT}/src/configs/model/model_default.yaml" \
  --output-dir "${OUTPUT_DIR}"
