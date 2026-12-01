#!/usr/bin/env bash
set -euo pipefail

BIGDATA_ROOT="${BIGDATA_ROOT:-/mnt/bigdata/cc3d}"
export BOLTZ_CACHE="${BIGDATA_ROOT}/boltz_cache"
export HF_HOME="${BIGDATA_ROOT}/hf_cache"
export TORCH_HOME="${BIGDATA_ROOT}/torch_cache"
export TRITON_CACHE_DIR="${BIGDATA_ROOT}/triton_cache"
export TMPDIR="${BIGDATA_ROOT}/tmp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT_ROOT="${BIGDATA_ROOT}/preprint"
IN_DIR="${OUT_ROOT}/inputs"
BOLTZ_DIR="${OUT_ROOT}/boltz_out"
ROS_DIR="${OUT_ROOT}/rosetta"
CARD_DIR="${OUT_ROOT}/scorecards"

mkdir -p \
  "${BOLTZ_CACHE}" "${HF_HOME}" "${TORCH_HOME}" "${TRITON_CACHE_DIR}" "${TMPDIR}" \
  "${OUT_ROOT}" "${IN_DIR}" "${BOLTZ_DIR}" "${ROS_DIR}" "${CARD_DIR}"

_find_env_python() {
  local env_name="$1"
  if [[ -n "${CONDA_PREFIX:-}" ]]; then
    local sibling
    sibling="$(dirname "${CONDA_PREFIX}")/${env_name}/bin/python"
    if [[ -x "${sibling}" ]]; then
      echo "${sibling}"
      return 0
    fi
  fi
  local cbin="${CONDA_EXE:-conda}"
  "${cbin}" run -n "${env_name}" which python 2>/dev/null | tail -n 1 | tr -d '\r' || true
}

if [[ -z "${ROSETTA_PY:-}" ]]; then
  if python -c "import pyrosetta, gemmi, scipy, pandas" >/dev/null 2>&1; then
    ROSETTA_PY="python"
  else
    ROSETTA_PY="$(_find_env_python rosetta_env)"
  fi
fi

if [[ -z "${ROSETTA_PY}" ]]; then
  echo "ERROR: Could not locate python for rosetta_env." >&2
  echo "Pass explicitly: ROSETTA_PY=/path/to/rosetta_env/bin/python ./run_3d_preprint.sh" >&2
  exit 1
fi

HAS_GRAPH_PY=0
if [[ -z "${GRAPH_PY:-}" ]]; then
  if python -c "import pyccscore, eqtk, pandas, matplotlib" >/dev/null 2>&1; then
    GRAPH_PY="python"
    HAS_GRAPH_PY=1
  fi
else
  HAS_GRAPH_PY=1
fi

echo "=== Pre-flight env check ==="
echo "  boltz     : $(which boltz)"
echo "  ROSETTA_PY: ${ROSETTA_PY}"
echo "  GRAPH_PY  : ${GRAPH_PY:-none (using pre-exported inputs)}"
python -c "import numpy, pandas; print('  [OK] boltz_env (numpy, pandas)')"
"${ROSETTA_PY}" -c "import pyrosetta, gemmi, scipy, pandas, numpy; print('  [OK] rosetta_env deps')"

FULL_JSONS=()
for name in \
  yes_3node not_4node or_4node nor_5node and_5node nand_6node \
  nimply_4node_sink imply_5node xor_4node xnor_5node or3_5node
do
  p="results/graph_designs/${name}/${name}_full.json"
  [[ -f "${p}" ]] && FULL_JSONS+=("${p}") || echo "[WARN] Missing ${p}"
done

REPORT_JSONS=()
for p in \
  results/des_bounds_designs/line_s1/line_report.json \
  results/des_bounds_designs/circle_cfit_s5_kmin2/circle_report.json \
  results/des_bounds_designs/quadratic_cfit_s10_seed/quadratic_report.json \
  results/des_bounds_designs/cubic_yd_4mer_cfit_s15_kmin0.5/cubic_report.json \
  results/des_bounds_designs/angle_cfit_s15_seed/angle_report.json \
  results/des_bounds_designs/bandpass_2_cfit_s15_seed/bandpass_2_report.json \
  results/des_bounds_designs/full_circle_cfit_s15_seed/full_circle_report.json \
  results/banana_designs/monomer_3_4mer_s12/monomer_3_report.json
do
  [[ -f "${p}" ]] && REPORT_JSONS+=("${p}") || echo "[WARN] Missing ${p}"
done

if [[ -f "${IN_DIR}/manifest.csv" ]] && compgen -G "${IN_DIR}/boltz_yaml/*.yaml" >/dev/null; then
  N_YAML=$(ls -1 "${IN_DIR}/boltz_yaml"/*.yaml | wc -l)
  echo "=== [1/5] Using pre-exported inputs in ${IN_DIR} (${N_YAML} YAML jobs) ==="
elif [[ "${HAS_GRAPH_PY}" -eq 1 ]]; then
  echo "=== [1/5] Exporting 3D YAML jobs to ${IN_DIR} ==="
  "${GRAPH_PY}" scripts/export_3d_jobs_graph.py \
    --full-json "${FULL_JSONS[@]}" \
    --report-json "${REPORT_JSONS[@]}" \
    --top-n 1 \
    --top-n-map and_5node:2 nand_6node:2 xor_4node:2 xnor_5node:2 \
    --max-offtargets -1 \
    --trimer-mode hubs \
    --report-trimer-mode hubs_only \
    --max-trimers -1 \
    --out-dir "${IN_DIR}"
  N_YAML=$(ls -1 "${IN_DIR}/boltz_yaml"/*.yaml | wc -l)
  echo "Total unique Boltz-2 YAML jobs: ${N_YAML}"
else
  echo "ERROR: ${IN_DIR}/boltz_yaml is empty and pyccscore/eqtk are not installed here." >&2
  exit 1
fi

echo "=== [2/5] Running Boltz-2 on GPU ==="
boltz predict "${IN_DIR}/boltz_yaml" \
  --out_dir "${BOLTZ_DIR}" \
  --cache "${BOLTZ_CACHE}" \
  --model boltz2 \
  --accelerator gpu \
  --devices 1 \
  --recycling_steps 3 \
  --sampling_steps 200 \
  --diffusion_samples 2 \
  --max_parallel_samples 1 \
  --preprocessing-threads 4 \
  --num_workers 2 \
  --use_potentials \
  --write_full_pae

echo "=== [3/5] Analyzing Boltz-2 CIFs + PAE ==="
python scripts/analyze_boltz.py \
  --boltz-dir "${BOLTZ_DIR}" \
  --manifest "${IN_DIR}/manifest.csv" \
  --out "${OUT_ROOT}/boltz_3d_summary.csv"

echo "=== [4/5] Running PyRosetta FastRelax + InterfaceAnalyzer (12 workers) ==="
"${ROSETTA_PY}" scripts/score_rosetta.py \
  --boltz-summary "${OUT_ROOT}/boltz_3d_summary.csv" \
  --manifest "${IN_DIR}/manifest.csv" \
  --out-dir "${ROS_DIR}" \
  --out "${OUT_ROOT}/rosetta_3d_summary.csv" \
  --workers 12 \
  --skip-existing

if [[ "${HAS_GRAPH_PY}" -eq 1 ]]; then
  echo "=== [5/5] Building per-circuit & MASTER scorecards ==="
  "${GRAPH_PY}" scripts/scorecard_3d_graph.py \
    --full-json "${FULL_JSONS[@]}" \
    --report-json "${REPORT_JSONS[@]}" \
    --manifest "${IN_DIR}/manifest.csv" \
    --boltz-summary "${OUT_ROOT}/boltz_3d_summary.csv" \
    --rosetta-summary "${OUT_ROOT}/rosetta_3d_summary.csv" \
    --out-dir "${CARD_DIR}" \
    --master-out "${CARD_DIR}/MASTER_3d_scorecard.csv"
  echo "DONE! Master scorecard: ${CARD_DIR}/MASTER_3d_scorecard.csv"
else
  echo "=== [5/5] Skipped on GPU box (no pyccscore/eqtk) ==="
  echo "DONE! Copy these back to Mac to build MASTER_3d_scorecard.csv:"
  echo "  ${OUT_ROOT}/boltz_3d_summary.csv"
  echo "  ${OUT_ROOT}/rosetta_3d_summary.csv"
fi
