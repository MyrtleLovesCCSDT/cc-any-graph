#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="results/3d_preprint"
IN_DIR="${OUT_ROOT}/inputs"
BOLTZ_DIR="${OUT_ROOT}/boltz_out"
ROS_DIR="${OUT_ROOT}/rosetta"
CARD_DIR="${OUT_ROOT}/scorecards"
mkdir -p "${OUT_ROOT}" "${IN_DIR}" "${BOLTZ_DIR}" "${ROS_DIR}" "${CARD_DIR}"

FULL_JSONS=()
for name in \
  yes_3node not_4node or_4node nor_5node and_5node nand_6node \
  nimply_4node_sink imply_5node xor_4node xnor_5node or3_5node
do
  p="results/graph_designs/${name}/${name}_full.json"
  if [[ -f "${p}" ]]; then
    FULL_JSONS+=("${p}")
  else
    echo "[WARN] Missing ${p}"
  fi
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
  if [[ -f "${p}" ]]; then
    REPORT_JSONS+=("${p}")
  else
    echo "[WARN] Missing ${p}"
  fi
done

echo "=== [1/5] Exporting 3D YAML jobs ==="
python3 scripts/export_3d_jobs_graph.py \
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

echo "=== [2/5] Running Boltz-2 on GPU (RTX 4060 Ti 8GB safe settings) ==="
boltz predict "${IN_DIR}/boltz_yaml" \
  --out_dir "${BOLTZ_DIR}" \
  --accelerator gpu \
  --devices 1 \
  --recycling_steps 3 \
  --sampling_steps 200 \
  --diffusion_samples 3 \
  --max_parallel_samples 1 \
  --use_potentials \
  --write_full_pae

echo "=== [3/5] Analyzing Boltz-2 CIFs + PAE ==="
python3 scripts/analyze_boltz.py \
  --boltz-dir "${BOLTZ_DIR}" \
  --manifest "${IN_DIR}/manifest.csv" \
  --out "${OUT_ROOT}/boltz_3d_summary.csv"

echo "=== [4/5] Running PyRosetta FastRelax + InterfaceAnalyzer (12 workers) ==="
python3 scripts/score_rosetta.py \
  --boltz-summary "${OUT_ROOT}/boltz_3d_summary.csv" \
  --manifest "${IN_DIR}/manifest.csv" \
  --out-dir "${ROS_DIR}" \
  --out "${OUT_ROOT}/rosetta_3d_summary.csv" \
  --workers 12 \
  --skip-existing

echo "=== [5/5] Building per-circuit & MASTER scorecards ==="
python3 scripts/scorecard_3d_graph.py \
  --full-json "${FULL_JSONS[@]}" \
  --report-json "${REPORT_JSONS[@]}" \
  --manifest "${IN_DIR}/manifest.csv" \
  --boltz-summary "${OUT_ROOT}/boltz_3d_summary.csv" \
  --rosetta-summary "${OUT_ROOT}/rosetta_3d_summary.csv" \
  --out-dir "${CARD_DIR}" \
  --master-out "${CARD_DIR}/MASTER_3d_scorecard.csv"

echo "DONE! Check ${CARD_DIR}/MASTER_3d_scorecard.csv"
