#!/usr/bin/env bash
set -euo pipefail

MIN_DELTA="${1:-0.425}"
MIN_FOLD="${2:-3.825}"   # передай вторым аргументом 4.0, если хочешь ровно как в тексте Methods
LOG_FILE="results/refit_fig2c_d${MIN_DELTA}_f${MIN_FOLD}.log"
CSV_FILE="results/refit_fig2c_d${MIN_DELTA}_f${MIN_FOLD}.csv"

GATES=(
  yes_3node
  not_4node
  or_4node
  nor_5node
  and_5node
  nand_6node
  imply_5node
  nimply_4node_sink
  nimply_6node
  xor_4node
  xor_7node
  xnor_5node
  xnor_7node
  or3_5node
)

: > "$LOG_FILE"
for g in "${GATES[@]}"; do
  jf="results/graph_designs/${g}/${g}_full.json"
  if [[ ! -f "$jf" ]]; then
    echo "SKIP (not found): $jf" | tee -a "$LOG_FILE"
    continue
  fi
  echo ">>> Running $g ..."
  python3 scripts/eval_refit_mc.py \
    --full-json "$jf" \
    --eqtk-polish \
    --min-delta "$MIN_DELTA" \
    --min-fold "$MIN_FOLD" | tee -a "$LOG_FILE"
done

python3 - "$LOG_FILE" "$CSV_FILE" << 'EOF'
import csv, re, sys
log_txt = open(sys.argv[1]).read()
blocks = re.split(r"=== Paired MC Survival:\s*", log_txt)[1:]
rows = []
for b in blocks:
    name = b.splitlines()[0].split("===")[0].strip()
    m_st_ex = re.search(r"Static-c0\s+\(exact\)\s*:\s*Pass=\s*([\d.]+)%", b)
    m_st_pp = re.search(r"Static-c0\s+\(\+pipetting\)\s*:\s*Pass=\s*([\d.]+)%", b)
    m_rf_ex = re.search(r"Refit-c0\s+\(exact\)\s*:\s*Pass=\s*([\d.]+)%", b)
    m_rf_pp = re.search(
        r"Refit-c0\s+\(\+pipetting\)\s*:\s*Pass=\s*([\d.]+)%\s*\|\s*med_Delta=\s*([-\d.]+)\s*\|\s*p10=\s*([-\d.]+)\s*\|\s*med_Fold=\s*([\d.]+)x",
        b,
    )
    if not m_rf_pp:
        continue
    rows.append({
        "Gate": name,
        "Static_exact_%": m_st_ex.group(1) if m_st_ex else "",
        "Static_pip_%": m_st_pp.group(1) if m_st_pp else "",
        "Refit_exact_%": m_rf_ex.group(1) if m_rf_ex else "",
        "Refit_pip_%": m_rf_pp.group(1),
        "Refit_med_Delta": m_rf_pp.group(2),
        "Refit_p10_Delta": m_rf_pp.group(3),
        "Refit_med_Fold": m_rf_pp.group(4),
    })

with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print(f"\nSaved summary -> {sys.argv[2]}")
for r in rows:
    print(f"{r['Gate']:24s} | Static={r['Static_pip_%']:>5s}% -> Refit={r['Refit_pip_%']:>5s}% | medD={r['Refit_med_Delta']} | medF={r['Refit_med_Fold']}x")
EOF
