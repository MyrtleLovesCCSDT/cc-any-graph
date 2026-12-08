#!/usr/bin/env python3
"""Evaluate the committed Banana design on the original 4,900-sample test partition.

Evaluation only: this does NOT re-run the design search, so the committed design in
results/banana_designs/<folder>/ is left untouched.

Usage:
    python3 scripts/eval_banana_test.py \
        results/banana_designs/monomer_3_5mer_s8 \
        /path/to/korenkov-es/banana/data/banana.mat
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from design_banana import (  # noqa: E402
    FIXED_TOPOLOGIES,
    eval_banana_sample,
    load_banana_mat,
    make_uniform_samples,
)


def kd_matrix(nodes, pair_to_kd_nM):
    n = len(nodes)
    mat = np.full((n, n), 1e9, dtype=float)
    for pair, value in pair_to_kd_nM.items():
        i, j = nodes.index(pair[0]), nodes.index(pair[1])
        mat[i, j] = mat[j, i] = float(value)
    return mat


def main():
    design_dir = Path(sys.argv[1])
    topo = design_dir.name.split("_5mer")[0].split("_4mer")[0]
    report = json.loads((design_dir / f"{topo}_report.json").read_text())
    kd_file = json.loads((design_dir / f"peptide_kd_{topo}.json").read_text())

    nodes = list(report["nodes"])
    readouts = list(report["outputs"])
    ideal = FIXED_TOPOLOGIES[topo]
    scale_nM = ideal["training_scale_nM"]

    design_kd = kd_matrix(nodes, kd_file["Kd_nM"][topo])
    design_tot = report["fitted_total_native_nM"]
    ideal_kd = kd_matrix(nodes, ideal["Kd_nM"])
    ideal_tot = ideal["total_nM"]

    # --- self-check: reproduce the committed 160x160 grid accuracies -------------
    grid = make_uniform_samples(ideal["bands"])["uniform_test"]
    g_des = eval_banana_sample(design_kd, design_tot, nodes, readouts, grid, scale_nM)
    g_ide = eval_banana_sample(ideal_kd, ideal_tot, nodes, readouts, grid, scale_nM)
    print(f"self-check on the 160x160 geometric grid (n={g_des['n']}):")
    print(f"  design : {g_des['accuracy']*100:.2f}%   (report says "
          f"{report['stages']['optimized']['uniform_test']['accuracy']*100:.2f}%)")
    print(f"  ideal  : {g_ide['accuracy']*100:.2f}%   (report says "
          f"{report['stages']['ideal']['uniform_test']['accuracy']*100:.2f}%)")
    print(f"  median |[B]free - [A]free| , native domain : "
          f"{g_des['median_gap_nM']:.4f} nM")
    print(f"  median |[B]free - [A]free| , scaled domain (x{report['conc_scale']:g}) : "
          f"{g_des['median_gap_nM']*float(report['conc_scale']):.4f} nM")

    if len(sys.argv) < 3:
        print("\nNo banana.mat given - skipping the 4,900-sample evaluation.")
        return

    # --- the numbers the manuscript needs ---------------------------------------
    test = load_banana_mat(Path(sys.argv[2]))["test"]
    t_des = eval_banana_sample(design_kd, design_tot, nodes, readouts, test, scale_nM)
    t_ide = eval_banana_sample(ideal_kd, ideal_tot, nodes, readouts, test, scale_nM)
    print(f"\noriginal Banana test partition (n={t_des['n']}):")
    print(f"  peptide network      : {t_des['accuracy']*100:.2f}%  "
          f"({t_des['correct']}/{t_des['n']})   <- goes in the abstract, p.10 and SI Table 2")
    print(f"  target ellipses      : {t_ide['accuracy']*100:.2f}%  "
          f"({t_ide['correct']}/{t_ide['n']})   <- the ceiling, worth quoting next to it")


if __name__ == "__main__":
    main()
