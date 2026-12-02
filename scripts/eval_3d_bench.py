#!/usr/bin/env python3
"""Evaluate Boltz-2 + PyRosetta benchmark against experimental ground truth."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    mask = np.isfinite(scores)
    y, s = y_true[mask], scores[mask]
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u, _ = stats.mannwhitneyu(pos, neg, alternative="greater")
    return float(u / (len(pos) * len(neg)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--boltz", type=Path, required=True)
    ap.add_argument("--rosetta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    boltz = pd.read_csv(args.boltz)
    ros = pd.read_csv(args.rosetta)

    ros_only_cols = ["job_id"] + [c for c in ros.columns if c != "job_id" and c not in boltz.columns]
    df = man.merge(boltz, on="job_id", how="left").merge(ros[ros_only_cols], on="job_id", how="left")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    # ------------------------------------------------------------------
    # 1. Antiparallel vs Parallel orientation test
    # ------------------------------------------------------------------
    print("\n================ [BLOCK 1] ANTIPARALLEL ORIENTATION ================")
    b1 = df[df["block"] == "1_antiparallel"].copy()
    def _pred_orient(c):
        if pd.isna(c):
            return "NA"
        if c >= 0.50:
            return "PAR"
        if c <= -0.50:
            return "ANTIPAR"
        return "CROSSED"

    b1["pred_orient"] = b1["cos_AB"].apply(_pred_orient)
    b1["ok"] = [
        (p == "ANTIPAR" if "ANTIPAR" in e else (p == "PAR" if e == "PAR" else True))
        for p, e in zip(b1["pred_orient"], b1["expected_orient"])
    ]
    cols1 = ["bench_id", "expected_orient", "pred_orient", "cos_AB", "frac_par_samples", "iptm", "packstat", "sc_value", "delta_unsatHbonds", "dG_separated"]
    print(b1[[c for c in cols1 if c in b1.columns]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ------------------------------------------------------------------
    # 2. Trimer switches: 2x vs 3x + scorecard_3d_graph trimer trap logic
    # ------------------------------------------------------------------
    print("\n================ [BLOCK 2] DIMER (2x) vs TRIMER (3x) ================")
    b2 = df[df["block"] == "2_trimer_switch"].copy()
    rows2 = []
    for bid, grp in b2.groupby("bench_id", sort=False):
        r2 = grp[grp["stoich"] == 2].iloc[0] if (grp["stoich"] == 2).any() else None
        r3 = grp[grp["stoich"] == 3].iloc[0] if (grp["stoich"] == 3).any() else None
        if r2 is None or r3 is None:
            continue
        # Exact trimer detector rule from scorecard_3d_graph.py
        c_ok = (r3.get("min_pair_contacts_45A", 0) >= 15)
        pae_ok = (r3.get("max_pair_inter_pae", 99) <= 10.0)
        iptm_ok = (r3.get("min_pair_iptm", 0) >= 0.70)
        dg_ok = (r3.get("dG_separated", 0) <= -10.0)
        core_ok = (r3.get("delta_unsatHbonds", 99) <= 1.5) and (r3.get("packstat", 0) >= 0.58) and (r3.get("sc_value", 0) >= 0.76)
        trap_3d = bool(c_ok and pae_ok and iptm_ok and dg_ok and core_ok)

        rows2.append({
            "bench_id": bid,
            "true_state": r2["expected_oligomer"],
            "iptm_2x": r2.get("iptm", np.nan),
            "iptm_3x": r3.get("iptm", np.nan),
            "minPair_iptm_3x": r3.get("min_pair_iptm", np.nan),
            "maxPair_PAE_3x": r3.get("max_pair_inter_pae", np.nan),
            "pack_2x": r2.get("packstat", np.nan),
            "pack_3x": r3.get("packstat", np.nan),
            "sc_2x": r2.get("sc_value", np.nan),
            "sc_3x": r3.get("sc_value", np.nan),
            "unsat_2x": r2.get("delta_unsatHbonds", np.nan),
            "unsat_3x": r3.get("delta_unsatHbonds", np.nan),
            "dG_2x": r2.get("dG_separated", np.nan),
            "dG_3x": r3.get("dG_separated", np.nan),
            "TRIMER_TRAP_3D": trap_3d,
        })
    print(pd.DataFrame(rows2).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ------------------------------------------------------------------
    # 3. Binders vs Unstable/Non-binders (all 2-mers + Block 3)
    # ------------------------------------------------------------------
    print("\n================ [BLOCK 3] BINDERS vs NON-BINDERS (2-MERS) ================")
    is_pos = (
        ((df["block"] == "3_unstable_neg") & (df["expected_oligomer"] != "nonbinder"))
        | ((df["block"] == "1_antiparallel") & (df["stoich"] == 2) & (df["bench_id"] != "IAAL_E3_K3"))
        | ((df["block"] == "2_trimer_switch") & (df["stoich"] == 2) & (df["expected_oligomer"] == "homodimer"))
    )
    is_neg = (df["block"] == "3_unstable_neg") & (df["expected_oligomer"] == "nonbinder")

    sub = df[is_pos | is_neg].copy()
    sub["label"] = np.where(is_pos[sub.index], 1, 0)
    # Current scorecard_3d_graph.py dimer structural gate check
    sub["pass_gate"] = (
        (sub["iptm"] >= 0.90)
        & (sub["packstat"] >= 0.595)
        & (sub["sc_value"] >= 0.80)
        & (sub["delta_unsatHbonds"] <= 2.0)
        & (sub["relax_ca_rmsd"] <= 2.0)
    )
    cols3 = ["bench_id", "label", "pass_gate", "iptm", "inter_pae", "packstat", "sc_value", "delta_unsatHbonds", "dG_per_SASA100", "dG_separated"]
    print(sub[[c for c in cols3 if c in sub.columns]].sort_values(["label", "packstat"], ascending=[False, False]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    y = sub["label"].to_numpy()
    print(f"\nPositives n={int((y==1).sum())}, Negatives n={int((y==0).sum())}")
    print("Metric ROC AUC (higher = better separation):")
    for col, sign in [
        ("packstat", +1.0),
        ("sc_value", +1.0),
        ("delta_unsatHbonds", -1.0),
        ("iptm", +1.0),
        ("inter_pae", -1.0),
        ("dG_per_SASA100", -1.0),
        ("dG_separated", -1.0),
    ]:
        if col in sub.columns:
            auc = roc_auc(y, sign * sub[col].to_numpy(dtype=float))
            print(f"  {col:20s}: ROC_AUC = {auc:.3f}")

    tp = int(((y == 1) & sub["pass_gate"]).sum())
    fp = int(((y == 0) & sub["pass_gate"]).sum())
    print(f"\nCurrent scorecard_3d_graph dimer gate (iptm>=0.90, pack>=0.595, sc>=0.80, unsat<=2, rmsd<=2):")
    print(f"  Binders passed    : {tp}/{int((y==1).sum())}")
    print(f"  Non-binders leaked: {fp}/{int((y==0).sum())}")
    print(f"\nFull merged results saved to: {args.out}")


if __name__ == "__main__":
    main()
