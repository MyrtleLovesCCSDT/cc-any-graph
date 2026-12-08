"""Audit 1D quality, unique peptide count, unused-input robustness, and Fold>=4.0 on shared_ios_full.json."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.circuit_eq import Observable, evaluate_truth_table, solve_general_equilibrium
from src.consensus import ConsensusModel, DEFAULT_CALIB_PATH
from src.graph_design import _build_pair_matrix, _cached_slippage
from scripts.check_eqconc_and_adam import generate_mc_batches


def _intended_edges(gate_name: str, gnodes: List[str]) -> List[Tuple[str, str]]:
    if gate_name == "CONST_0":
        return [("Q1", "S")]
    if gate_name == "CONST_1":
        return []
    if gate_name == "AND":
        return [("I1", "Q4"), ("I2", "Q3"), ("Q3", "S"), ("Q4", "S")]
    if gate_name == "OR":
        return [("I1", "Q2"), ("I2", "Q2"), ("Q2", "S")]
    if gate_name == "XOR":
        return [("I1", "M1"), ("I2", "M2"), ("M1", "Q1"), ("M2", "Q1"), ("I1", "Q2"), ("I2", "Q2"), ("Q1", "S"), ("Q2", "S")]
    if gate_name == "XNOR":
        return [("I1", "M3"), ("I2", "M4"), ("M3", "Q3"), ("M4", "Q4"), ("I2", "Q3"), ("I1", "Q4"), ("Q3", "S"), ("Q4", "S")]
    if gate_name == "NOR":
        return [("I1", "M5"), ("I2", "M5"), ("M5", "Q1"), ("Q1", "S")]
    if gate_name == "NAND":
        return [("I1", "M1"), ("I2", "M2"), ("M1", "Q1"), ("M2", "Q1"), ("Q1", "S")]
    if gate_name == "ID_I1":
        return [("I1", "Q4"), ("Q4", "S")]
    if gate_name == "ID_I2":
        return [("I2", "Q3"), ("Q3", "S")]
    if gate_name == "NOT_I1":
        return [("I1", "M1"), ("M1", "Q1"), ("Q1", "S")]
    if gate_name == "NOT_I2":
        return [("I2", "M2"), ("M2", "Q1"), ("Q1", "S")]
    if gate_name == "IMPLY_I1":
        return [("I1", "M3"), ("M3", "Q3"), ("I2", "Q3"), ("Q3", "S")]
    if gate_name == "IMPLY_I2":
        return [("I2", "M4"), ("M4", "Q4"), ("I1", "Q4"), ("Q4", "S")]
    if gate_name == "NIMPLY_I1":
        if "Qa" in gnodes:
            return [("I1", "Qa"), ("Qa", "S"), ("I2", "M"), ("M", "Qb"), ("Qb", "S")]
        return [("I1", "Q4"), ("Q4", "S"), ("I2", "M2"), ("M2", "Q1"), ("Q1", "S")]
    if gate_name == "NIMPLY_I2":
        if "Qa" in gnodes:
            return [("I2", "Qa"), ("Qa", "S"), ("I1", "M"), ("M", "Qb"), ("Qb", "S")]
        return [("I2", "Q3"), ("Q3", "S"), ("I1", "M1"), ("M1", "Q1"), ("Q1", "S")]
    raise ValueError(f"Unknown gate: {gate_name}")


def _to_pad(raw: str, default_prefix: str) -> str:
    if len(raw) in (21, 28, 35):
        return f"{default_prefix}{raw}"
    if len(raw) == 24:
        # 35mer starting at heptad position d (+4 offset vs g)
        return "-" * (len(default_prefix) + 4) + raw
    raise ValueError(f"Unexpected peptide length {len(raw)} for {raw}")


def _make_4state_c0(gnodes: List[str], c0_map: Dict[str, float]) -> np.ndarray:
    arr = np.zeros((4, len(gnodes)), dtype=float)
    for r, (i1_on, i2_on) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        for c, nm in enumerate(gnodes):
            if nm == "I1":
                arr[r, c] = (c0_map["I1"] * 1e-6) if i1_on else 0.0
            elif nm == "I2":
                arr[r, c] = (c0_map["I2"] * 1e-6) if i2_on else 0.0
            else:
                arr[r, c] = c0_map[nm] * 1e-6
    return arr


def _net_charge(seq: str) -> int:
    return sum(1 for ch in seq if ch in ("K", "R")) - sum(1 for ch in seq if ch in ("E", "D"))


def main():
    p = argparse.ArgumentParser(description="Audit shared_ios_full.json (1D metrics, peptide count, unused I1/I2, Fold>=4.0).")
    p.add_argument("--json", type=Path, default=ROOT / "results" / "shared_16gates" / "shared_ios_full.json")
    p.add_argument("--calib", type=Path, default=DEFAULT_CALIB_PATH)
    p.add_argument("--out-csv", type=Path, default=ROOT / "results" / "shared_16gates" / "audit_16gates.csv")
    p.add_argument("--n-mc", type=int, default=200)
    p.add_argument("--n-pip", type=int, default=10)
    p.add_argument("--conc-std", type=float, default=0.015)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--refit-fold4", action="store_true", help="Also run Refit-c0 MC at Delta>=0.425, Fold>=4.0.")
    args = p.parse_args()

    with open(args.json, "r") as f:
        data = json.load(f)
    with open(args.calib, "r") as f:
        sigma_kd = float(json.load(f).get("loo_rmse", 0.643))

    model = ConsensusModel(args.calib)
    slip_cache: Dict[Tuple[str, str], Tuple[float, str]] = {}
    fixed_ios: Dict[str, str] = data["fixed_ios"]
    i1_pad = fixed_ios["I1"]
    default_prefix = i1_pad[: len(i1_pad) - len(i1_pad.lstrip("-"))]

    # Reference ON concentrations for I1/I2 (for testing CONST/1-input gates with unused I1/I2 in the tube)
    by_name = {g["Gate"]: g for g in data["gates"]}
    ref_i1_uM = max(by_name["XOR"]["c0_nom_uM"]["I1"], by_name["XNOR"]["c0_nom_uM"]["I1"])
    ref_i2_uM = max(by_name["XOR"]["c0_nom_uM"]["I2"], by_name["XNOR"]["c0_nom_uM"]["I2"])
    print(f"Reference unused-input test concentrations (max of XOR/XNOR): I1={ref_i1_uM:.2f} uM, I2={ref_i2_uM:.2f} uM")

    # 1. Inventory unique peptides across all 16 gates
    uniq_peps: Dict[str, dict] = {}
    for nm, pd_s in fixed_ios.items():
        raw = pd_s.lstrip("-")
        uniq_peps[raw] = {
            "raw": raw, "pad": pd_s, "roles": {f"SHARED_{nm}"}, "gates": set(),
            "len": len(raw), "chg": _net_charge(raw), "homo_pKd": model.predict_pair(pd_s, pd_s)["pKd"],
        }

    for g in data["gates"]:
        for nm in g["Nodes"].split(","):
            if nm in fixed_ios:
                uniq_peps[fixed_ios[nm].lstrip("-")]["gates"].add(g["Gate"])
            else:
                raw = g["Aux_seqs"][nm]
                pd_s = _to_pad(raw, default_prefix)
                if raw not in uniq_peps:
                    uniq_peps[raw] = {
                        "raw": raw, "pad": pd_s, "roles": set(), "gates": set(),
                        "len": len(raw), "chg": _net_charge(raw), "homo_pKd": model.predict_pair(pd_s, pd_s)["pKd"],
                    }
                uniq_peps[raw]["roles"].add(f"{g['Gate']}:{nm}")
                uniq_peps[raw]["gates"].add(g["Gate"])

    print(f"\n=== Unique Peptides Total: {len(uniq_peps)} ===")
    for idx_p, info in enumerate(uniq_peps.values(), 1):
        roles_str = ",".join(sorted(info["roles"]))
        print(
            f"  {idx_p:2d}. len={info['len']} chg={info['chg']:+d} homo={info['homo_pKd']:.2f} | "
            f"{info['raw']} | used_in={len(info['gates']):2d} gates | {roles_str}"
        )

    # 2. Per-gate 1D audit + Static MC (Fold 3.825 vs 4.0) + Unused-Input audit
    if args.refit_fold4:
        from scripts.design_16gates_shared import _evaluate_gate_suite

    audit_rows = []
    print("\n=== 16-Gate 1D & Threshold Audit ===")
    for g_i, g in enumerate(data["gates"]):
        gname = g["Gate"]
        gnodes = g["Nodes"].split(",")
        targets = np.array([int(x) for x in g["Targets"]], dtype=int)
        pads = [fixed_ios[nm] if nm in fixed_ios else _to_pad(g["Aux_seqs"][nm], default_prefix) for nm in gnodes]

        mat = _build_pair_matrix(model, pads)
        n_g = len(gnodes)
        pkd_sub = np.array([[mat[i][j]["pKd"] for j in range(n_g)] for i in range(n_g)], dtype=float)
        kd_nom_m = 10.0 ** np.minimum(-pkd_sub, -2.0)

        s_idx = gnodes.index("S")
        obs = Observable(kind="free_frac", nodes=(s_idx,), ref_nodes=(s_idx,))
        c0_m = _make_4state_c0(gnodes, g["c0_nom_uM"])

        # Sanity check that reconstructed pKd matches saved vals_nom
        eq_nom = solve_general_equilibrium(c0_m, kd_nom_m)
        vals_re = obs.evaluate(eq_nom, c0_m, n_g)
        max_diff = float(np.max(np.abs(vals_re - np.array(g["vals_nom"], dtype=float))))

        # 1D graph quality metrics
        edges = _intended_edges(gname, gnodes)
        edge_set = {(min(gnodes.index(u), gnodes.index(v)), max(gnodes.index(u), gnodes.index(v))) for u, v in edges}
        worst_off, worst_homo = -99.0, -99.0
        for i in range(n_g):
            for j in range(i, n_g):
                if i == j:
                    worst_homo = max(worst_homo, pkd_sub[i, j])
                elif (i, j) not in edge_set:
                    worst_off = max(worst_off, pkd_sub[i, j])

        slips = []
        all_par, all_sh0 = True, True
        for u, v in edges:
            iu, iv = gnodes.index(u), gnodes.index(v)
            sc = mat[iu][iv]
            if sc.get("iCipa_best_orient", "PAR") != "PAR":
                all_par = False
            if u != "S" and v != "S" and sc.get("iCipa_best_shift", 0) != 0:
                all_sh0 = False
            sl, _ = _cached_slippage(model, pads[iu], pads[iv], slip_cache)
            slips.append(float(sl))
        min_slip = min(slips) if slips else np.nan
        max_c0_uM = max(g["c0_nom_uM"].values())

        # Static MC comparison at (0.425, 3.825) vs (0.425, 4.0) vs (0.35, 2.5)
        kd_mc, _ = generate_mc_batches(pkd_sub, n_mc=args.n_mc, sigma_kd=sigma_kd, seed=args.seed + 1700 + g_i)
        rng_p = np.random.default_rng(args.seed + 2104 + g_i)
        is_const = gname in ("CONST_0", "CONST_1")

        st_3825, st_4000, st_035 = [], [], []
        for k in range(args.n_mc):
            if is_const:
                mult = np.maximum(1.0 + rng_p.normal(0.0, args.conc_std, size=c0_m.shape), 0.1)
                vk = obs.evaluate(solve_general_equilibrium(c0_m * mult, kd_mc[k]), c0_m * mult, n_g)
                ok = (np.max(vk) <= 0.20) if gname == "CONST_0" else (np.min(vk) >= 0.80)
                st_3825.append(ok); st_4000.append(ok); st_035.append(ok)
            else:
                for _ in range(args.n_pip):
                    mult = np.maximum(1.0 + rng_p.normal(0.0, args.conc_std, size=c0_m.shape), 0.1)
                    ttk = evaluate_truth_table(kd_mc[k], c0_m * mult, obs, targets)
                    st_3825.append((ttk["Delta"] >= 0.425) and (ttk["Fold"] >= 3.825))
                    st_4000.append((ttk["Delta"] >= 0.425) and (ttk["Fold"] >= 4.000))
                    st_035.append((ttk["Delta"] >= 0.350) and (ttk["Fold"] >= 2.500))

        # Check unused I1/I2 in the pot (for CONST_0, CONST_1, ID_I1, ID_I2, NOT_I1, NOT_I2)
        missing_ins = [inp for inp in ("I1", "I2") if inp not in gnodes]
        with_in_nom_D, with_in_nom_F, with_in_mc_3825, with_in_mc_035 = np.nan, np.nan, np.nan, np.nan
        if missing_ins:
            full_nodes = gnodes + missing_ins
            full_pads = pads + [fixed_ios[inp] for inp in missing_ins]
            mat_f = _build_pair_matrix(model, full_pads)
            pkd_f = np.array([[mat_f[i][j]["pKd"] for j in range(len(full_nodes))] for i in range(len(full_nodes))], dtype=float)
            kd_f_nom = 10.0 ** np.minimum(-pkd_f, -2.0)
            c0_map_f = dict(g["c0_nom_uM"])
            if "I1" in missing_ins:
                c0_map_f["I1"] = ref_i1_uM
            if "I2" in missing_ins:
                c0_map_f["I2"] = ref_i2_uM
            c0_f_m = _make_4state_c0(full_nodes, c0_map_f)
            s_idx_f = full_nodes.index("S")
            obs_f = Observable(kind="free_frac", nodes=(s_idx_f,), ref_nodes=(s_idx_f,))
            n_f = len(full_nodes)
            vals_f_nom = obs_f.evaluate(solve_general_equilibrium(c0_f_m, kd_f_nom), c0_f_m, n_f)
            if is_const:
                with_in_nom_D = float(1.0 - np.max(vals_f_nom)) if gname == "CONST_0" else float(np.min(vals_f_nom))
            else:
                ttf = evaluate_truth_table(kd_f_nom, c0_f_m, obs_f, targets)
                with_in_nom_D, with_in_nom_F = float(ttf["Delta"]), float(ttf["Fold"])

            kd_f_mc, _ = generate_mc_batches(pkd_f, n_mc=args.n_mc, sigma_kd=sigma_kd, seed=args.seed + 9000 + g_i)
            rng_f = np.random.default_rng(args.seed + 9100 + g_i)
            mc_f_3825, mc_f_035 = [], []
            for k in range(args.n_mc):
                if is_const:
                    mult = np.maximum(1.0 + rng_f.normal(0.0, args.conc_std, size=c0_f_m.shape), 0.1)
                    vk = obs_f.evaluate(solve_general_equilibrium(c0_f_m * mult, kd_f_mc[k]), c0_f_m * mult, n_f)
                    ok = (np.max(vk) <= 0.20) if gname == "CONST_0" else (np.min(vk) >= 0.80)
                    mc_f_3825.append(ok); mc_f_035.append(ok)
                else:
                    for _ in range(args.n_pip):
                        mult = np.maximum(1.0 + rng_f.normal(0.0, args.conc_std, size=c0_f_m.shape), 0.1)
                        ttk = evaluate_truth_table(kd_f_mc[k], c0_f_m * mult, obs_f, targets)
                        mc_f_3825.append((ttk["Delta"] >= 0.425) and (ttk["Fold"] >= 3.825))
                        mc_f_035.append((ttk["Delta"] >= 0.350) and (ttk["Fold"] >= 2.500))
            with_in_mc_3825 = float(np.mean(mc_f_3825))
            with_in_mc_035 = float(np.mean(mc_f_035))

        refit_f4 = np.nan
        if args.refit_fold4:
            ns = SimpleNamespace(
                s_uM=g["c0_nom_uM"]["S"], con_min=0.1, con_max=20.0,
                n_mc=args.n_mc, n_starts=6, n_pip=args.n_pip, conc_std=args.conc_std,
                strict_delta=0.425, strict_fold=4.0, eqtk_polish=True,
            )
            gspec = {"name": gname, "nodes": gnodes, "targets": targets.tolist()}
            if is_const:
                gspec["const"] = 0 if gname == "CONST_0" else 1
            res4 = _evaluate_gate_suite(gspec, pkd_sub, ns, sigma_kd, seed=args.seed + 1700 + g_i)
            refit_f4 = res4["Refit_MC"]

        row = {
            "Gate": gname,
            "val_diff": max_diff,
            "worst_off_pKd": worst_off,
            "worst_homo_pKd": worst_homo,
            "min_slip": min_slip,
            "PAR_sh0": f"{all_par}/{all_sh0}",
            "max_c0_uM": max_c0_uM,
            "St_3.825": float(np.mean(st_3825)),
            "St_4.0": float(np.mean(st_4000)),
            "St_0.35": float(np.mean(st_035)),
            "Refit_saved_3.825": g["Refit_MC"],
            "Refit_4.0": refit_f4,
            "WithUnusedIn_NomD": with_in_nom_D,
            "WithUnusedIn_NomF": with_in_nom_F,
            "WithUnusedIn_St3.825": with_in_mc_3825,
            "WithUnusedIn_St0.35": with_in_mc_035,
        }
        audit_rows.append(row)
        unused_str = "" if np.isnan(with_in_nom_D) else f" | +unusedIn: NomD={with_in_nom_D:.3f}, St3.83={with_in_mc_3825*100:.1f}%"
        rf4_str = "" if np.isnan(refit_f4) else f" | Refit4.0={refit_f4*100:.1f}%"
        print(
            f"  {gname:10s} | diff={max_diff:.1e} | off={worst_off:4.2f} homo={worst_homo:4.2f} slip={min_slip:4.1f} | "
            f"maxC0={max_c0_uM:4.1f} | St(3.83/4.0)={np.mean(st_3825)*100:5.1f}%/{np.mean(st_4000)*100:5.1f}%{rf4_str}{unused_str}"
        )

    df = pd.DataFrame(audit_rows)
    df.to_csv(args.out_csv, index=False)
    print(f"\nMean Static(3.825)={df['St_3.825'].mean()*100:.1f}% vs Static(4.0)={df['St_4.0'].mean()*100:.1f}%")
    if args.refit_fold4:
        print(f"Mean Refit(3.825)={df['Refit_saved_3.825'].mean()*100:.1f}% vs Refit(4.0)={df['Refit_4.0'].mean()*100:.1f}%")
    print(f"Saved -> {args.out_csv}")


if __name__ == "__main__":
    main()
