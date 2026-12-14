"""Evaluate Monte Carlo gate survival under the per-realization max-min geometric-mean threshold (Nikitin criterion)."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.circuit_eq import Observable, solve_general_equilibrium
from src.consensus import ConsensusModel, DEFAULT_CALIB_PATH
from src.graph_design import _build_pair_matrix, _parse_config


PREFERRED_GRAPH_ORDER = [
    "yes_3node",
    "not_4node",
    "or_4node",
    "nor_5node",
    "and_5node",
    "nand_6node",
    "imply_5node",
    "nimply_4node_sink",
    "xor_4node",
    "xnor_5node",
    "or3_5node",
    "nimply_6node",
    "xor_7node",
    "xnor_7node",
    "ortho2_6node",
]

COMPACT_11_NAMES = {
    "yes_3node",
    "not_4node",
    "or_4node",
    "nor_5node",
    "and_5node",
    "nand_6node",
    "imply_5node",
    "nimply_4node_sink",
    "xor_4node",
    "xnor_5node",
    "or3_5node",
}

RETIRED_GRAPH_NAMES = {
    "not_3node",
    "nor_4node",
    "and_6node",
    "xnor_4node",
    "nimply_4node",
}


def _load_sigma(calib_path: Path) -> float:
    with open(calib_path, "r") as f:
        return float(json.load(f).get("loo_rmse", 0.643))


def _to_pad(raw: str, default_prefix: str) -> str:
    if len(raw) in (21, 28, 35):
        return f"{default_prefix}{raw}"
    if len(raw) == 24:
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


def eval_realization_geom_mean(
    vals: np.ndarray,
    targets: np.ndarray,
    eps: float = 1e-12,
) -> dict:
    """
    Evaluate a single realization using only its own M outputs (Nikitin criterion):
      - Nonconstant gates: T_geom = sqrt(y_min * y_max) from `vals` itself;
        passes iff all True outputs > T_geom and all False outputs < T_geom.
      - Constant gates: CONST_0 passes iff all y_k <= 0.20; CONST_1 passes iff all y_k >= 0.80.
    """
    vals = np.asarray(vals, dtype=float)
    targets = np.asarray(targets, dtype=int)
    on_mask = targets == 1
    off_mask = targets == 0

    if not np.any(on_mask):
        max_off = float(np.max(vals))
        return {
            "is_const": True,
            "const_target": 0,
            "t_mm": np.nan,
            "t_tf": np.nan,
            "pass_mm": bool(max_off <= 0.20),
            "pass_tf": bool(max_off <= 0.20),
            "pass_const_05": bool(max_off < 0.50),
            "fail_weak_true": False,
            "fail_high_false": bool(max_off > 0.20),
            "Delta": float(1.0 - max_off),
            "Fold": np.nan,
        }
    if not np.any(off_mask):
        min_on = float(np.min(vals))
        return {
            "is_const": True,
            "const_target": 1,
            "t_mm": np.nan,
            "t_tf": np.nan,
            "pass_mm": bool(min_on >= 0.80),
            "pass_tf": bool(min_on >= 0.80),
            "pass_const_05": bool(min_on > 0.50),
            "fail_weak_true": bool(min_on < 0.80),
            "fail_high_false": False,
            "Delta": float(min_on),
            "Fold": np.nan,
        }

    min_on = float(np.min(vals[on_mask]))
    max_off = float(np.max(vals[off_mask]))
    y_min = float(np.min(vals))
    y_max = float(np.max(vals))

    t_mm = float(np.sqrt(max(y_min, eps) * max(y_max, eps)))
    t_tf = float(np.sqrt(max(min_on, eps) * max(max_off, eps)))

    weak_true = bool(min_on <= t_mm)
    high_false = bool(max_off >= t_mm)
    pass_mm = (not weak_true) and (not high_false)
    pass_tf = bool(min_on > t_tf and max_off < t_tf)

    return {
        "is_const": False,
        "const_target": None,
        "t_mm": t_mm,
        "t_tf": t_tf,
        "pass_mm": pass_mm,
        "pass_tf": pass_tf,
        "pass_const_05": pass_mm,
        "fail_weak_true": weak_true,
        "fail_high_false": high_false,
        "Delta": min_on - max_off,
        "Fold": min_on / max(max_off, 0.005),
    }


def eval_against_fixed_threshold(
    vals: np.ndarray,
    targets: np.ndarray,
    t_mm: float,
    t_tf: float,
) -> dict:
    """Legacy mode: check realization outputs against a fixed external threshold."""
    vals = np.asarray(vals, dtype=float)
    targets = np.asarray(targets, dtype=int)
    on_mask = targets == 1
    off_mask = targets == 0

    if not np.any(on_mask):
        max_off = float(np.max(vals))
        return {
            "is_const": True,
            "t_mm": np.nan,
            "t_tf": np.nan,
            "pass_mm": bool(max_off <= 0.20),
            "pass_tf": bool(max_off <= 0.20),
            "pass_const_05": bool(max_off < 0.50),
            "fail_weak_true": False,
            "fail_high_false": bool(max_off > 0.20),
            "Delta": float(1.0 - max_off),
            "Fold": np.nan,
        }
    if not np.any(off_mask):
        min_on = float(np.min(vals))
        return {
            "is_const": True,
            "t_mm": np.nan,
            "t_tf": np.nan,
            "pass_mm": bool(min_on >= 0.80),
            "pass_tf": bool(min_on >= 0.80),
            "pass_const_05": bool(min_on > 0.50),
            "fail_weak_true": bool(min_on < 0.80),
            "fail_high_false": False,
            "Delta": float(min_on),
            "Fold": np.nan,
        }

    min_on = float(np.min(vals[on_mask]))
    max_off = float(np.max(vals[off_mask]))
    weak_true = bool(min_on <= t_mm)
    high_false = bool(max_off >= t_mm)
    return {
        "is_const": False,
        "t_mm": t_mm,
        "t_tf": t_tf,
        "pass_mm": (not weak_true) and (not high_false),
        "pass_tf": bool(min_on > t_tf and max_off < t_tf),
        "pass_const_05": (not weak_true) and (not high_false),
        "fail_weak_true": weak_true,
        "fail_high_false": high_false,
        "Delta": min_on - max_off,
        "Fold": min_on / max(max_off, 0.005),
    }


def run_mc_single_circuit(
    name: str,
    pkd_mat: np.ndarray,
    c0_m: np.ndarray,
    obs_list: List[dict],
    sigma_kd: float,
    conc_std: float,
    n_mc: int,
    seed: int,
    n_pip: int = 1,
    pip_seed: Optional[int] = None,
    const_val: Optional[int] = None,
    config_name: Optional[str] = None,
    threshold_mode: str = "realization",
) -> dict:
    """
    Run MC evaluation (n_mc pKd draws * n_pip pipetting draws).
    When n_pip == 1 and pip_seed is None, matches simulate_circuit.py RNG stream.
    When threshold_mode == "realization" (default), computes T_geom = sqrt(y_min * y_max)
    independently for each MC realization from its own outputs.
    """
    n = pkd_mat.shape[0]
    n_states = c0_m.shape[0]
    base_log10 = np.minimum(-np.asarray(pkd_mat, dtype=float), -2.0)
    kd_nom_m = 10.0 ** base_log10

    eq_nom = solve_general_equilibrium(c0_m, kd_nom_m)
    nom_vals_list = [obs["obj"].evaluate(eq_nom, c0_m, n) for obs in obs_list]
    nom_infos = [
        eval_realization_geom_mean(vals_nom, obs["targets"], eps=1e-12)
        for vals_nom, obs in zip(nom_vals_list, obs_list)
    ]

    raw_nom_infos = []
    for obs, vals_nom in zip(obs_list, nom_vals_list):
        if obs["obj"].kind == "free_frac":
            s_idx = obs["obj"].nodes[0]
            s_tot_nom = np.maximum(c0_m[:, s_idx], 1e-30)
            raw_rel_nom = eq_nom[:, s_idx] / s_tot_nom
            raw_nom_infos.append(eval_realization_geom_mean(raw_rel_nom, obs["targets"], eps=1e-12))
        else:
            raw_nom_infos.append(eval_realization_geom_mean(vals_nom, obs["targets"], eps=1e-12))

    is_const_circuit = (const_val is not None) or all(r["is_const"] for r in nom_infos)
    nom_delta = min(r["Delta"] for r in nom_infos)
    nom_fold = np.nan if is_const_circuit else min(r["Fold"] for r in nom_infos)
    nom_t_mm = np.nan if is_const_circuit else nom_infos[0]["t_mm"]
    nom_t_tf = np.nan if is_const_circuit else nom_infos[0]["t_tf"]
    nom_pass_mm = all(r["pass_mm"] for r in nom_infos)
    nom_pass_tf = all(r["pass_tf"] for r in nom_infos)

    rng_kd = np.random.default_rng(seed)
    rng_pip = rng_kd if pip_seed is None else np.random.default_rng(pip_seed)
    tri_i, tri_j = np.triu_indices(n)

    geom_mm_pass, geom_tf_pass, geom_mm_raw_pass, const05_pass = [], [], [], []
    old_strict_pass, old_3825_pass, old_cfg_pass = [], [], []
    fail_wt_mm, fail_hf_mm = [], []

    for _ in range(n_mc):
        pert = base_log10.copy()
        noise = rng_kd.normal(0.0, sigma_kd, size=tri_i.size)
        pert[tri_i, tri_j] += noise
        pert[tri_j, tri_i] = pert[tri_i, tri_j]
        kd_m = 10.0 ** np.minimum(pert, -2.0)

        cur_pip = 1 if (const_val is not None and n_pip > 1) else n_pip

        if cur_pip == 1:
            mult = (
                np.maximum(1.0 + rng_pip.normal(0.0, conc_std, size=c0_m.shape), 0.1)
                if conc_std > 0.0
                else np.ones_like(c0_m)
            )
            c0_stack = c0_m * mult
        else:
            mult = (
                np.maximum(1.0 + rng_pip.normal(0.0, conc_std, size=(cur_pip, n_states, n)), 0.1)
                if conc_std > 0.0
                else np.ones((cur_pip, n_states, n))
            )
            c0_stack = (c0_m[None, :, :] * mult).reshape(cur_pip * n_states, n)

        eq_stack = solve_general_equilibrium(c0_stack, kd_m)

        for p_idx in range(cur_pip):
            sl = slice(p_idx * n_states, (p_idx + 1) * n_states)
            eq_p = eq_stack[sl]
            c0_p = c0_stack[sl]

            p_mm, p_tf, p_raw_mm, p_c05 = True, True, True, True
            p_old_st, p_old_38, p_old_cfg = True, True, True
            any_wt_mm, any_hf_mm = False, False

            for obs_idx, obs in enumerate(obs_list):
                tgt = np.asarray(obs["targets"], dtype=int)
                vals = obs["obj"].evaluate(eq_p, c0_p, n)
                ninfo = nom_infos[obs_idx]

                if threshold_mode == "realization":
                    r_mm = eval_realization_geom_mean(vals, tgt, eps=1e-12)
                elif threshold_mode == "nominal":
                    r_mm = eval_against_fixed_threshold(vals, tgt, ninfo["t_mm"], ninfo["t_tf"])
                else:
                    raise ValueError(f"Unknown threshold_mode: {threshold_mode}")

                p_mm = p_mm and r_mm["pass_mm"]
                p_tf = p_tf and r_mm["pass_tf"]
                p_c05 = p_c05 and r_mm["pass_const_05"]
                any_wt_mm = any_wt_mm or r_mm["fail_weak_true"]
                any_hf_mm = any_hf_mm or r_mm["fail_high_false"]

                if obs["obj"].kind == "free_frac":
                    s_idx = obs["obj"].nodes[0]
                    s_tot_nom = np.maximum(c0_m[:, s_idx], 1e-30)
                    raw_rel = eq_p[:, s_idx] / s_tot_nom
                    if threshold_mode == "realization":
                        r_raw = eval_realization_geom_mean(raw_rel, tgt, eps=1e-12)
                    else:
                        r_raw = eval_against_fixed_threshold(
                            raw_rel,
                            tgt,
                            raw_nom_infos[obs_idx]["t_mm"],
                            raw_nom_infos[obs_idx]["t_tf"],
                        )
                    p_raw_mm = p_raw_mm and r_raw["pass_mm"]
                else:
                    p_raw_mm = p_raw_mm and r_mm["pass_mm"]

                if ninfo["is_const"]:
                    p_old_st = p_old_st and r_mm["pass_mm"]
                    p_old_38 = p_old_38 and r_mm["pass_mm"]
                    p_old_cfg = p_old_cfg and r_mm["pass_mm"]
                else:
                    min_d_cfg = float(obs.get("min_delta", 0.50)) * 0.85
                    min_f_cfg = float(obs.get("min_fold", 4.50)) * 0.85
                    p_old_st = p_old_st and (r_mm["Delta"] >= 0.425 and r_mm["Fold"] >= 4.0)
                    p_old_38 = p_old_38 and (r_mm["Delta"] >= 0.425 and r_mm["Fold"] >= 3.825)
                    p_old_cfg = p_old_cfg and (r_mm["Delta"] >= min_d_cfg and r_mm["Fold"] >= min_f_cfg)

            geom_mm_pass.append(p_mm)
            geom_tf_pass.append(p_tf)
            geom_mm_raw_pass.append(p_raw_mm)
            const05_pass.append(p_c05)
            old_strict_pass.append(p_old_st)
            old_3825_pass.append(p_old_38)
            old_cfg_pass.append(p_old_cfg)
            fail_wt_mm.append((not p_mm) and any_wt_mm)
            fail_hf_mm.append((not p_mm) and any_hf_mm)

    return {
        "Gate": name,
        "ConfigName": config_name or name,
        "N_nodes": n,
        "N_states": n_states,
        "N_obs": len(obs_list),
        "Nom_Delta": nom_delta,
        "Nom_Fold": nom_fold,
        "T_geom_MM": nom_t_mm,
        "T_geom_TF": nom_t_tf,
        "Nom_Pass_MM": nom_pass_mm,
        "Nom_Pass_TF": nom_pass_tf,
        "Old_Cfg": float(np.mean(old_cfg_pass)),
        "Old_425_3.83": float(np.mean(old_3825_pass)),
        "Old_425_4.0": float(np.mean(old_strict_pass)),
        "Geom_MM": float(np.mean(geom_mm_pass)),
        "Geom_TF": float(np.mean(geom_tf_pass)),
        "Geom_MM_RawS": float(np.mean(geom_mm_raw_pass)),
        "Const_05": float(np.mean(const05_pass)),
        "Fail_WeakTrue": float(np.mean(fail_wt_mm)),
        "Fail_HighFalse": float(np.mean(fail_hf_mm)),
    }


def evaluate_shared_16(
    shared_json: Path,
    calib_path: Path,
    sigma_kd: float,
    conc_std: float,
    n_mc: int,
    seed: int,
    threshold_mode: str = "realization",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    with open(shared_json, "r") as f:
        data = json.load(f)
    model = ConsensusModel(calib_path)
    fixed_ios: Dict[str, str] = data["fixed_ios"]
    i1_pad = fixed_ios["I1"]
    default_prefix = i1_pad[: len(i1_pad) - len(i1_pad.lstrip("-"))]

    rows_400, rows_audit = [], []
    max_nom_diff = 0.0

    for g_i, g in enumerate(data["gates"]):
        gname = g["Gate"]
        gnodes = g["Nodes"].split(",")
        targets = np.array([int(x) for x in g["Targets"]], dtype=int)
        pads = [
            fixed_ios[nm] if nm in fixed_ios else _to_pad(g["Aux_seqs"][nm], default_prefix)
            for nm in gnodes
        ]
        mat = _build_pair_matrix(model, pads)
        n_g = len(gnodes)
        pkd_sub = np.array([[mat[i][j]["pKd"] for j in range(n_g)] for i in range(n_g)], dtype=float)
        c0_m = _make_4state_c0(gnodes, g["c0_nom_uM"])

        s_idx = gnodes.index("S")
        obs = Observable(kind="free_frac", nodes=(s_idx,), ref_nodes=(s_idx,))

        kd_nom_m = 10.0 ** np.minimum(-pkd_sub, -2.0)
        vals_re = obs.evaluate(solve_general_equilibrium(c0_m, kd_nom_m), c0_m, n_g)
        max_nom_diff = max(max_nom_diff, float(np.max(np.abs(vals_re - np.array(g["vals_nom"], dtype=float)))))

        const_val = 0 if gname == "CONST_0" else (1 if gname == "CONST_1" else None)
        obs_list = [{"obj": obs, "targets": targets, "min_delta": 0.50, "min_fold": 4.50}]

        r400 = run_mc_single_circuit(
            name=gname, pkd_mat=pkd_sub, c0_m=c0_m, obs_list=obs_list,
            sigma_kd=sigma_kd, conc_std=conc_std, n_mc=n_mc, seed=seed,
            n_pip=1, pip_seed=None, const_val=const_val, config_name=gname,
            threshold_mode=threshold_mode,
        )
        rows_400.append(r400)

        raud = run_mc_single_circuit(
            name=gname, pkd_mat=pkd_sub, c0_m=c0_m, obs_list=obs_list,
            sigma_kd=sigma_kd, conc_std=conc_std, n_mc=200, seed=seed + 1700 + g_i,
            n_pip=10, pip_seed=seed + 2104 + g_i, const_val=const_val, config_name=gname,
            threshold_mode=threshold_mode,
        )
        rows_audit.append(raud)

    return pd.DataFrame(rows_400), pd.DataFrame(rows_audit)


def _discover_graph_jsons(
    graph_dir: Path,
    extra_jsons: Sequence[Path],
) -> List[Path]:
    paths: List[Path] = []
    seen = set()
    if graph_dir.exists():
        for p in sorted(graph_dir.glob("*/*_full.json")) + sorted(graph_dir.glob("*_full.json")):
            rp = p.resolve()
            if rp not in seen:
                paths.append(p)
                seen.add(rp)
    for p in extra_jsons:
        rp = p.resolve()
        if rp not in seen:
            paths.append(p)
            seen.add(rp)
    return paths


def evaluate_graph_designs(
    json_paths: Sequence[Path],
    design_id: str,
    sigma_kd: float,
    conc_std: float,
    n_mc: int,
    seed: int,
    include_retired: bool = False,
    keep_pre_adam: bool = False,
    threshold_mode: str = "realization",
) -> pd.DataFrame:
    order_idx = {k: i for i, k in enumerate(PREFERRED_GRAPH_ORDER)}
    selected: List[Tuple[str, bool, Path, dict, dict]] = []
    best_by_name: Dict[str, Tuple[str, bool, Path, dict, dict]] = {}

    for p in json_paths:
        with open(p, "r") as f:
            bundle = json.load(f)
        parsed = _parse_config(bundle["config"], allow_5mer=True)
        if parsed["mode"] != "truth_table":
            continue
        des_map = {d["design_id"]: d for d in bundle["designs"]}
        if design_id not in des_map:
            continue
        cname = parsed["name"]
        if (not include_retired) and (cname in RETIRED_GRAPH_NAMES):
            continue

        is_adam = p.name.endswith("_adam_full.json")
        entry = (cname, is_adam, p, parsed, des_map[design_id])
        if keep_pre_adam:
            selected.append(entry)
        else:
            prev = best_by_name.get(cname)
            if prev is None or (is_adam and not prev[1]):
                best_by_name[cname] = entry

    if not keep_pre_adam:
        selected = list(best_by_name.values())

    selected.sort(key=lambda item: (order_idx.get(item[0], len(order_idx)), item[0], item[1]))

    rows = []
    for cname, is_adam, p, parsed, des in selected:
        c0_m = np.array(des["c0_uM"], dtype=float) * 1e-6
        pkd_mat = np.array(des["pkd_matrix"], dtype=float)
        tag = " [ADAM]" if is_adam else ""

        r = run_mc_single_circuit(
            name=f"{cname} ({design_id}){tag}",
            pkd_mat=pkd_mat,
            c0_m=c0_m,
            obs_list=parsed["observables"],
            sigma_kd=sigma_kd,
            conc_std=conc_std,
            n_mc=n_mc,
            seed=seed,
            n_pip=1,
            pip_seed=None,
            const_val=None,
            config_name=cname,
            threshold_mode=threshold_mode,
        )
        r["source_json"] = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
        rows.append(r)
    return pd.DataFrame(rows)


def _print_geom_only_table(title: str, df: pd.DataFrame, use_config_name: bool = False) -> None:
    print(f"\n=== {title} ===")
    col = "ConfigName" if (use_config_name and "ConfigName" in df.columns) else "Gate"
    hdr = f"{'Gate':22s} | {'Geom_MM':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for _, r in df.iterrows():
        star = "*" if np.isnan(r["Nom_Fold"]) else ""
        flag = "!" if (not r["Nom_Pass_MM"]) else ""
        val_str = f"{r['Geom_MM']*100:5.1f}%{star:<1s}{flag}"
        print(f"{str(r[col]):22s} | {val_str:>7s}")
    non_const = df[~df["Nom_Fold"].isna()]
    print("-" * len(hdr))
    if len(df) != len(non_const):
        print(f"Mean (all {len(df):2d}):        {df['Geom_MM'].mean()*100:5.1f}% (*const: <=0.20 / >=0.80)")
        if len(non_const) > 0:
            print(
                f"Mean (non-const {len(non_const):2d}):  {non_const['Geom_MM'].mean()*100:5.1f}% "
                f"(range {non_const['Geom_MM'].min()*100:5.1f}%..{non_const['Geom_MM'].max()*100:5.1f}%)"
            )
    elif len(non_const) > 0:
        print(
            f"Mean ({len(non_const):2d}):            {non_const['Geom_MM'].mean()*100:5.1f}% "
            f"(range {non_const['Geom_MM'].min()*100:5.1f}%..{non_const['Geom_MM'].max()*100:5.1f}%)"
        )


def _print_table(title: str, df: pd.DataFrame, include_cfg: bool = False) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Gate':30s} | {'NomD':>5s} {'NomF':>6s} | {'T_MM':>6s} {'T_TF':>6s} | "
        + (f"{'OldCfg':>6s} " if include_cfg else "")
        + f"{'Old4.0':>6s} | {'GeomMM':>6s} {'RawSMM':>6s} {'GeomTF':>6s} | "
        f"{'FailWT':>6s} {'FailHF':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for _, r in df.iterrows():
        f_str = "   -  " if np.isnan(r["Nom_Fold"]) else f"{r['Nom_Fold']:5.1f}x"
        t_mm_str = "  -   " if np.isnan(r["T_geom_MM"]) else f"{r['T_geom_MM']:6.3f}"
        t_tf_str = "  -   " if np.isnan(r["T_geom_TF"]) else f"{r['T_geom_TF']:6.3f}"
        mm_flag = "" if r["Nom_Pass_MM"] else "!"
        cfg_part = f"{r['Old_Cfg']*100:5.1f}% " if include_cfg else ""
        print(
            f"{r['Gate']:30s} | {r['Nom_Delta']:5.3f} {f_str} | {t_mm_str} {t_tf_str} | "
            + cfg_part
            + f"{r['Old_425_4.0']*100:5.1f}% | "
            f"{r['Geom_MM']*100:5.1f}%{mm_flag:1s}"
            f"{r['Geom_MM_RawS']*100:5.1f}% {r['Geom_TF']*100:5.1f}% | "
            f"{r['Fail_WeakTrue']*100:5.1f}% {r['Fail_HighFalse']*100:5.1f}%"
        )
    non_const = df[~df["Nom_Fold"].isna()]
    print("-" * len(hdr))
    if len(df) != len(non_const):
        print(
            f"Mean (all {len(df):2d}): Old4.0={df['Old_425_4.0'].mean()*100:5.1f}% | "
            f"GeomMM={df['Geom_MM'].mean()*100:5.1f}% (Const <0.5/>0.5: {df['Const_05'].mean()*100:5.1f}%) | "
            f"GeomTF={df['Geom_TF'].mean()*100:5.1f}%"
        )
    if len(non_const) > 0:
        print(
            f"Mean (non-const {len(non_const):2d}): Old4.0={non_const['Old_425_4.0'].mean()*100:5.1f}% | "
            f"GeomMM={non_const['Geom_MM'].mean()*100:5.1f}% "
            f"(range {non_const['Geom_MM'].min()*100:5.1f}%..{non_const['Geom_MM'].max()*100:5.1f}%) | "
            f"GeomTF={non_const['Geom_TF'].mean()*100:5.1f}%"
        )
    if not df["Nom_Pass_MM"].all():
        bad = df.loc[~df["Nom_Pass_MM"], "Gate"].tolist()
        print(f"NOTE ('!' above): GeomMM fails at nominal on: {bad}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Evaluate MC gate survival using per-realization max-min geometric mean (Nikitin)."
    )
    p.add_argument("--shared-json", type=Path, default=ROOT / "results" / "shared_16gates" / "shared_ios_full.json")
    p.add_argument("--graph-dir", type=Path, default=ROOT / "results" / "graph_designs")
    p.add_argument("--extra-json", type=Path, nargs="*", default=[])
    p.add_argument("--include-retired", action="store_true")
    p.add_argument("--keep-pre-adam", action="store_true")
    p.add_argument("--design-id", type=str, default="D01")
    p.add_argument("--calib", type=Path, default=DEFAULT_CALIB_PATH)
    p.add_argument("--n-mc", type=int, default=400)
    p.add_argument("--conc-std", type=float, default=0.015)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--threshold-mode",
        type=str,
        choices=["realization", "nominal"],
        default="realization",
        help="Compute T_geom per MC realization (Nikitin default) or fixed from nominal gate.",
    )
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    p.add_argument("--detailed", action="store_true", help="Print all diagnostic columns and tables.")
    args = p.parse_args()

    sigma_kd = _load_sigma(args.calib)
    print(
        f"Settings: threshold_mode={args.threshold_mode}, sigma_pKd={sigma_kd:.3f}, "
        f"conc_std={args.conc_std:.3f}, n_mc={args.n_mc}, seed={args.seed}"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.shared_json.exists():
        df_16_400, df_16_aud = evaluate_shared_16(
            args.shared_json,
            args.calib,
            sigma_kd,
            args.conc_std,
            args.n_mc,
            args.seed,
            threshold_mode=args.threshold_mode,
        )
        if args.detailed:
            _print_table(f"Shared 16 Gates (Methods: n_mc={args.n_mc}, seed={args.seed})", df_16_400)
            _print_table("Shared 16 Gates (Audit protocol: n_mc=200 x n_pip=10)", df_16_aud)
        else:
            _print_geom_only_table(f"Shared 16 Gates (n_mc={args.n_mc}, seed={args.seed})", df_16_400)
        df_16_400.to_csv(args.out_dir / "geom_mean_shared16_mc400.csv", index=False)
        df_16_aud.to_csv(args.out_dir / "geom_mean_shared16_audit200x10.csv", index=False)
    else:
        print(f"Skipping shared_16: not found at {args.shared_json}")

    graph_jsons = _discover_graph_jsons(args.graph_dir, args.extra_json)
    if graph_jsons:
        df_g = evaluate_graph_designs(
            graph_jsons,
            args.design_id,
            sigma_kd,
            args.conc_std,
            args.n_mc,
            args.seed,
            include_retired=args.include_retired,
            keep_pre_adam=args.keep_pre_adam,
            threshold_mode=args.threshold_mode,
        )
        if args.detailed:
            _print_table(
                f"Individual / Alternative Topologies (Methods: n_mc={args.n_mc}, seed={args.seed})",
                df_g,
                include_cfg=True,
            )
        df_g.to_csv(args.out_dir / "geom_mean_alt_topologies_mc400.csv", index=False)

        df_c11 = df_g[df_g["ConfigName"].isin(COMPACT_11_NAMES)].copy()
        if not df_c11.empty:
            if args.detailed:
                print(f"\n=== Summary: Compact {len(df_c11)} standalone topologies (Fig. S1 / Results p. 9) ===")
                print(
                    f"Geom_MM: mean={df_c11['Geom_MM'].mean()*100:.1f}%, "
                    f"range={df_c11['Geom_MM'].min()*100:.1f}%..{df_c11['Geom_MM'].max()*100:.1f}%"
                )
                print(
                    f"Geom_TF: mean={df_c11['Geom_TF'].mean()*100:.1f}%, "
                    f"range={df_c11['Geom_TF'].min()*100:.1f}%..{df_c11['Geom_TF'].max()*100:.1f}%"
                )
                print(
                    f"Old4.0:  mean={df_c11['Old_425_4.0'].mean()*100:.1f}%, "
                    f"range={df_c11['Old_425_4.0'].min()*100:.1f}%..{df_c11['Old_425_4.0'].max()*100:.1f}%"
                )
            else:
                _print_geom_only_table(
                    f"Compact {len(df_c11)} Topologies (Fig. S1, n_mc={args.n_mc}, seed={args.seed})",
                    df_c11,
                    use_config_name=True,
                )
            df_c11.to_csv(args.out_dir / "geom_mean_compact11_mc400.csv", index=False)
    else:
        print(f"No truth_table *_full.json found under {args.graph_dir}")


if __name__ == "__main__":
    main()
