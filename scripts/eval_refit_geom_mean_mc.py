"""Evaluate Static vs Refit-c0 MC survival under per-realization Nikitin geometric-mean threshold."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.check_eqconc_and_adam import (
    AdamArgs,
    eq_conc_damped,
    eval_obs_jax,
    generate_mc_batches,
    optimize_batch_c0_ADAM,
)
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
            "t_mm": np.nan,
            "pass_mm": bool(max_off <= 0.20),
            "margin_log": float(0.20 - max_off),
            "Delta": float(1.0 - max_off),
            "Fold": np.nan,
        }
    if not np.any(off_mask):
        min_on = float(np.min(vals))
        return {
            "is_const": True,
            "t_mm": np.nan,
            "pass_mm": bool(min_on >= 0.80),
            "margin_log": float(min_on - 0.80),
            "Delta": float(min_on),
            "Fold": np.nan,
        }

    min_on = float(np.min(vals[on_mask]))
    max_off = float(np.max(vals[off_mask]))
    y_min = float(np.min(vals))
    y_max = float(np.max(vals))

    t_mm = float(np.sqrt(max(y_min, eps) * max(y_max, eps)))
    pass_mm = bool((min_on > t_mm) and (max_off < t_mm))

    log_t = float(np.log(t_mm))
    m_true = float(np.log(max(min_on, eps)) - log_t)
    m_false = float(log_t - np.log(max(max_off, eps)))
    margin_log = min(m_true, m_false)

    return {
        "is_const": False,
        "t_mm": t_mm,
        "pass_mm": pass_mm,
        "margin_log": margin_log,
        "Delta": min_on - max_off,
        "Fold": min_on / max(max_off, 0.005),
    }


def _eval_geom_all_obs(kd_m: np.ndarray, c0_m: np.ndarray, obs_list: List[dict]) -> dict:
    n = kd_m.shape[0]
    eq = solve_general_equilibrium(c0_m, kd_m)
    all_pass = True
    margins, deltas, folds = [], [], []
    is_const_all = True
    for obs in obs_list:
        vals = obs["obj"].evaluate(eq, c0_m, n)
        res = eval_realization_geom_mean(vals, obs["targets"], eps=1e-12)
        all_pass = all_pass and res["pass_mm"]
        is_const_all = is_const_all and res["is_const"]
        margins.append(res["margin_log"])
        deltas.append(res["Delta"])
        if not np.isnan(res["Fold"]):
            folds.append(res["Fold"])
    return {
        "is_const": is_const_all,
        "pass_mm": all_pass,
        "min_margin": float(min(margins)),
        "min_delta": float(min(deltas)),
        "min_fold": float(min(folds)) if folds else np.nan,
    }


def _eqtk_polish_single(
    kd_m: np.ndarray,
    theta_init: np.ndarray,
    fixed_vec: np.ndarray,
    param_to_node: np.ndarray,
    active_mask: np.ndarray,
    obs_list: List[dict],
    con_min: float,
    con_max: float,
    refit_objective: str = "geom",
    maxfev: int = 160,
):
    def _unpack_c0_m(theta_vec: np.ndarray) -> np.ndarray:
        theta_c = np.clip(theta_vec, con_min, con_max)
        levels = fixed_vec.copy()
        levels += param_to_node @ theta_c
        return active_mask * levels[None, :] * 1e-6

    def _obj(theta_vec: np.ndarray) -> float:
        theta_c = np.clip(theta_vec, con_min, con_max)
        bound_pen = 50.0 * float(np.sum((theta_vec - theta_c) ** 2))
        c0_m = _unpack_c0_m(theta_c)
        ev = _eval_geom_all_obs(kd_m, c0_m, obs_list)
        if refit_objective == "geom":
            m = ev["min_margin"]
            d = ev["min_delta"]
            pen = bound_pen - 0.5 * min(m, 1.2) - 0.5 * d
            if m < 0.25:
                pen += 40.0 * (0.25 - m) ** 2 + 10.0 * (0.25 - m)
            return pen

        # Legacy Delta/Fold objective
        d = ev["min_delta"]
        f = ev["min_fold"] if not np.isnan(ev["min_fold"]) else 10.0
        pen = bound_pen - d
        if d < 0.425:
            pen += 40.0 * (0.425 - d) ** 2 + 6.0 * (0.425 - d)
        if f < 3.825:
            pen += 5.0 * (3.825 - f) ** 2 + 1.0 * (3.825 - f)
        return pen

    res = minimize(_obj, x0=np.asarray(theta_init, dtype=float), method="Nelder-Mead", options={"maxfev": maxfev})
    theta_best = np.clip(res.x, con_min, con_max)
    c0_best_m = _unpack_c0_m(theta_best)
    ev_best = _eval_geom_all_obs(kd_m, c0_best_m, obs_list)
    return theta_best, c0_best_m, ev_best


def run_refit_single_circuit(
    name: str,
    node_names: List[str],
    pkd_mat: np.ndarray,
    c0_uM_base: np.ndarray,
    obs_list: List[dict],
    sigma_kd: float,
    args,
    mc_seed: int,
    pip_seed: int,
    const_val: Optional[int] = None,
    config_name: Optional[str] = None,
) -> dict:
    n = len(node_names)
    c0_uM_base = np.asarray(c0_uM_base, dtype=np.float32)
    c0_base_m = c0_uM_base.astype(float) * 1e-6
    n_states = c0_base_m.shape[0]
    active_mask = (c0_uM_base > 0.0).astype(np.float32)

    kd_nom_m = 10.0 ** np.minimum(-np.asarray(pkd_mat, dtype=float), -2.0)
    ev_nom = _eval_geom_all_obs(kd_nom_m, c0_base_m, obs_list)
    is_const_circuit = (const_val is not None) or ev_nom["is_const"]

    kd_m_batch, A_uM_batch = generate_mc_batches(pkd_mat, n_mc=args.n_mc, sigma_kd=sigma_kd, seed=mc_seed)
    rng_pip = np.random.default_rng(pip_seed)

    # Constant gates: no contrasting True/False states -> keep fixed/saturated Q and eval signal retention
    if is_const_circuit:
        c0_refit_m = c0_base_m.copy()
        if const_val == 0 and "Q1" in node_names:
            c0_refit_m[:, node_names.index("Q1")] = float(args.con_max) * 1e-6

        cur_pip = 1 if args.n_pip > 1 else args.n_pip
        st_ex, st_pip, rf_ex, rf_pip = [], [], [], []
        for k in range(args.n_mc):
            kd_k = kd_m_batch[k]
            ev_s = _eval_geom_all_obs(kd_k, c0_base_m, obs_list)
            ev_r = _eval_geom_all_obs(kd_k, c0_refit_m, obs_list)
            st_ex.append(ev_s["pass_mm"])
            rf_ex.append(ev_r["pass_mm"])
            for _ in range(cur_pip):
                mult = (
                    np.maximum(1.0 + rng_pip.normal(0.0, args.conc_std, size=c0_base_m.shape), 0.1)
                    if args.conc_std > 0.0
                    else np.ones_like(c0_base_m)
                )
                st_pip.append(_eval_geom_all_obs(kd_k, c0_base_m * mult, obs_list)["pass_mm"])
                rf_pip.append(_eval_geom_all_obs(kd_k, c0_refit_m * mult, obs_list)["pass_mm"])

        return {
            "Gate": name,
            "ConfigName": config_name or name,
            "is_const": True,
            "Nom_Pass_MM": ev_nom["pass_mm"],
            "Nom_Delta": ev_nom["min_delta"],
            "Nom_Fold": np.nan,
            "Static_exact": float(np.mean(st_ex)),
            "Static_GeomMM": float(np.mean(st_pip)),
            "Refit_exact": float(np.mean(rf_ex)),
            "Refit_GeomMM": float(np.mean(rf_pip)),
            "Refit_med_Delta": np.nan,
            "Refit_med_Fold": np.nan,
            "t_jax_s": 0.0,
            "t_eqtk_s": 0.0,
            "n_polished": 0,
        }

    # Nonconstant gates: determine tunable node concentrations
    nom_levels = np.array(
        [float(np.median(c0_uM_base[:, j][c0_uM_base[:, j] > 0.0])) if np.any(c0_uM_base[:, j] > 0.0) else 0.0 for j in range(n)],
        dtype=np.float32,
    )
    rep_nodes = {r for obs in obs_list for r in obs["obj"].ref_nodes}
    tunable_idx = [j for j in range(n) if nom_levels[j] > 0.0 and not (args.fix_reporter and j in rep_nodes)]
    n_tun = len(tunable_idx)
    if n_tun == 0:
        raise RuntimeError(f"No tunable nodes found for {name}")

    param_to_node = np.zeros((n, n_tun), dtype=np.float32)
    for k_i, j in enumerate(tunable_idx):
        param_to_node[j, k_i] = 1.0
    fixed_vec = np.array([0.0 if j in tunable_idx else nom_levels[j] for j in range(n)], dtype=np.float32)

    param_to_node_j = jnp.asarray(param_to_node)
    fixed_vec_j = jnp.asarray(fixed_vec)
    active_mask_j = jnp.asarray(active_mask)

    A_batch_j = jnp.asarray(A_uM_batch, dtype=jnp.float32)[:, None, None, :, :]
    obs_specs = []
    for obs in obs_list:
        t_arr = np.asarray(obs["targets"], dtype=int)
        obs_specs.append((
            obs["obj"].kind,
            obs["obj"].nodes,
            obs["obj"].ref_nodes,
            tuple(np.where(t_arr == 1)[0].tolist()),
            tuple(np.where(t_arr == 0)[0].tolist()),
        ))

    refit_obj = args.refit_objective

    def per_draw_loss(theta, A_b):
        levels = fixed_vec_j[None, None, :] + jnp.einsum("nj,ksj->ksn", param_to_node_j, theta)
        c0_states = active_mask_j[None, None, :, :] * levels[:, :, None, :]
        c_eq = eq_conc_damped(c0_states, A_b, it=args.eq_iters, damping=0.5)

        total_loss = 0.0
        for kind, nodes, ref_nodes, on_idx, off_idx in obs_specs:
            vals = eval_obs_jax(c_eq, c0_states, A_b, kind, nodes, ref_nodes)
            on_vals = vals[..., list(on_idx)]
            off_vals = vals[..., list(off_idx)]

            tau_lin = 0.04
            smin_on = -tau_lin * jax.scipy.special.logsumexp(-on_vals / tau_lin, axis=-1)
            smax_off = tau_lin * jax.scipy.special.logsumexp(off_vals / tau_lin, axis=-1)
            delta = smin_on - smax_off

            if refit_obj == "geom":
                log_v = jnp.log(jnp.maximum(vals, 1e-12))
                log_on = log_v[..., list(on_idx)]
                log_off = log_v[..., list(off_idx)]
                tau_log = 0.03
                slog_min = -tau_log * jax.scipy.special.logsumexp(-log_v / tau_log, axis=-1)
                slog_max = tau_log * jax.scipy.special.logsumexp(log_v / tau_log, axis=-1)
                slog_t = 0.5 * (slog_min + slog_max)
                slog_min_on = -tau_log * jax.scipy.special.logsumexp(-log_on / tau_log, axis=-1)
                slog_max_off = tau_log * jax.scipy.special.logsumexp(log_off / tau_log, axis=-1)
                m_true = slog_min_on - slog_t
                m_false = slog_t - slog_max_off
                m_worst = -tau_log * jax.scipy.special.logsumexp(
                    jnp.stack([-m_true, -m_false], axis=-1) / tau_log, axis=-1
                )
                fail_m = jnp.maximum(0.0, 0.35 - m_worst) ** 2
                fail_t = jnp.maximum(0.0, 0.35 - m_true) ** 2
                fail_f = jnp.maximum(0.0, 0.35 - m_false) ** 2
                loss_ks = (
                    -0.5 * jnp.minimum(m_worst, 1.5)
                    - 0.8 * delta
                    + 25.0 * fail_m
                    + 10.0 * (fail_t + fail_f)
                )
                total_loss = total_loss + jnp.sum(loss_ks)
            else:
                fold = jnp.min(on_vals, axis=-1) / jnp.maximum(jnp.max(off_vals, axis=-1), 0.005)
                fail_d = jnp.maximum(0.0, (0.425 + 0.06) - delta) ** 2
                fail_f = jnp.maximum(0.0, (3.825 + 0.4) - fold) ** 2
                total_loss = total_loss + jnp.sum(-delta + 25.0 * fail_d + 3.5 * fail_f)

        return total_loss

    t0 = time.time()
    rng_init = np.random.default_rng(mc_seed + 777)
    theta_init = np.empty((args.n_mc, args.n_starts, n_tun), dtype=np.float32)
    theta_init[:, 0, :] = np.clip(nom_levels[tunable_idx], args.con_min, args.con_max)[None, :]
    if args.n_starts > 1:
        log_lo, log_hi = np.log(max(args.con_min, 1e-4)), np.log(args.con_max)
        theta_init[:, 1:, :] = np.exp(
            rng_init.uniform(log_lo, log_hi, size=(args.n_mc, args.n_starts - 1, n_tun))
        ).astype(np.float32)

    adam_args = AdamArgs(
        seed=mc_seed,
        con_min=args.con_min,
        con_max=args.con_max,
        lr_init=args.lr_init,
        lr_final=args.lr_final,
        num_steps=args.steps,
    )
    theta_opt = np.asarray(
        optimize_batch_c0_ADAM(per_draw_loss, theta_init.shape, adam_args, (A_batch_j,), c0=jnp.asarray(theta_init))
    )
    t_jax = time.time() - t0

    # Exact EQTK selection + optional Nelder-Mead polish + paired Static vs Refit pipetting evaluation
    t1 = time.time()
    st_ex, st_pip = [], []
    rf_ex, rf_pip = [], []
    rf_deltas, rf_folds = [], []
    n_polished = 0

    for k in range(args.n_mc):
        kd_k = kd_m_batch[k]
        ev_st = _eval_geom_all_obs(kd_k, c0_base_m, obs_list)
        st_ex.append(ev_st["pass_mm"])

        best_sc = (-1, -99.0, -99.0)
        best_th = None
        best_c0_m = None
        best_ev = None

        for s in range(args.n_starts):
            th = theta_opt[k, s]
            lv = fixed_vec.astype(float) + param_to_node.astype(float) @ th.astype(float)
            c0_m = active_mask.astype(float) * lv[None, :] * 1e-6
            ev = _eval_geom_all_obs(kd_k, c0_m, obs_list)
            m = ev["min_margin"]
            d = ev["min_delta"]
            sc = (
                int(ev["pass_mm"]),
                min(m, 0.5) + 0.3 * d + 0.05 * m,
                d,
            )
            if sc > best_sc:
                best_sc = sc
                best_th = th
                best_c0_m = c0_m
                best_ev = ev

        if args.eqtk_polish and (
            (not best_ev["pass_mm"] and best_ev["min_margin"] >= -0.80)
            or (best_ev["pass_mm"] and best_ev["min_margin"] < 0.15)
        ):
            n_polished += 1
            th_p, c0_p, ev_p = _eqtk_polish_single(
                kd_k,
                best_th,
                fixed_vec.astype(float),
                param_to_node.astype(float),
                active_mask.astype(float),
                obs_list,
                args.con_min,
                args.con_max,
                refit_objective=refit_obj,
            )
            sc_p = (
                int(ev_p["pass_mm"]),
                min(ev_p["min_margin"], 0.5) + 0.3 * ev_p["min_delta"] + 0.05 * ev_p["min_margin"],
                ev_p["min_delta"],
            )
            if sc_p > best_sc:
                best_sc, best_th, best_c0_m, best_ev = sc_p, th_p, c0_p, ev_p

        rf_ex.append(best_ev["pass_mm"])
        rf_deltas.append(best_ev["min_delta"])
        if not np.isnan(best_ev["min_fold"]):
            rf_folds.append(best_ev["min_fold"])

        # Paired pipetting noise draws applied identically to Static and Refit
        for _ in range(args.n_pip):
            mult = (
                np.maximum(1.0 + rng_pip.normal(0.0, args.conc_std, size=(n_states, n)), 0.1)
                if args.conc_std > 0.0
                else np.ones((n_states, n))
            )
            st_pip.append(_eval_geom_all_obs(kd_k, c0_base_m * mult, obs_list)["pass_mm"])
            rf_pip.append(_eval_geom_all_obs(kd_k, best_c0_m * mult, obs_list)["pass_mm"])

    t_eqtk = time.time() - t1

    return {
        "Gate": name,
        "ConfigName": config_name or name,
        "is_const": False,
        "Nom_Pass_MM": ev_nom["pass_mm"],
        "Nom_Delta": ev_nom["min_delta"],
        "Nom_Fold": ev_nom["min_fold"],
        "Static_exact": float(np.mean(st_ex)),
        "Static_GeomMM": float(np.mean(st_pip)),
        "Refit_exact": float(np.mean(rf_ex)),
        "Refit_GeomMM": float(np.mean(rf_pip)),
        "Refit_med_Delta": float(np.median(rf_deltas)),
        "Refit_med_Fold": float(np.median(rf_folds)) if rf_folds else np.nan,
        "t_jax_s": t_jax,
        "t_eqtk_s": t_eqtk,
        "n_polished": n_polished,
    }


def evaluate_shared_16(shared_json: Path, calib_path: Path, sigma_kd: float, args) -> pd.DataFrame:
    with open(shared_json, "r") as f:
        data = json.load(f)
    model = ConsensusModel(calib_path)
    fixed_ios: Dict[str, str] = data["fixed_ios"]
    i1_pad = fixed_ios["I1"]
    default_prefix = i1_pad[: len(i1_pad) - len(i1_pad.lstrip("-"))]

    print(f"\n=== Running Refit-c0 MC on Shared 16 Gates (n_mc={args.n_mc}, n_pip={args.n_pip}, obj={args.refit_objective}) ===")
    rows = []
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
        c0_uM = (_make_4state_c0(gnodes, g["c0_nom_uM"]) * 1e6).astype(np.float32)

        s_idx = gnodes.index("S")
        obs = Observable(kind="free_frac", nodes=(s_idx,), ref_nodes=(s_idx,))
        const_val = 0 if gname == "CONST_0" else (1 if gname == "CONST_1" else None)

        r = run_refit_single_circuit(
            name=gname,
            node_names=gnodes,
            pkd_mat=pkd_sub,
            c0_uM_base=c0_uM,
            obs_list=[{"obj": obs, "targets": targets}],
            sigma_kd=sigma_kd,
            args=args,
            mc_seed=args.seed + 1700 + g_i,
            pip_seed=args.seed + 2104 + g_i,
            const_val=const_val,
            config_name=gname,
        )
        rows.append(r)
        print(
            f"  {gname:10s} | Static={r['Static_GeomMM']*100:5.1f}% -> "
            f"Refit={r['Refit_GeomMM']*100:5.1f}% (exact={r['Refit_exact']*100:5.1f}%) "
            f"[{r['t_jax_s']:.1f}s + {r['t_eqtk_s']:.1f}s, pol={r['n_polished']}]",
            flush=True,
        )
    return pd.DataFrame(rows)


def _discover_graph_jsons(graph_dir: Path, extra_jsons: Sequence[Path]) -> List[Path]:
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


def evaluate_graph_designs(json_paths: Sequence[Path], sigma_kd: float, args) -> pd.DataFrame:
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
        if args.design_id not in des_map:
            continue
        cname = parsed["name"]
        if (not args.include_retired) and (cname in RETIRED_GRAPH_NAMES):
            continue

        is_adam = p.name.endswith("_adam_full.json")
        entry = (cname, is_adam, p, parsed, des_map[args.design_id])
        if args.keep_pre_adam:
            selected.append(entry)
        else:
            prev = best_by_name.get(cname)
            if prev is None or (is_adam and not prev[1]):
                best_by_name[cname] = entry

    if not args.keep_pre_adam:
        selected = list(best_by_name.values())

    selected.sort(key=lambda item: (order_idx.get(item[0], len(order_idx)), item[0], item[1]))

    print(f"\n=== Running Refit-c0 MC on Individual / Alternative Topologies ({len(selected)} gates, n_mc={args.n_mc}, n_pip={args.n_pip}, obj={args.refit_objective}) ===")
    rows = []
    for cname, is_adam, p, parsed, des in selected:
        c0_uM = np.array(des["c0_uM"], dtype=np.float32)
        pkd_mat = np.array(des["pkd_matrix"], dtype=float)
        tag = " [ADAM]" if is_adam else ""

        r = run_refit_single_circuit(
            name=f"{cname} ({args.design_id}){tag}",
            node_names=parsed["node_names"],
            pkd_mat=pkd_mat,
            c0_uM_base=c0_uM,
            obs_list=parsed["observables"],
            sigma_kd=sigma_kd,
            args=args,
            mc_seed=args.seed,
            pip_seed=args.seed + 999,
            const_val=None,
            config_name=cname,
        )
        r["source_json"] = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
        rows.append(r)
        print(
            f"  {cname:20s} | Static={r['Static_GeomMM']*100:5.1f}% -> "
            f"Refit={r['Refit_GeomMM']*100:5.1f}% (exact={r['Refit_exact']*100:5.1f}%) "
            f"[{r['t_jax_s']:.1f}s + {r['t_eqtk_s']:.1f}s, pol={r['n_polished']}]",
            flush=True,
        )
    return pd.DataFrame(rows)


def _print_summary_table(title: str, df: pd.DataFrame, use_config_name: bool = False) -> None:
    print(f"\n=== {title} ===")
    col = "ConfigName" if (use_config_name and "ConfigName" in df.columns) else "Gate"
    hdr = f"{'Gate':22s} | {'Static':>7s} | {'Refit(+pip)':>11s} | {'Refit(exact)':>12s}"
    print(hdr)
    print("-" * len(hdr))
    for _, r in df.iterrows():
        star = "*" if r["is_const"] else ""
        flag = "!" if (not r["Nom_Pass_MM"]) else ""
        st_s = f"{r['Static_GeomMM']*100:5.1f}%{star}{flag}"
        rf_s = f"{r['Refit_GeomMM']*100:5.1f}%{star}"
        ex_s = f"{r['Refit_exact']*100:5.1f}%{star}"
        print(f"{str(r[col]):22s} | {st_s:>7s} | {rf_s:>11s} | {ex_s:>12s}")
    non_const = df[~df["is_const"]]
    print("-" * len(hdr))
    if len(df) != len(non_const):
        print(
            f"Mean (all {len(df):2d}):        "
            f"Static={df['Static_GeomMM'].mean()*100:5.1f}% -> Refit={df['Refit_GeomMM'].mean()*100:5.1f}% "
            f"(*const: <=0.20 / >=0.80)"
        )
    if len(non_const) > 0:
        print(
            f"Mean (non-const {len(non_const):2d}):  "
            f"Static={non_const['Static_GeomMM'].mean()*100:5.1f}% -> "
            f"Refit={non_const['Refit_GeomMM'].mean()*100:5.1f}% "
            f"(range {non_const['Refit_GeomMM'].min()*100:5.1f}%..{non_const['Refit_GeomMM'].max()*100:5.1f}%)"
        )


def main() -> None:
    p = argparse.ArgumentParser(
        description="Static vs Refit-c0 MC survival under per-realization Nikitin geometric mean."
    )
    p.add_argument("--suite", type=str, default="both", choices=["both", "shared16", "graph"])
    p.add_argument("--full-json", type=Path, default=None, help="Run a single *_full.json file instead of full suite.")
    p.add_argument("--shared-json", type=Path, default=ROOT / "results" / "shared_16gates" / "shared_ios_full.json")
    p.add_argument("--graph-dir", type=Path, default=ROOT / "results" / "graph_designs")
    p.add_argument("--extra-json", type=Path, nargs="*", default=[])
    p.add_argument("--include-retired", action="store_true")
    p.add_argument("--keep-pre-adam", action="store_true")
    p.add_argument("--design-id", type=str, default="D01")
    p.add_argument("--calib", type=Path, default=DEFAULT_CALIB_PATH)
    p.add_argument("--n-mc", type=int, default=200)
    p.add_argument("--n-starts", type=int, default=6)
    p.add_argument("--n-pip", type=int, default=10)
    p.add_argument("--steps", type=int, default=350)
    p.add_argument("--eq-iters", type=int, default=250)
    p.add_argument("--con-min", type=float, default=0.1)
    p.add_argument("--con-max", type=float, default=20.0)
    p.add_argument("--lr-init", type=float, default=0.25)
    p.add_argument("--lr-final", type=float, default=0.01)
    p.add_argument("--conc-std", type=float, default=0.015)
    p.add_argument("--sigma", type=float, default=None)
    p.add_argument("--fix-reporter", action="store_true", default=True)
    p.add_argument("--no-fix-reporter", dest="fix_reporter", action="store_false")
    p.add_argument("--eqtk-polish", action="store_true")
    p.add_argument(
        "--refit-objective",
        type=str,
        choices=["geom", "delta"],
        default="geom",
        help="Re-optimize c0 for Nikitin geometric-mean margin (default) or legacy Delta/Fold.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = p.parse_args()

    sigma_kd = _load_sigma(args.calib) if args.sigma is None else float(args.sigma)
    print(
        f"Settings: refit_objective={args.refit_objective}, sigma_pKd={sigma_kd:.3f}, "
        f"conc_std={args.conc_std:.3f}, n_mc={args.n_mc}, n_starts={args.n_starts}, "
        f"n_pip={args.n_pip}, bounds=[{args.con_min}, {args.con_max}] uM, fix_reporter={args.fix_reporter}"
    )

    if args.full_json is not None:
        df_one = evaluate_graph_designs([args.full_json], sigma_kd, args)
        _print_summary_table(f"Single Circuit ({args.full_json.name})", df_one, use_config_name=True)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite in ("both", "shared16"):
        if args.shared_json.exists():
            df_16 = evaluate_shared_16(args.shared_json, args.calib, sigma_kd, args)
            _print_summary_table(
                f"Shared 16 Gates (Refit-c0, n_mc={args.n_mc} x n_pip={args.n_pip})",
                df_16,
            )
            df_16.to_csv(args.out_dir / "geom_mean_refit_shared16.csv", index=False)
        else:
            print(f"Skipping shared16: not found at {args.shared_json}")

    if args.suite in ("both", "graph"):
        graph_jsons = _discover_graph_jsons(args.graph_dir, args.extra_json)
        if graph_jsons:
            df_g = evaluate_graph_designs(graph_jsons, sigma_kd, args)
            _print_summary_table(
                f"Individual / Alternative Topologies (Refit-c0, n_mc={args.n_mc} x n_pip={args.n_pip})",
                df_g,
                use_config_name=True,
            )
            df_g.to_csv(args.out_dir / "geom_mean_refit_alt_topologies.csv", index=False)

            df_c11 = df_g[df_g["ConfigName"].isin(COMPACT_11_NAMES)].copy()
            if not df_c11.empty:
                _print_summary_table(
                    f"Compact {len(df_c11)} Topologies (Fig. S1, Refit-c0)",
                    df_c11,
                    use_config_name=True,
                )
                df_c11.to_csv(args.out_dir / "geom_mean_refit_compact11.csv", index=False)
        else:
            print(f"No truth_table *_full.json found under {args.graph_dir}")


if __name__ == "__main__":
    main()
