"""Evaluate adaptive (per-MC-draw re-optimized) c0 robustness verified with exact EQTK."""

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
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
from src.circuit_eq import evaluate_truth_table
from src.consensus import DEFAULT_CALIB_PATH
from src.graph_design import _parse_config


def _eval_c0_all_obs(kd_m, c0_m, observables):
    deltas, folds = [], []
    for obs in observables:
        tt = evaluate_truth_table(kd_m, c0_m, obs["obj"], obs["targets"])
        deltas.append(float(tt["Delta"]))
        folds.append(float(tt["Fold"]))
    return min(deltas), min(folds)


def _eqtk_polish_single(kd_m, theta_init, fixed_vec, param_to_node, active_mask, observables, con_min, con_max, min_d_ovr=None, min_f_ovr=None, maxfev=160):
    n = fixed_vec.shape[0]

    def _unpack_c0_m(theta_vec):
        theta_c = np.clip(theta_vec, con_min, con_max)
        levels = fixed_vec.copy()
        levels += param_to_node @ theta_c
        return active_mask * levels[None, :] * 1e-6

    def _obj(theta_vec):
        theta_c = np.clip(theta_vec, con_min, con_max)
        bound_pen = 50.0 * float(np.sum((theta_vec - theta_c) ** 2))
        c0_m = _unpack_c0_m(theta_c)
        pen = bound_pen
        for obs in observables:
            tt = evaluate_truth_table(kd_m, c0_m, obs["obj"], obs["targets"])
            min_d = float(min_d_ovr) if min_d_ovr is not None else obs["min_delta"] * 0.85
            min_f = float(min_f_ovr) if min_f_ovr is not None else obs["min_fold"] * 0.85
            if tt["Delta"] < min_d:
                pen += 40.0 * (min_d - tt["Delta"]) ** 2 + 6.0 * (min_d - tt["Delta"])
            if tt["Fold"] < min_f:
                pen += 5.0 * (min_f - tt["Fold"]) ** 2 + 1.0 * (min_f - tt["Fold"])
            pen -= tt["Delta"]
        return pen

    res = minimize(_obj, x0=np.asarray(theta_init, dtype=float), method="Nelder-Mead", options={"maxfev": maxfev})
    theta_best = np.clip(res.x, con_min, con_max)
    c0_best_m = _unpack_c0_m(theta_best)
    d_best, f_best = _eval_c0_all_obs(kd_m, c0_best_m, observables)
    return theta_best, c0_best_m, d_best, f_best


def run_refit_mc(parsed, des, args):
    names = parsed["node_names"]
    n = len(names)
    c0_uM_base = np.array(des["c0_uM"], dtype=np.float32)
    c0_base_m = c0_uM_base.astype(float) * 1e-6
    pkd_mat = np.array(des["pkd_matrix"], dtype=float)
    active_mask = (c0_uM_base > 0.0).astype(np.float32)

    nom_levels = np.array(
        [float(np.median(c0_uM_base[:, j][c0_uM_base[:, j] > 0.0])) if np.any(c0_uM_base[:, j] > 0.0) else 0.0 for j in range(n)],
        dtype=np.float32,
    )
    rep_nodes = {r for obs in parsed["observables"] for r in obs["obj"].ref_nodes}
    tunable_idx = [j for j in range(n) if nom_levels[j] > 0.0 and not (args.fix_reporter and j in rep_nodes)]
    n_tun = len(tunable_idx)
    if n_tun == 0:
        raise RuntimeError("No tunable nodes found.")

    param_to_node = np.zeros((n, n_tun), dtype=np.float32)
    for k_i, j in enumerate(tunable_idx):
        param_to_node[j, k_i] = 1.0
    fixed_vec = np.array([0.0 if j in tunable_idx else nom_levels[j] for j in range(n)], dtype=np.float32)

    param_to_node_j = jnp.asarray(param_to_node)
    fixed_vec_j = jnp.asarray(fixed_vec)
    active_mask_j = jnp.asarray(active_mask)

    # 1. Paired MC pKd perturbations
    t0 = time.time()
    kd_m_batch, A_uM_batch = generate_mc_batches(pkd_mat, n_mc=args.n_mc, sigma_kd=args.sigma, seed=args.seed)
    A_batch_j = jnp.asarray(A_uM_batch, dtype=jnp.float32)[:, None, None, :, :]  # (n_mc, 1, 1, n, n)

    obs_specs = []
    for obs in parsed["observables"]:
        t_arr = np.asarray(obs["targets"], dtype=int)
        obs_specs.append((
            obs["obj"].kind,
            obs["obj"].nodes,
            obs["obj"].ref_nodes,
            tuple(np.where(t_arr == 1)[0].tolist()),
            tuple(np.where(t_arr == 0)[0].tolist()),
            float(args.min_delta) if args.min_delta is not None else float(obs["min_delta"] * 0.85),
            float(args.min_fold) if args.min_fold is not None else float(obs["min_fold"] * 0.85),
        ))

    min_d_strict = min(o[5] for o in obs_specs)
    min_f_strict = min(o[6] for o in obs_specs)

    def per_draw_loss(theta, A_b):
        # theta: (n_mc, n_starts, n_tun)
        levels = fixed_vec_j[None, None, :] + jnp.einsum("nj,ksj->ksn", param_to_node_j, theta)
        c0_states = active_mask_j[None, None, :, :] * levels[:, :, None, :]  # (n_mc, n_starts, n_states, n)
        c_eq = eq_conc_damped(c0_states, A_b, it=args.eq_iters, damping=0.5)

        total_loss = 0.0
        for kind, nodes, ref_nodes, on_idx, off_idx, min_d, min_f in obs_specs:
            vals = eval_obs_jax(c_eq, c0_states, A_b, kind, nodes, ref_nodes)
            on_vals = vals[..., list(on_idx)]
            off_vals = vals[..., list(off_idx)]

            tau = 0.04
            smin_on = -tau * jax.scipy.special.logsumexp(-on_vals / tau, axis=-1)
            smax_off = tau * jax.scipy.special.logsumexp(off_vals / tau, axis=-1)
            delta = smin_on - smax_off
            fold = jnp.min(on_vals, axis=-1) / jnp.maximum(jnp.max(off_vals, axis=-1), 0.005)

            fail_d = jnp.maximum(0.0, (min_d + 0.06) - delta) ** 2
            fail_f = jnp.maximum(0.0, (min_f + 0.4) - fold) ** 2
            # Sum (not mean) so gradient scale per (k, s) is independent of n_mc and n_starts
            total_loss = total_loss + jnp.sum(-delta + 25.0 * fail_d + 3.5 * fail_f)
        return total_loss

    # Multi-start init: start 0 = nominal levels, starts 1..n_starts-1 = log-uniform in [con_min, con_max]
    rng = np.random.default_rng(args.seed + 777)
    theta_init = np.empty((args.n_mc, args.n_starts, n_tun), dtype=np.float32)
    theta_init[:, 0, :] = np.clip(nom_levels[tunable_idx], args.con_min, args.con_max)[None, :]
    if args.n_starts > 1:
        log_lo, log_hi = np.log(max(args.con_min, 1e-4)), np.log(args.con_max)
        theta_init[:, 1:, :] = np.exp(
            rng.uniform(log_lo, log_hi, size=(args.n_mc, args.n_starts - 1, n_tun))
        ).astype(np.float32)

    adam_args = AdamArgs(
        seed=args.seed,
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

    # 2. Exact EQTK verification + paired Static-c0 vs Refit-c0 (+ pipetting noise)
    t1 = time.time()
    rng_pip = np.random.default_rng(args.seed + 999)
    static_d, static_f = np.empty(args.n_mc), np.empty(args.n_mc)
    static_pip_d, static_pip_f = [], []
    refit_d, refit_f = np.empty(args.n_mc), np.empty(args.n_mc)
    refit_pip_d, refit_pip_f = [], []
    refit_pip_per_draw_rate = np.empty(args.n_mc)
    best_levels_all = np.empty((args.n_mc, n), dtype=float)
    n_polished = 0

    for k in range(args.n_mc):
        kd_k = kd_m_batch[k]

        # Static-c0 exact + pipetting
        sd, sf = _eval_c0_all_obs(kd_k, c0_base_m, parsed["observables"])
        static_d[k], static_f[k] = sd, sf
        for _ in range(args.n_pip):
            mult = np.maximum(1.0 + rng_pip.normal(0.0, args.conc_std, size=c0_base_m.shape), 0.1) if args.conc_std > 0 else 1.0
            dp, fp = _eval_c0_all_obs(kd_k, c0_base_m * mult, parsed["observables"])
            static_pip_d.append(dp)
            static_pip_f.append(fp)

        # Pick best start on exact EQTK
        best_score = (-1, -99.0, -99.0)
        best_theta = None
        best_c0_m = None
        best_df = (-99.0, 0.0)
        for s in range(args.n_starts):
            th = theta_opt[k, s]
            lv = fixed_vec.astype(float).copy()
            lv += param_to_node.astype(float) @ th.astype(float)
            c0_m = active_mask.astype(float) * lv[None, :] * 1e-6
            d_val, f_val = _eval_c0_all_obs(kd_k, c0_m, parsed["observables"])
            passed = int((d_val >= min_d_strict) and (f_val >= min_f_strict))
            sc_tuple = (passed, d_val + 0.02 * min(f_val, min_f_strict + 2.0), f_val)
            if sc_tuple > best_score:
                best_score = sc_tuple
                best_theta = th
                best_c0_m = c0_m
                best_df = (d_val, f_val)

        if args.eqtk_polish and (best_score[0] == 0 and best_df[0] >= min_d_strict - 0.12):
            n_polished += 1
            th_p, c0_p, d_p, f_p = _eqtk_polish_single(
                kd_k, best_theta, fixed_vec.astype(float), param_to_node.astype(float),
                active_mask.astype(float), parsed["observables"], args.con_min, args.con_max,
                min_d_ovr=args.min_delta, min_f_ovr=args.min_fold,
            )
            passed_p = int((d_p >= min_d_strict) and (f_p >= min_f_strict))
            if (passed_p, d_p) > (best_score[0], best_df[0]):
                best_theta, best_c0_m, best_df = th_p, c0_p, (d_p, f_p)

        lv_best = fixed_vec.astype(float).copy()
        lv_best += param_to_node.astype(float) @ best_theta.astype(float)
        best_levels_all[k] = lv_best
        refit_d[k], refit_f[k] = best_df

        draw_passes = 0
        for _ in range(args.n_pip):
            mult = np.maximum(1.0 + rng_pip.normal(0.0, args.conc_std, size=best_c0_m.shape), 0.1) if args.conc_std > 0 else 1.0
            dp, fp = _eval_c0_all_obs(kd_k, best_c0_m * mult, parsed["observables"])
            refit_pip_d.append(dp)
            refit_pip_f.append(fp)
            if dp >= min_d_strict and fp >= min_f_strict:
                draw_passes += 1
        refit_pip_per_draw_rate[k] = draw_passes / float(args.n_pip)

    t_eqtk = time.time() - t1
    static_pip_d = np.array(static_pip_d)
    static_pip_f = np.array(static_pip_f)
    refit_pip_d = np.array(refit_pip_d)
    refit_pip_f = np.array(refit_pip_f)

    print(f"\n=== Paired MC Survival: {parsed['name']} ({des['design_id']}) ===")
    print(f"n_mc={args.n_mc}, n_starts={args.n_starts}, n_pip={args.n_pip}, sigma_pKd={args.sigma:.3f}, conc_std={args.conc_std:.3f}, bounds=[{args.con_min}, {args.con_max}] uM, fix_reporter={args.fix_reporter}")
    print(f"Timing: JAX ADAM={t_jax:.1f}s | EQTK verify={t_eqtk:.1f}s (polished={n_polished})")

    def _report_thresh(label, d_thr, f_thr):
        p_st = np.mean((static_d >= d_thr) & (static_f >= f_thr)) * 100.0
        p_st_pip = np.mean((static_pip_d >= d_thr) & (static_pip_f >= f_thr)) * 100.0
        p_rf = np.mean((refit_d >= d_thr) & (refit_f >= f_thr)) * 100.0
        p_rf_pip = np.mean((refit_pip_d >= d_thr) & (refit_pip_f >= f_thr)) * 100.0
        print(f"\n[{label}: Delta>={d_thr:.3f}, Fold>={f_thr:.2f}x]")
        print(f"  Static-c0 (exact)       : Pass={p_st:5.1f}% | med_Delta={np.median(static_d):.3f} | p10={np.percentile(static_d, 10):.3f} | med_Fold={np.median(static_f):.1f}x")
        print(f"  Static-c0 (+pipetting)  : Pass={p_st_pip:5.1f}% | med_Delta={np.median(static_pip_d):.3f} | p10={np.percentile(static_pip_d, 10):.3f} | med_Fold={np.median(static_pip_f):.1f}x")
        print(f"  Refit-c0  (exact)       : Pass={p_rf:5.1f}% | med_Delta={np.median(refit_d):.3f} | p10={np.percentile(refit_d, 10):.3f} | med_Fold={np.median(refit_f):.1f}x")
        print(f"  Refit-c0  (+pipetting)  : Pass={p_rf_pip:5.1f}% | med_Delta={np.median(refit_pip_d):.3f} | p10={np.percentile(refit_pip_d, 10):.3f} | med_Fold={np.median(refit_pip_f):.1f}x")

    lbl_thr = "Unified threshold" if (args.min_delta is not None or args.min_fold is not None) else "Config threshold"
    _report_thresh(lbl_thr, min_d_strict, min_f_strict)

    pass_mask = (refit_d >= min_d_strict) & (refit_f >= min_f_strict)
    if np.any(pass_mask):
        print("\nMedian tuned concentrations among PASSING Refit-c0 draws (uM):")
        for j, nm in enumerate(names):
            vals_j = best_levels_all[pass_mask, j]
            print(f"  {nm:4s}: nom={nom_levels[j]:5.2f} -> med={np.median(vals_j):5.2f} [p10={np.percentile(vals_j, 10):5.2f}, p90={np.percentile(vals_j, 90):5.2f}]")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--full-json", type=Path, required=True)
    p.add_argument("--design-id", type=str, default="D01")
    p.add_argument("--calib", type=Path, default=DEFAULT_CALIB_PATH)
    p.add_argument("--n-mc", type=int, default=200)
    p.add_argument("--n-starts", type=int, default=6)
    p.add_argument("--n-pip", type=int, default=10, help="Pipetting noise samples per MC draw.")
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
    p.add_argument("--eqtk-polish", action="store_true", help="Nelder-Mead EQTK polish on near-threshold draws.")
    p.add_argument("--min-delta", type=float, default=None, help="Override config 0.85*min_delta threshold.")
    p.add_argument("--min-fold", type=float, default=None, help="Override config 0.85*min_fold threshold.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.sigma is None:
        with open(args.calib, "r") as f:
            args.sigma = float(json.load(f).get("loo_rmse", 0.643))

    with open(args.full_json, "r") as f:
        bundle = json.load(f)
    parsed = _parse_config(bundle["config"], allow_5mer=True)
    des = {d["design_id"]: d for d in bundle["designs"]}[args.design_id]
    run_refit_mc(parsed, des, args)


if __name__ == "__main__":
    main()
