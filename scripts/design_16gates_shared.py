"""Design and evaluate all 16 two-input Boolean gates sharing fixed (I1, I2, S)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.circuit_eq import Observable, evaluate_truth_table
from src.consensus import ConsensusModel, DEFAULT_CALIB_PATH
from src.graph_design import (
    _build_pair_matrix,
    _cached_slippage,
    _hinge_sq,
    run_graph_design,
)
from src.sequence_space import (
    PeptideSpec,
    build_sequence,
    generate_node_pool,
    mutate_spec,
)

# Canonical truth-table state order: [00, 10, 01, 11] for (I1, I2)
ALL_16_GATES = [
    {"name": "CONST_0",   "nodes": ["Q1", "S"],                     "targets": [0, 0, 0, 0], "const": 0},
    {"name": "AND",       "nodes": ["I1", "I2", "Q3", "Q4", "S"],   "targets": [0, 0, 0, 1]},
    {"name": "NIMPLY_I2", "nodes": ["I1", "I2", "M1", "Q3", "Q1", "S"], "targets": [0, 0, 1, 0]},
    {"name": "ID_I1",     "nodes": ["I1", "Q4", "S"],               "targets": [0, 1, 0, 1]},
    {"name": "NIMPLY_I1", "nodes": ["I1", "I2", "M2", "Q4", "Q1", "S"], "targets": [0, 1, 0, 0]},
    {"name": "ID_I2",     "nodes": ["I2", "Q3", "S"],               "targets": [0, 0, 1, 1]},
    {"name": "OR",        "nodes": ["I1", "I2", "Q2", "S"],         "targets": [0, 1, 1, 1]},
    {"name": "XOR",       "nodes": ["I1", "I2", "M1", "M2", "Q1", "Q2", "S"], "targets": [0, 1, 1, 0]},
    {"name": "XNOR",      "nodes": ["I1", "I2", "M3", "M4", "Q3", "Q4", "S"], "targets": [1, 0, 0, 1]},
    {"name": "NOR",       "nodes": ["I1", "I2", "M5", "Q1", "S"],   "targets": [1, 0, 0, 0]},
    {"name": "NOT_I2",    "nodes": ["I2", "M2", "Q1", "S"],         "targets": [1, 1, 0, 0]},
    {"name": "IMPLY_I1",  "nodes": ["I1", "I2", "M3", "Q3", "S"],   "targets": [1, 0, 1, 1]},
    {"name": "NOT_I1",    "nodes": ["I1", "M1", "Q1", "S"],         "targets": [1, 0, 1, 0]},
    {"name": "IMPLY_I2",  "nodes": ["I1", "I2", "M4", "Q4", "S"],   "targets": [1, 1, 0, 1]},
    {"name": "NAND",      "nodes": ["I1", "I2", "M1", "M2", "Q1", "S"], "targets": [1, 1, 1, 0]},
    {"name": "CONST_1",   "nodes": ["S"],                           "targets": [1, 1, 1, 1], "const": 1},
]

STAGE2_NAMES = ["I1", "I2", "M1", "M2", "Q1", "Q2", "S", "M3", "M4", "Q3", "Q4"]
STAGE3_NAMES = STAGE2_NAMES + ["M5"]

DEFAULT_CONC_uM = {
    "I1": 16.0, "I2": 16.0,
    "M1": 4.5, "M2": 4.5, "M3": 4.5, "M4": 4.5, "M5": 5.0,
    "Q1": 2.2, "Q2": 2.2, "Q3": 2.2, "Q4": 2.2,
    "S": 0.4,
}


def _make_states_uM(gate_nodes: Sequence[str], s_uM: float = 0.4) -> List[Dict[str, float]]:
    rows = []
    for i1_on, i2_on in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        row = {}
        for nm in gate_nodes:
            if nm == "I1":
                row[nm] = DEFAULT_CONC_uM["I1"] if i1_on else 0.0
            elif nm == "I2":
                row[nm] = DEFAULT_CONC_uM["I2"] if i2_on else 0.0
            elif nm == "S":
                row[nm] = s_uM
            else:
                row[nm] = DEFAULT_CONC_uM.get(nm, 2.2)
        rows.append(row)
    return rows


def _make_states_c0_m(gate_nodes: Sequence[str], s_uM: float = 0.4) -> np.ndarray:
    rows = _make_states_uM(gate_nodes, s_uM=s_uM)
    arr = np.zeros((4, len(gate_nodes)), dtype=float)
    for r, row in enumerate(rows):
        for c, nm in enumerate(gate_nodes):
            arr[r, c] = row[nm] * 1e-6
    return arr


def _make_xor_cfg(off_max: float = 4.6, homo_max: float = 4.4) -> dict:
    return {
        "name": "xor_7node_unconstrained",
        "mode": "truth_table",
        "nodes": [
            {"name": "I1", "charge_mode": "mixed", "lengths": ["4mer"], "allow_5mer_if_enabled": True},
            {"name": "I2", "charge_mode": "mixed", "lengths": ["4mer"], "allow_5mer_if_enabled": True},
            {"name": "M1", "charge_mode": "mixed", "lengths": ["4mer"], "allow_5mer_if_enabled": True},
            {"name": "M2", "charge_mode": "mixed", "lengths": ["4mer"], "allow_5mer_if_enabled": True},
            {"name": "Q1", "charge_mode": "mixed", "lengths": ["4mer"]},
            {"name": "Q2", "charge_mode": "mixed", "lengths": ["4mer"]},
            {"name": "S",  "charge_mode": "mixed", "lengths": ["4mer", "35mer", "3mer"]},
        ],
        "edges": [
            {"u": "I1", "v": "M1", "pkd_min": 8.5, "pkd_max": 12.0, "require_par": True, "require_shift0": True, "min_slippage": 5.0},
            {"u": "I2", "v": "M2", "pkd_min": 8.5, "pkd_max": 12.0, "require_par": True, "require_shift0": True, "min_slippage": 5.0},
            {"u": "M1", "v": "Q1", "pkd_min": 7.2, "pkd_max": 8.6,  "require_par": True, "require_shift0": True, "min_slippage": 5.0},
            {"u": "M2", "v": "Q1", "pkd_min": 7.2, "pkd_max": 8.6,  "require_par": True, "require_shift0": True, "min_slippage": 5.0},
            {"u": "I1", "v": "Q2", "pkd_min": 7.2, "pkd_max": 8.6,  "require_par": True, "require_shift0": True, "min_slippage": 5.0},
            {"u": "I2", "v": "Q2", "pkd_min": 7.2, "pkd_max": 8.6,  "require_par": True, "require_shift0": True, "min_slippage": 5.0},
            {"u": "Q1", "v": "S",  "pkd_min": 5.9, "pkd_max": 7.0,  "require_par": True, "require_shift0": False},
            {"u": "Q2", "v": "S",  "pkd_min": 5.9, "pkd_max": 7.0,  "require_par": True, "require_shift0": False},
        ],
        "hierarchies": [
            {"strong": ["I1", "M1"], "weak": ["M1", "Q1"], "min_dpkd": 1.4, "min_agree": 3},
            {"strong": ["I2", "M2"], "weak": ["M2", "Q1"], "min_dpkd": 1.4, "min_agree": 3},
            {"strong": ["M1", "Q1"], "weak": ["Q1", "S"],  "min_dpkd": 1.3, "min_agree": 3},
            {"strong": ["M2", "Q1"], "weak": ["Q1", "S"],  "min_dpkd": 1.3, "min_agree": 3},
            {"strong": ["I1", "Q2"], "weak": ["Q2", "S"],  "min_dpkd": 1.3, "min_agree": 3},
            {"strong": ["I2", "Q2"], "weak": ["Q2", "S"],  "min_dpkd": 1.3, "min_agree": 3},
        ],
        "off_target_max_pkd": off_max,
        "homodimer_max_pkd": homo_max,
        "states_uM": _make_states_uM(["I1", "I2", "M1", "M2", "Q1", "Q2", "S"]),
        "observables": [
            {"kind": "free_frac", "nodes": ["S"], "targets": [0, 1, 1, 0], "min_delta": 0.50, "min_fold": 4.5},
        ],
        "tunable_scaffolds": [
            {"node": "Q1", "min_uM": 1.0, "max_uM": 5.0},
            {"node": "Q2", "min_uM": 1.0, "max_uM": 5.0},
            {"node": "M1", "min_uM": 2.0, "max_uM": 8.0},
            {"node": "M2", "min_uM": 2.0, "max_uM": 8.0},
        ],
    }


# --- Stage 2: XNOR + mixed subsets (M3, M4, Q3, Q4) given fixed XOR (7 nodes) ---

_S2_IDX = {nm: i for i, nm in enumerate(STAGE2_NAMES)}
_S2_COOCCUR = set()
for _g in ALL_16_GATES:
    _gs = [_S2_IDX[nm] for nm in _g["nodes"] if nm in _S2_IDX]
    for _iu in _gs:
        for _iv in _gs:
            _S2_COOCCUR.add((min(_iu, _iv), max(_iu, _iv)))

_S2_EDGES = [
    ("I1", "M3", 8.5, 12.0, True,  True,  5.0),
    ("I2", "M4", 8.5, 12.0, True,  True,  5.0),
    ("M3", "Q3", 7.2, 8.6,  True,  True,  5.0),
    ("M4", "Q4", 7.2, 8.6,  True,  True,  5.0),
    ("I2", "Q3", 7.4, 10.8, True,  True,  5.0),
    ("I1", "Q4", 7.4, 10.8, True,  True,  5.0),
    ("Q3", "S",  6.0, 7.1,  True,  False, 0.0),
    ("Q4", "S",  6.0, 7.1,  True,  False, 0.0),
]
_S2_ALLOWED_SET = set()
for _u, _v, *_ in _S2_EDGES:
    _a, _b = _S2_IDX[_u], _S2_IDX[_v]
    _S2_ALLOWED_SET.add((min(_a, _b), max(_a, _b)))
# Keep XOR's intended edges exempt from Stage 2 off-target penalty
for _u, _v in [("I1", "M1"), ("I2", "M2"), ("M1", "Q1"), ("M2", "Q1"), ("I1", "Q2"), ("I2", "Q2"), ("Q1", "S"), ("Q2", "S")]:
    _a, _b = _S2_IDX[_u], _S2_IDX[_v]
    _S2_ALLOWED_SET.add((min(_a, _b), max(_a, _b)))

_S2_HIERS = [
    ("I1", "M3", "M3", "Q3", 1.3, 3),
    ("I2", "M4", "M4", "Q4", 1.3, 3),
    ("M3", "Q3", "Q3", "S",  1.3, 3),
    ("M4", "Q4", "Q4", "S",  1.3, 3),
    ("I2", "Q3", "Q3", "S",  1.4, 3),
    ("I1", "Q4", "Q4", "S",  1.4, 3),
]

_S2_SUBGATES = [
    ("XNOR",      ["I1", "I2", "M3", "M4", "Q3", "Q4", "S"], [1, 0, 0, 1], 3.5),
    ("AND",       ["I1", "I2", "Q3", "Q4", "S"],             [0, 0, 0, 1], 0.5),
    ("IMPLY_I1",  ["I1", "I2", "M3", "Q3", "S"],             [1, 0, 1, 1], 0.4),
    ("IMPLY_I2",  ["I1", "I2", "M4", "Q4", "S"],             [1, 1, 0, 1], 0.4),
    ("NIMPLY_I1", ["I1", "I2", "M2", "Q4", "Q1", "S"],       [0, 1, 0, 0], 0.8),
    ("NIMPLY_I2", ["I1", "I2", "M1", "Q3", "Q1", "S"],       [0, 0, 1, 0], 0.8),
]
_S2_SUBGATE_PRECOMP = []
for _gname, _gnodes, _gtgt, _gw in _S2_SUBGATES:
    _gidx = np.array([_S2_IDX[nm] for nm in _gnodes], dtype=int)
    _s_loc = _gnodes.index("S")
    _obs = Observable(kind="free_frac", nodes=(_s_loc,), ref_nodes=(_s_loc,))
    _c0_m = _make_states_c0_m(_gnodes, s_uM=0.4)
    _S2_SUBGATE_PRECOMP.append((_gname, _gidx, _obs, _c0_m, _gtgt, _gw))


def _score_stage2(
    mat: List[List[dict]],
    model: ConsensusModel,
    pads: Sequence[str],
    slip_cache: Dict[Tuple[str, str], Tuple[float, str]],
    off_max: float,
    homo_max: float,
) -> Tuple[float, dict]:
    g_loss = 0.0
    for u_nm, v_nm, p_min, p_max, req_par, req_sh0, min_sl in _S2_EDGES:
        u, v = _S2_IDX[u_nm], _S2_IDX[v_nm]
        sc = mat[u][v]
        pkd = sc["pKd"]
        g_loss += _hinge_sq(p_min - pkd, 30.0, 6.0) + _hinge_sq(pkd - p_max, 30.0, 6.0)
        if req_par and sc.get("iCipa_best_orient", "PAR") != "PAR":
            g_loss += 60.0
        if req_sh0 and sc.get("iCipa_best_shift", 0) != 0:
            g_loss += 45.0
        if min_sl > 0.0:
            sl, _ = _cached_slippage(model, pads[u], pads[v], slip_cache)
            g_loss += _hinge_sq(min_sl - sl, 0.5, 1.5)

    for su, sv, wu, wv, min_d, min_ag in _S2_HIERS:
        sc_s = mat[_S2_IDX[su]][_S2_IDX[sv]]
        sc_w = mat[_S2_IDX[wu]][_S2_IDX[wv]]
        dp = sc_s["pKd"] - sc_w["pKd"]
        g_loss += _hinge_sq(min_d - dp, 25.0, 5.0)
        ag = sum(sc_s[m] > sc_w[m] for m in model.models)
        if ag < min_ag:
            g_loss += 8.0 * float(min_ag - ag)

    worst_off, worst_homo = -99.0, -99.0
    for i in range(7, 11):  # Only pairs touching M3, M4, Q3, Q4
        for j in range(11):
            a, b = min(i, j), max(i, j)
            if (a, b) in _S2_ALLOWED_SET or (a, b) not in _S2_COOCCUR:
                continue
            pkd = mat[a][b]["pKd"]
            if a == b:
                worst_homo = max(worst_homo, pkd)
                g_loss += _hinge_sq(pkd - homo_max, 28.0, 6.0)
            else:
                worst_off = max(worst_off, pkd)
                g_loss += _hinge_sq(pkd - off_max, 28.0, 6.0)

    # EQTK joint evaluation of XNOR + downstream/mixed gates
    log10_kd = np.array([[mat[i][j]["log10_kd"] for j in range(11)] for i in range(11)], dtype=float)
    kd_m = 10.0 ** np.minimum(log10_kd, -2.0)

    c_loss = 0.0
    sub_deltas = {}
    for gname, gidx, obs_obj, c0_m, tgt, w in _S2_SUBGATE_PRECOMP:
        kd_sub = kd_m[np.ix_(gidx, gidx)]
        tt = evaluate_truth_table(kd_sub, c0_m, obs_obj, tgt)
        sub_deltas[gname] = float(tt["Delta"])
        c_loss += w * (
            _hinge_sq(0.48 - tt["Delta"], 80.0, 15.0)
            + _hinge_sq(4.0 - tt["Fold"], 3.5, 0.8)
            - 10.0 * tt["Delta"]
        )

    tot = float(g_loss + c_loss)
    return tot, {
        "total_loss": tot,
        "graph_loss": float(g_loss),
        "circuit_loss": float(c_loss),
        "worst_off_xnor": float(worst_off),
        "worst_homo_xnor": float(worst_homo),
        **{f"Delta_{k}": v for k, v in sub_deltas.items()},
    }


def _stage2_xnor_worker(args_tuple):
    (
        xor_pads,
        calib_path_str,
        pools_mut,
        mut_lens,
        off_max,
        homo_max,
        w_seed,
        n_restarts,
        n_steps,
    ) = args_tuple

    rng = np.random.default_rng(w_seed)
    model = ConsensusModel(Path(calib_path_str))
    slip_cache: Dict[Tuple[str, str], Tuple[float, str]] = {}
    t_start, t_end = 8.0, 0.15

    fixed_raws = {p.lstrip("-") for p in xor_pads}
    hof: Dict[Tuple[str, ...], Tuple[float, Tuple[str, ...], dict]] = {}

    for _ in range(n_restarts):
        specs: List[Optional[PeptideSpec]] = [None] * 11
        pads = list(xor_pads) + [""] * 4
        raws = [p.lstrip("-") for p in xor_pads] + [""] * 4
        used = set(fixed_raws)

        for m_i in range(4):
            idx = 7 + m_i
            pool = pools_mut[m_i]
            for _t in range(40):
                sp = pool[int(rng.integers(0, len(pool)))]
                p_i, r_i = build_sequence(sp)
                if r_i not in used or _t == 39:
                    specs[idx] = sp
                    pads[idx] = p_i
                    raws[idx] = r_i
                    used.add(r_i)
                    break

        cur_mat = _build_pair_matrix(model, pads)
        cur_loss, cur_m = _score_stage2(cur_mat, model, pads, slip_cache, off_max, homo_max)
        key = tuple(pads)
        hof[key] = (cur_loss, key, cur_m)

        for step in range(n_steps):
            frac = step / max(n_steps - 1, 1)
            temp = t_start * ((t_end / t_start) ** frac)
            m_i = int(rng.integers(0, 4))
            k = 7 + m_i
            pool_k = pools_mut[m_i]
            if rng.random() < 0.30 and pool_k:
                cand_sp = pool_k[int(rng.integers(0, len(pool_k)))]
            else:
                cand_sp = mutate_spec(specs[k], mut_lens[m_i], "mixed", rng)

            cand_pad, cand_raw = build_sequence(cand_sp)
            if cand_raw == raws[k] or any(cand_raw == raws[j] for j in range(11) if j != k):
                continue

            row_k = [
                model.predict_pair(cand_pad, cand_pad) if j == k else model.predict_pair(cand_pad, pads[j])
                for j in range(11)
            ]
            new_mat = [r[:] for r in cur_mat]
            for j in range(11):
                new_mat[k][j] = row_k[j]
                new_mat[j][k] = row_k[j]

            cand_pads = pads[:]
            cand_pads[k] = cand_pad
            new_loss, new_m = _score_stage2(new_mat, model, cand_pads, slip_cache, off_max, homo_max)
            delta = new_loss - cur_loss
            if delta <= 0.0 or rng.random() < math.exp(-delta / max(temp, 1e-6)):
                specs[k] = cand_sp
                pads[k] = cand_pad
                raws[k] = cand_raw
                cur_mat = new_mat
                cur_loss = new_loss
                cur_m = new_m
                ck = tuple(pads)
                if ck not in hof or new_loss < hof[ck][0]:
                    hof[ck] = (new_loss, ck, new_m)

        if len(hof) > 120:
            hof = {it[1]: it for it in sorted(hof.values(), key=lambda x: x[0])[:60]}

    return sorted(hof.values(), key=lambda x: x[0])[:20]


# --- Stage 3: Exhaustive pool scan + local polish for M5 (NOR) ---

def _score_m5(
    m5_pad: str,
    fixed_11_pads: Sequence[str],
    q1_s_log10_kd: float,
    model: ConsensusModel,
    slip_cache: Dict[Tuple[str, str], Tuple[float, str]],
    off_max: float,
    homo_max: float,
) -> Tuple[float, dict]:
    # fixed_11 order: I1(0), I2(1), M1(2), M2(3), Q1(4), Q2(5), S(6), M3(7), M4(8), Q3(9), Q4(10)
    sc_i1 = model.predict_pair(m5_pad, fixed_11_pads[0])
    sc_i2 = model.predict_pair(m5_pad, fixed_11_pads[1])
    sc_q1 = model.predict_pair(m5_pad, fixed_11_pads[4])
    sc_homo = model.predict_pair(m5_pad, m5_pad)

    g_loss = 0.0
    for sc, p_min, p_max, pad_other in [
        (sc_i1, 8.5, 12.0, fixed_11_pads[0]),
        (sc_i2, 8.5, 12.0, fixed_11_pads[1]),
        (sc_q1, 7.2, 8.8,  fixed_11_pads[4]),
    ]:
        g_loss += _hinge_sq(p_min - sc["pKd"], 30.0, 6.0) + _hinge_sq(sc["pKd"] - p_max, 30.0, 6.0)
        if sc.get("iCipa_best_orient", "PAR") != "PAR":
            g_loss += 60.0
        if sc.get("iCipa_best_shift", 0) != 0:
            g_loss += 45.0
        sl, _ = _cached_slippage(model, m5_pad, pad_other, slip_cache)
        g_loss += _hinge_sq(5.0 - sl, 0.5, 1.5)

    pkd_q1_s = -q1_s_log10_kd
    g_loss += _hinge_sq(1.2 - (sc_i1["pKd"] - sc_q1["pKd"]), 25.0, 5.0)
    g_loss += _hinge_sq(1.2 - (sc_i2["pKd"] - sc_q1["pKd"]), 25.0, 5.0)
    g_loss += _hinge_sq(1.2 - (sc_q1["pKd"] - pkd_q1_s), 25.0, 5.0)

    worst_off = -99.0
    off_idxs = [6]
    row_12_sc = [sc_i1, sc_i2, None, None, sc_q1]
    sc_map = {0: sc_i1, 1: sc_i2, 4: sc_q1}
    for idx in off_idxs:
        sc = model.predict_pair(m5_pad, fixed_11_pads[idx])
        sc_map[idx] = sc
        worst_off = max(worst_off, sc["pKd"])
        g_loss += _hinge_sq(sc["pKd"] - off_max, 28.0, 6.0)
    g_loss += _hinge_sq(sc_homo["pKd"] - homo_max, 28.0, 6.0)

    # EQTK NOR check on [I1(0), I2(1), M5(2), Q1(3), S(4)]
    nor_pads = [fixed_11_pads[0], fixed_11_pads[1], m5_pad, fixed_11_pads[4], fixed_11_pads[6]]
    log10_nor = np.zeros((5, 5), dtype=float)
    for a in range(5):
        for b in range(a, 5):
            sc_ab = model.predict_pair(nor_pads[a], nor_pads[b])
            log10_nor[a, b] = log10_nor[b, a] = sc_ab["log10_kd"]
    kd_nor = 10.0 ** np.minimum(log10_nor, -2.0)
    c0_nor = _make_states_c0_m(["I1", "I2", "M5", "Q1", "S"], s_uM=0.4)
    tt_nor = evaluate_truth_table(kd_nor, c0_nor, Observable(kind="free_frac", nodes=(4,), ref_nodes=(4,)), [1, 0, 0, 0])
    c_loss = (
        _hinge_sq(0.50 - tt_nor["Delta"], 90.0, 18.0)
        + _hinge_sq(4.5 - tt_nor["Fold"], 4.0, 1.0)
        - 12.0 * tt_nor["Delta"]
    )
    tot = float(g_loss + c_loss)
    return tot, {
        "total_loss": tot,
        "Delta_NOR": float(tt_nor["Delta"]),
        "Fold_NOR": float(tt_nor["Fold"]),
        "worst_off_M5": float(worst_off),
        "homo_M5": float(sc_homo["pKd"]),
    }


def _find_best_m5(
    fixed_11_pads: Sequence[str],
    model: ConsensusModel,
    m5_pool: Sequence[PeptideSpec],
    m5_lens: Sequence[str],
    off_max: float,
    homo_max: float,
    seed: int = 42,
) -> Tuple[str, float, dict]:
    slip_cache: Dict[Tuple[str, str], Tuple[float, str]] = {}
    fixed_raws = {p.lstrip("-") for p in fixed_11_pads}
    q1_s_log10 = model.predict_pair(fixed_11_pads[4], fixed_11_pads[6])["log10_kd"]

    scored = []
    for sp in m5_pool:
        pad, raw = build_sequence(sp)
        if raw in fixed_raws:
            continue
        loss, info = _score_m5(pad, fixed_11_pads, q1_s_log10, model, slip_cache, off_max, homo_max)
        scored.append((loss, sp, pad, info))

    scored.sort(key=lambda x: x[0])
    rng = np.random.default_rng(seed)
    best_loss, best_sp, best_pad, best_info = scored[0]

    # Local SA polish from top 12 pool hits
    for _, sp0, pad0, info0 in scored[:12]:
        cur_sp, cur_pad, cur_loss = sp0, pad0, _
        for step in range(300):
            temp = 3.0 * ((0.1 / 3.0) ** (step / 299.0))
            cand_sp = mutate_spec(cur_sp, m5_lens, "mixed", rng)
            cand_pad, cand_raw = build_sequence(cand_sp)
            if cand_raw in fixed_raws:
                continue
            nl, ni = _score_m5(cand_pad, fixed_11_pads, q1_s_log10, model, slip_cache, off_max, homo_max)
            d = nl - cur_loss
            if d <= 0.0 or rng.random() < math.exp(-d / max(temp, 1e-6)):
                cur_sp, cur_pad, cur_loss = cand_sp, cand_pad, nl
                if nl < best_loss:
                    best_loss, best_sp, best_pad, best_info = nl, cand_sp, cand_pad, ni

    return best_pad, best_loss, best_info


# --- Stage 4: Tune c0 + paired Static-c0 & Refit-c0 MC on all 16 gates ---

def _evaluate_gate_suite(
    gate_spec: dict,
    pkd_sub: np.ndarray,
    args,
    sigma_kd: float,
    seed: int,
) -> dict:
    # Lazy JAX import so SA worker spawns stay lightweight
    import jax
    import jax.numpy as jnp
    from scripts.check_eqconc_and_adam import (
        AdamArgs,
        eq_conc_damped,
        eval_obs_jax,
        generate_mc_batches,
        optimize_batch_c0_ADAM,
        pkd_to_A_uM,
    )

    gnodes = gate_spec["nodes"]
    n_g = len(gnodes)
    s_idx = gnodes.index("S")
    obs_obj = Observable(kind="free_frac", nodes=(s_idx,), ref_nodes=(s_idx,))
    targets = np.asarray(gate_spec["targets"], dtype=int)
    c0_base_uM = (_make_states_c0_m(gnodes, s_uM=args.s_uM) * 1e6).astype(np.float32)

    is_const = "const" in gate_spec
    if is_const:
        const_val = gate_spec["const"]
        c0_opt_uM = c0_base_uM.copy()
        if const_val == 0:
            c0_opt_uM[:, gnodes.index("Q1")] = float(args.con_max)
        c0_opt_m = c0_opt_uM.astype(float) * 1e-6

        kd_nom_m = 10.0 ** np.minimum(-pkd_sub, -2.0)
        vals_nom = obs_obj.evaluate(
            __import__("src.circuit_eq", fromlist=["solve_general_equilibrium"]).solve_general_equilibrium(c0_opt_m, kd_nom_m),
            c0_opt_m, n_g,
        )
        kd_mc, _ = generate_mc_batches(pkd_sub, n_mc=args.n_mc, sigma_kd=sigma_kd, seed=seed)
        rng_p = np.random.default_rng(seed + 555)
        st_pass, rf_pass = [], []
        from src.circuit_eq import solve_general_equilibrium
        for k in range(args.n_mc):
            mult = np.maximum(1.0 + rng_p.normal(0.0, args.conc_std, size=c0_opt_m.shape), 0.1)
            eq_k = solve_general_equilibrium(c0_opt_m * mult, kd_mc[k])
            v_k = obs_obj.evaluate(eq_k, c0_opt_m * mult, n_g)
            ok = (np.max(v_k) <= 0.20) if const_val == 0 else (np.min(v_k) >= 0.80)
            st_pass.append(ok)
            rf_pass.append(ok)

        return {
            "Gate": gate_spec["name"],
            "Nodes": ",".join(gnodes),
            "Targets": "".join(str(x) for x in targets),
            "Nom_Delta": float(1.0 - np.max(vals_nom)) if const_val == 0 else float(np.min(vals_nom)),
            "Nom_Fold": np.nan,
            "Nom_min_ON": float(np.min(vals_nom)) if const_val == 1 else np.nan,
            "Nom_max_OFF": float(np.max(vals_nom)) if const_val == 0 else np.nan,
            "Static_MC": float(np.mean(st_pass)),
            "Refit_MC": float(np.mean(rf_pass)),
            "Refit_med_Delta": np.nan,
            "c0_nom_uM": {gnodes[j]: float(np.max(c0_opt_uM[:, j])) for j in range(n_g)},
            "vals_nom": vals_nom.tolist(),
        }

    # Non-constant gate:
    active_mask = (c0_base_uM > 0.0).astype(np.float32)
    nom_levels = np.array(
        [float(np.median(c0_base_uM[:, j][c0_base_uM[:, j] > 0.0])) for j in range(n_g)],
        dtype=np.float32,
    )
    tunable_idx = [j for j in range(n_g) if j != s_idx]
    n_tun = len(tunable_idx)
    param_to_node = np.zeros((n_g, n_tun), dtype=np.float32)
    for k_i, j in enumerate(tunable_idx):
        param_to_node[j, k_i] = 1.0
    fixed_vec = np.array([0.0 if j in tunable_idx else nom_levels[j] for j in range(n_g)], dtype=np.float32)

    param_to_node_j = jnp.asarray(param_to_node)
    fixed_vec_j = jnp.asarray(fixed_vec)
    active_mask_j = jnp.asarray(active_mask)

    on_idx = tuple(np.where(targets == 1)[0].tolist())
    off_idx = tuple(np.where(targets == 0)[0].tolist())
    min_d_strict = float(args.strict_delta)
    min_f_strict = float(args.strict_fold)

    # 4a. Tune MC-robust nominal c0 across nominal + 96 training draws
    _, A_tr = generate_mc_batches(pkd_sub, n_mc=96, sigma_kd=sigma_kd, seed=seed + 101)
    A_nom = pkd_to_A_uM(pkd_sub)
    A_tr_all = jnp.asarray(np.concatenate([A_nom[None], A_tr], axis=0))[:, None, :, :]
    rng_tr = np.random.default_rng(seed + 102)
    c_noise_tr = np.maximum(1.0 + rng_tr.normal(0.0, args.conc_std, size=(96, 4, n_g)), 0.1).astype(np.float32)
    c_noise_tr = jnp.asarray(np.concatenate([np.ones((1, 4, n_g), dtype=np.float32), c_noise_tr], axis=0))

    def nom_mc_loss(theta, A_b, n_b):
        levels = fixed_vec_j + param_to_node_j @ theta
        c0_b = (active_mask_j * levels[None, :])[None, :, :] * n_b
        c_eq = eq_conc_damped(c0_b, A_b, it=220, damping=0.5)
        vals = eval_obs_jax(c_eq, c0_b, A_b, "free_frac", (s_idx,), (s_idx,))
        on_v, off_v = vals[:, list(on_idx)], vals[:, list(off_idx)]
        tau = 0.04
        delta = -tau * jax.scipy.special.logsumexp(-on_v / tau, axis=1) - tau * jax.scipy.special.logsumexp(off_v / tau, axis=1)
        fold = jnp.min(on_v, axis=1) / jnp.maximum(jnp.max(off_v, axis=1), 0.005)
        fail_d = jnp.mean(jnp.maximum(0.0, (min_d_strict + 0.06) - delta) ** 2)
        fail_f = jnp.mean(jnp.maximum(0.0, (min_f_strict + 0.4) - fold) ** 2)
        nom_pen = jnp.maximum(0.0, (min_d_strict + 0.12) - delta[0]) ** 2
        return -jnp.mean(delta) + 25.0 * fail_d + 3.5 * fail_f + 10.0 * nom_pen

    adam_nom = AdamArgs(seed=seed, con_min=args.con_min, con_max=args.con_max, lr_init=0.25, lr_final=0.01, num_steps=300)
    theta_nom = np.asarray(
        optimize_batch_c0_ADAM(nom_mc_loss, (n_tun,), adam_nom, (A_tr_all, c_noise_tr), c0=jnp.asarray(nom_levels[tunable_idx]))
    )
    lv_nom = fixed_vec.copy() + param_to_node @ theta_nom
    c0_nom_uM = active_mask * lv_nom[None, :]
    c0_nom_m = c0_nom_uM.astype(float) * 1e-6

    kd_nom_m = 10.0 ** np.minimum(-pkd_sub, -2.0)
    tt_nom = evaluate_truth_table(kd_nom_m, c0_nom_m, obs_obj, targets)

    # 4b. Paired Static-c0 vs Refit-c0 MC evaluation
    kd_mc, A_mc = generate_mc_batches(pkd_sub, n_mc=args.n_mc, sigma_kd=sigma_kd, seed=seed)
    A_mc_j = jnp.asarray(A_mc, dtype=jnp.float32)[:, None, None, :, :]

    def per_draw_loss(theta, A_b):
        levels = fixed_vec_j[None, None, :] + jnp.einsum("nj,ksj->ksn", param_to_node_j, theta)
        c0_st = active_mask_j[None, None, :, :] * levels[:, :, None, :]
        c_eq = eq_conc_damped(c0_st, A_b, it=220, damping=0.5)
        vals = eval_obs_jax(c_eq, c0_st, A_b, "free_frac", (s_idx,), (s_idx,))
        on_v, off_v = vals[..., list(on_idx)], vals[..., list(off_idx)]
        tau = 0.04
        delta = -tau * jax.scipy.special.logsumexp(-on_v / tau, axis=-1) - tau * jax.scipy.special.logsumexp(off_v / tau, axis=-1)
        fold = jnp.min(on_v, axis=-1) / jnp.maximum(jnp.max(off_v, axis=-1), 0.005)
        fail_d = jnp.maximum(0.0, (min_d_strict + 0.06) - delta) ** 2
        fail_f = jnp.maximum(0.0, (min_f_strict + 0.4) - fold) ** 2
        return jnp.sum(-delta + 25.0 * fail_d + 3.5 * fail_f)

    rng_init = np.random.default_rng(seed + 303)
    n_starts = args.n_starts
    th_init = np.empty((args.n_mc, n_starts, n_tun), dtype=np.float32)
    th_init[:, 0, :] = np.clip(theta_nom, args.con_min, args.con_max)[None, :]
    if n_starts > 1:
        th_init[:, 1:, :] = np.exp(
            rng_init.uniform(np.log(max(args.con_min, 1e-4)), np.log(args.con_max), size=(args.n_mc, n_starts - 1, n_tun))
        ).astype(np.float32)

    adam_mc = AdamArgs(seed=seed, con_min=args.con_min, con_max=args.con_max, lr_init=0.25, lr_final=0.01, num_steps=300)
    th_opt = np.asarray(optimize_batch_c0_ADAM(per_draw_loss, th_init.shape, adam_mc, (A_mc_j,), c0=jnp.asarray(th_init)))

    rng_pip = np.random.default_rng(seed + 404)
    st_pip_d, st_pip_f = [], []
    rf_pip_d, rf_pip_f = [], []
    rf_exact_d = []

    for k in range(args.n_mc):
        kd_k = kd_mc[k]
        for _ in range(args.n_pip):
            mult = np.maximum(1.0 + rng_pip.normal(0.0, args.conc_std, size=c0_nom_m.shape), 0.1) if args.conc_std > 0 else 1.0
            ttk = evaluate_truth_table(kd_k, c0_nom_m * mult, obs_obj, targets)
            st_pip_d.append(ttk["Delta"])
            st_pip_f.append(ttk["Fold"])

        best_sc = (-1, -99.0, -99.0)
        best_c0_m = c0_nom_m
        best_th = theta_nom
        best_df = (-99.0, 0.0)
        for s in range(n_starts):
            th = th_opt[k, s]
            lv = fixed_vec.astype(float) + param_to_node.astype(float) @ th.astype(float)
            c0_m = active_mask.astype(float) * lv[None, :] * 1e-6
            tt = evaluate_truth_table(kd_k, c0_m, obs_obj, targets)
            passed = int((tt["Delta"] >= min_d_strict) and (tt["Fold"] >= min_f_strict))
            sc = (passed, tt["Delta"] + 0.02 * min(tt["Fold"], min_f_strict + 2.0), tt["Fold"])
            if sc > best_sc:
                best_sc = sc
                best_c0_m = c0_m
                best_th = th
                best_df = (tt["Delta"], tt["Fold"])

        if args.eqtk_polish and (best_sc[0] == 0 and best_df[0] >= min_d_strict - 0.12):
            def _obj_nm(th_v):
                th_c = np.clip(th_v, args.con_min, args.con_max)
                pen = 50.0 * float(np.sum((th_v - th_c) ** 2))
                lv = fixed_vec.astype(float) + param_to_node.astype(float) @ th_c
                c0_t = active_mask.astype(float) * lv[None, :] * 1e-6
                tt = evaluate_truth_table(kd_k, c0_t, obs_obj, targets)
                if tt["Delta"] < min_d_strict:
                    pen += 40.0 * (min_d_strict - tt["Delta"]) ** 2 + 6.0 * (min_d_strict - tt["Delta"])
                if tt["Fold"] < min_f_strict:
                    pen += 5.0 * (min_f_strict - tt["Fold"]) ** 2 + 1.0 * (min_f_strict - tt["Fold"])
                return pen - tt["Delta"]

            res_nm = minimize(_obj_nm, x0=np.asarray(best_th, dtype=float), method="Nelder-Mead", options={"maxfev": 140})
            th_p = np.clip(res_nm.x, args.con_min, args.con_max)
            lv_p = fixed_vec.astype(float) + param_to_node.astype(float) @ th_p
            c0_p = active_mask.astype(float) * lv_p[None, :] * 1e-6
            tt_p = evaluate_truth_table(kd_k, c0_p, obs_obj, targets)
            passed_p = int((tt_p["Delta"] >= min_d_strict) and (tt_p["Fold"] >= min_f_strict))
            if (passed_p, tt_p["Delta"]) > (best_sc[0], best_df[0]):
                best_c0_m = c0_p
                best_df = (tt_p["Delta"], tt_p["Fold"])

        rf_exact_d.append(best_df[0])
        for _ in range(args.n_pip):
            mult = np.maximum(1.0 + rng_pip.normal(0.0, args.conc_std, size=best_c0_m.shape), 0.1) if args.conc_std > 0 else 1.0
            ttk = evaluate_truth_table(kd_k, best_c0_m * mult, obs_obj, targets)
            rf_pip_d.append(ttk["Delta"])
            rf_pip_f.append(ttk["Fold"])

    st_pip_d, st_pip_f = np.array(st_pip_d), np.array(st_pip_f)
    rf_pip_d, rf_pip_f = np.array(rf_pip_d), np.array(rf_pip_f)

    return {
        "Gate": gate_spec["name"],
        "Nodes": ",".join(gnodes),
        "Targets": "".join(str(x) for x in targets),
        "Nom_Delta": float(tt_nom["Delta"]),
        "Nom_Fold": float(tt_nom["Fold"]),
        "Nom_min_ON": float(tt_nom["min_ON"]),
        "Nom_max_OFF": float(tt_nom["max_OFF"]),
        "Static_MC": float(np.mean((st_pip_d >= min_d_strict) & (st_pip_f >= min_f_strict))),
        "Refit_MC": float(np.mean((rf_pip_d >= min_d_strict) & (rf_pip_f >= min_f_strict))),
        "Refit_med_Delta": float(np.median(rf_pip_d)),
        "c0_nom_uM": {gnodes[j]: float(lv_nom[j]) for j in range(n_g)},
        "vals_nom": tt_nom["values"].tolist(),
    }


def _plot_16_gates(results: List[dict], out_png: Path, title_prefix: str) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(15.5, 12.5), dpi=150)
    state_labels = ["00", "10", "01", "11"]
    for ax, res in zip(axes.flat, results):
        vals = np.array(res["vals_nom"], dtype=float)
        tgt = [int(c) for c in res["Targets"]]
        cols = ["#1b9e77" if t == 1 else "#999999" for t in tgt]
        ax.bar(range(4), vals, color=cols, width=0.6)
        ax.axhline(0.45, color="k", ls="--", lw=0.9, alpha=0.6)
        ax.set_xticks(range(4))
        ax.set_xticklabels(state_labels, fontsize=8)
        ax.set_ylim(0.0, 1.05)
        f_txt = "" if np.isnan(res.get("Nom_Fold", np.nan)) else f", F={res['Nom_Fold']:.1f}x"
        st_v = res.get("Static_MC", res.get("Static_MC_strict", 0.0))
        rf_v = res.get("Refit_MC", res.get("Refit_MC_strict", 0.0))
        ax.set_title(
            f"{res['Gate']} | D={res['Nom_Delta']:.2f}{f_txt}\n"
            f"Static={st_v*100:.1f}% | Refit={rf_v*100:.1f}%",
            fontsize=8.5,
        )
    fig.suptitle(f"{title_prefix} | All 16 Boolean Gates (free_frac(S))", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_png)
    plt.close(fig)


# --- Mode B helper: fixed (I1, I2, S), free {Q, M} per gate ---

def _make_modeb_cfg(gate_name: str, fixed_pads: Dict[str, str], off_max: float, homo_max: float) -> Optional[dict]:
    i1_node = {"name": "I1", "charge_mode": "mixed", "fixed_seq": fixed_pads["I1"]}
    i2_node = {"name": "I2", "charge_mode": "mixed", "fixed_seq": fixed_pads["I2"]}
    s_node  = {"name": "S",  "charge_mode": "mixed", "fixed_seq": fixed_pads["S"]}
    m_node = lambda nm: {"name": nm, "charge_mode": "mixed", "lengths": ["4mer"], "allow_5mer_if_enabled": True}
    q_node = lambda nm: {"name": nm, "charge_mode": "mixed", "lengths": ["4mer"]}

    if gate_name == "XNOR":
        return {
            "name": "modeB_XNOR", "mode": "truth_table",
            "nodes": [i1_node, i2_node, m_node("M3"), m_node("M4"), q_node("Q3"), q_node("Q4"), s_node],
            "edges": [
                {"u": "I1", "v": "M3", "pkd_min": 8.5, "pkd_max": 12.0, "require_par": True, "require_shift0": True, "min_slippage": 5.0},
                {"u": "I2", "v": "M4", "pkd_min": 8.5, "pkd_max": 12.0, "require_par": True, "require_shift0": True, "min_slippage": 5.0},
                {"u": "M3", "v": "Q3", "pkd_min": 7.2, "pkd_max": 8.6,  "require_par": True, "require_shift0": True, "min_slippage": 5.0},
                {"u": "M4", "v": "Q4", "pkd_min": 7.2, "pkd_max": 8.6,  "require_par": True, "require_shift0": True, "min_slippage": 5.0},
                {"u": "I2", "v": "Q3", "pkd_min": 7.4, "pkd_max": 10.5, "require_par": True, "require_shift0": True, "min_slippage": 5.0},
                {"u": "I1", "v": "Q4", "pkd_min": 7.4, "pkd_max": 10.5, "require_par": True, "require_shift0": True, "min_slippage": 5.0},
                {"u": "Q3", "v": "S",  "pkd_min": 5.9, "pkd_max": 7.1,  "require_par": True, "require_shift0": False},
                {"u": "Q4", "v": "S",  "pkd_min": 5.9, "pkd_max": 7.1,  "require_par": True, "require_shift0": False},
            ],
            "hierarchies": [
                {"strong": ["I1", "M3"], "weak": ["M3", "Q3"], "min_dpkd": 1.3, "min_agree": 3},
                {"strong": ["I2", "M4"], "weak": ["M4", "Q4"], "min_dpkd": 1.3, "min_agree": 3},
                {"strong": ["M3", "Q3"], "weak": ["Q3", "S"],  "min_dpkd": 1.2, "min_agree": 3},
                {"strong": ["M4", "Q4"], "weak": ["Q4", "S"],  "min_dpkd": 1.2, "min_agree": 3},
                {"strong": ["I2", "Q3"], "weak": ["Q3", "S"],  "min_dpkd": 1.3, "min_agree": 3},
                {"strong": ["I1", "Q4"], "weak": ["Q4", "S"],  "min_dpkd": 1.3, "min_agree": 3},
            ],
            "off_target_max_pkd": off_max, "homodimer_max_pkd": homo_max,
            "states_uM": _make_states_uM(["I1", "I2", "M3", "M4", "Q3", "Q4", "S"]),
            "observables": [{"kind": "free_frac", "nodes": ["S"], "targets": [1, 0, 0, 1], "min_delta": 0.50, "min_fold": 4.5}],
        }
    if gate_name == "NOR":
        return {
            "name": "modeB_NOR", "mode": "truth_table",
            "nodes": [i1_node, i2_node, m_node("M5"), q_node("Q1"), s_node],
            "edges": [
                {"u": "I1", "v": "M5", "pkd_min": 8.5, "pkd_max": 12.0, "require_par": True, "require_shift0": True, "min_slippage": 5.0},
                {"u": "I2", "v": "M5", "pkd_min": 8.5, "pkd_max": 12.0, "require_par": True, "require_shift0": True, "min_slippage": 5.0},
                {"u": "M5", "v": "Q1", "pkd_min": 7.2, "pkd_max": 8.8,  "require_par": True, "require_shift0": True, "min_slippage": 5.0},
                {"u": "Q1", "v": "S",  "pkd_min": 5.9, "pkd_max": 7.1,  "require_par": True, "require_shift0": False},
            ],
            "hierarchies": [
                {"strong": ["I1", "M5"], "weak": ["M5", "Q1"], "min_dpkd": 1.2, "min_agree": 3},
                {"strong": ["I2", "M5"], "weak": ["M5", "Q1"], "min_dpkd": 1.2, "min_agree": 3},
                {"strong": ["M5", "Q1"], "weak": ["Q1", "S"],  "min_dpkd": 1.2, "min_agree": 3},
            ],
            "off_target_max_pkd": off_max, "homodimer_max_pkd": homo_max,
            "states_uM": _make_states_uM(["I1", "I2", "M5", "Q1", "S"]),
            "observables": [{"kind": "free_frac", "nodes": ["S"], "targets": [1, 0, 0, 0], "min_delta": 0.50, "min_fold": 4.5}],
        }
    if gate_name in ("NIMPLY_I1", "NIMPLY_I2"):
        if gate_name == "NIMPLY_I1":
            in_a, in_b, tgts = i1_node, i2_node, [0, 1, 0, 0]
        else:
            in_a, in_b, tgts = i2_node, i1_node, [0, 0, 1, 0]
        anm, bnm = in_a["name"], in_b["name"]
        return {
            "name": f"modeB_{gate_name}", "mode": "truth_table",
            "nodes": [in_a, in_b, m_node("M"), q_node("Qa"), q_node("Qb"), s_node],
            "edges": [
                {"u": anm, "v": "Qa", "pkd_min": 7.8, "pkd_max": 11.5, "require_par": True, "require_shift0": True, "min_slippage": 5.0},
                {"u": "Qa", "v": "S", "pkd_min": 6.0, "pkd_max": 7.2,  "require_par": True, "require_shift0": False},
                {"u": bnm, "v": "M",  "pkd_min": 8.6, "pkd_max": 12.0, "require_par": True, "require_shift0": True, "min_slippage": 5.0},
                {"u": "M",  "v": "Qb","pkd_min": 7.3, "pkd_max": 8.8,  "require_par": True, "require_shift0": True, "min_slippage": 5.0},
                {"u": "Qb", "v": "S", "pkd_min": 6.0, "pkd_max": 7.2,  "require_par": True, "require_shift0": False},
            ],
            "hierarchies": [
                {"strong": [anm, "Qa"], "weak": ["Qa", "S"], "min_dpkd": 1.4, "min_agree": 3},
                {"strong": [bnm, "M"],  "weak": ["M", "Qb"], "min_dpkd": 1.3, "min_agree": 3},
                {"strong": ["M", "Qb"], "weak": ["Qb", "S"], "min_dpkd": 1.3, "min_agree": 3},
            ],
            "off_target_max_pkd": off_max, "homodimer_max_pkd": homo_max,
            "states_uM": [
                {anm: 0.0,  bnm: 0.0,  "M": 4.5, "Qa": 2.5, "Qb": 2.0, "S": 0.4},
                {anm: (16.0 if anm=="I1" else 0.0), bnm: (0.0 if anm=="I1" else 16.0), "M": 4.5, "Qa": 2.5, "Qb": 2.0, "S": 0.4},
                {anm: (0.0 if anm=="I1" else 16.0), bnm: (16.0 if anm=="I1" else 0.0), "M": 4.5, "Qa": 2.5, "Qb": 2.0, "S": 0.4},
                {anm: 16.0, bnm: 16.0, "M": 4.5, "Qa": 2.5, "Qb": 2.0, "S": 0.4},
            ],
            "observables": [{"kind": "free_frac", "nodes": ["S"], "targets": tgts, "min_delta": 0.50, "min_fold": 4.5}],
        }
    return None


def main():
    p = argparse.ArgumentParser(description="Search & evaluate all 16 Boolean gates with shared (I1, I2, S).")
    p.add_argument("--mode", type=str, default="both", choices=["strict12", "shared_ios", "both"])
    p.add_argument("--calib", type=Path, default=DEFAULT_CALIB_PATH)
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "shared_16gates")
    p.add_argument("--xor-full-json", type=Path, default=None, help="Optional precomputed unconstrained XOR full.json.")
    p.add_argument("--allow-5mer", action="store_true")
    p.add_argument("--top-xor-anchors", type=int, default=6, help="Distinct top unconstrained XOR (S,I1,I2) anchors to test.")
    p.add_argument("--xor-restarts", type=int, default=32)
    p.add_argument("--xor-steps", type=int, default=2000)
    p.add_argument("--xnor-restarts", type=int, default=16)
    p.add_argument("--xnor-steps", type=int, default=1800)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--off-max", type=float, default=4.6)
    p.add_argument("--homo-max", type=float, default=4.4)
    p.add_argument("--s-uM", type=float, default=0.4)
    p.add_argument("--con-min", type=float, default=0.1)
    p.add_argument("--con-max", type=float, default=20.0)
    p.add_argument("--n-mc", type=int, default=150)
    p.add_argument("--n-starts", type=int, default=6)
    p.add_argument("--n-pip", type=int, default=10)
    p.add_argument("--conc-std", type=float, default=0.015)
    p.add_argument("--strict-delta", type=float, default=0.425)
    p.add_argument("--strict-fold", type=float, default=3.825)
    p.add_argument("--eqtk-polish", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    with open(args.calib, "r") as f:
        sigma_kd = float(json.load(f).get("loo_rmse", 0.643))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = ConsensusModel(args.calib)

    # --- Stage 1: Unconstrained XOR pool ---
    if args.xor_full_json is not None:
        with open(args.xor_full_json, "r") as f:
            xor_designs = json.load(f)["designs"]
        print(f"Loaded {len(xor_designs)} XOR candidates from {args.xor_full_json}")
    else:
        print(f"\n=== Stage 1: Unconstrained XOR search (allow_5mer={args.allow_5mer}, restarts={args.xor_restarts}) ===")
        xor_cfg = _make_xor_cfg(off_max=args.off_max, homo_max=args.homo_max)
        _, xor_designs = run_graph_design(
            cfg=xor_cfg,
            calib_path=args.calib,
            allow_5mer=args.allow_5mer,
            n_restarts=args.xor_restarts,
            n_steps=args.xor_steps,
            n_workers=args.workers,
            top_mc_audit=60,
            n_mc=150,
            tune_conc=True,
            seed=args.seed,
        )
        with open(args.out_dir / "stage1_xor_full.json", "w") as f:
            json.dump({"config": xor_cfg, "designs": xor_designs}, f, indent=2)

    # Deduplicate top K diverse (I1, I2, S) anchors
    anchors = []
    seen_ios = set()
    xor_order = ["I1", "I2", "M1", "M2", "Q1", "Q2", "S"]
    for d in xor_designs:
        pads = d["pads"]
        ios_key = (pads["I1"], pads["I2"], pads["S"])
        if ios_key in seen_ios:
            continue
        seen_ios.add(ios_key)
        anchors.append(d)
        if len(anchors) >= args.top_xor_anchors:
            break

    print(f"Selected {len(anchors)} diverse unconstrained XOR anchors:")
    for i, a in enumerate(anchors):
        m = a["metrics"]
        print(f"  Anchor {i+1}: {a['design_id']} | Delta={m.get('Delta', np.nan):.3f}, MC={m.get('MC_Pass_rate', np.nan)*100:.1f}%, off={m.get('worst_off_pKd', np.nan):.2f}")

    # Pools for mutable nodes (M3, M4, Q3, Q4, M5)
    m_lens = ["4mer", "5mer"] if args.allow_5mer else ["4mer"]
    q_lens = ["4mer"]
    homo_cutoff_nM = (10.0 ** (-args.homo_max)) * 1e9
    pool_m = generate_node_pool(model, "mixed", m_lens, homo_min_nM=min(homo_cutoff_nM, 15_000.0), seed=args.seed + 11)
    pool_q = generate_node_pool(model, "mixed", q_lens, homo_min_nM=min(homo_cutoff_nM, 15_000.0), seed=args.seed + 29)
    pools_s2 = [pool_m, pool_m, pool_q, pool_q]
    mut_lens_s2 = [m_lens, m_lens, q_lens, q_lens]

    # --- Stage 2 & 3: Strict 12-peptide Fig. S4 library across top XOR anchors ---
    best_lib = None
    if args.mode in ("strict12", "both"):
        print("\n=== Stage 2 & 3: Joint XNOR+subsets & NOR(M5) search on top XOR anchors ===")
        lib_cands = []
        for a_idx, anc in enumerate(anchors):
            xor_pads = [anc["pads"][nm] for nm in xor_order]
            workers = max(1, min(args.workers, args.xnor_restarts))
            r_per_w = [args.xnor_restarts // workers + (1 if i < args.xnor_restarts % workers else 0) for i in range(workers)]
            jobs = [
                (xor_pads, str(args.calib), pools_s2, mut_lens_s2, args.off_max, args.homo_max,
                 args.seed + 5000 * a_idx + 101 * w_i, r_c, args.xnor_steps)
                for w_i, r_c in enumerate(r_per_w) if r_c > 0
            ]
            s2_res = []
            with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
                for chunk in ex.map(_stage2_xnor_worker, jobs):
                    s2_res.extend(chunk)
            s2_res.sort(key=lambda x: x[0])

            # Take top 3 Stage-2 solutions for this anchor and solve M5 (NOR)
            seen_s2 = set()
            for s2_loss, pads_11, s2_info in s2_res:
                if pads_11 in seen_s2:
                    continue
                seen_s2.add(pads_11)
                m5_pad, m5_loss, m5_info = _find_best_m5(
                    pads_11, model, pool_m, m_lens, args.off_max, args.homo_max, seed=args.seed + a_idx
                )
                joint_score = float(s2_loss + m5_loss - 25.0 * anc["metrics"].get("Delta", 0.0))
                lib_cands.append({
                    "anchor_idx": a_idx + 1,
                    "xor_design_id": anc["design_id"],
                    "joint_score": joint_score,
                    "pads_12": list(pads_11) + [m5_pad],
                    "s2_info": s2_info,
                    "m5_info": m5_info,
                })
                if len(seen_s2) >= 2:
                    break

            top_a = min([c for c in lib_cands if c["anchor_idx"] == a_idx + 1], key=lambda x: x["joint_score"])
            s2i, m5i = top_a["s2_info"], top_a["m5_info"]
            print(
                f"  Anchor {a_idx+1}: score={top_a['joint_score']:.1f} | "
                f"XNOR={s2i['Delta_XNOR']:.2f}, NIM1={s2i['Delta_NIMPLY_I1']:.2f}, "
                f"NIM2={s2i['Delta_NIMPLY_I2']:.2f}, NOR={m5i['Delta_NOR']:.2f} "
                f"(off_x={s2i['worst_off_xnor']:.2f}, off_m5={m5i['worst_off_M5']:.2f})"
            )

        lib_cands.sort(key=lambda x: x["joint_score"])
        best_lib = lib_cands[0]
        pads_12 = best_lib["pads_12"]
        mat_12 = _build_pair_matrix(model, pads_12)
        pkd_12 = np.array([[mat_12[i][j]["pKd"] for j in range(12)] for i in range(12)], dtype=float)
        idx12 = {nm: i for i, nm in enumerate(STAGE3_NAMES)}

        print(f"\n=== Stage 4 (strict12): Evaluating all 16 gates for Anchor {best_lib['anchor_idx']} ===")
        print("12-Peptide Library:")
        for nm, pd_s in zip(STAGE3_NAMES, pads_12):
            print(f"  {nm:3s}: {pd_s.lstrip('-'):36s} (pad={pd_s})")

        rows_16 = []
        for g_i, gspec in enumerate(ALL_16_GATES):
            g_idx = np.array([idx12[nm] for nm in gspec["nodes"]], dtype=int)
            pkd_sub = pkd_12[np.ix_(g_idx, g_idx)]
            res = _evaluate_gate_suite(gspec, pkd_sub, args, sigma_kd, seed=args.seed + 700 + g_i)
            rows_16.append(res)
            print(
                f"  {res['Gate']:10s} | Nom D={res['Nom_Delta']:.3f} F={res['Nom_Fold']:.1f}x | "
                f"Static MC={res['Static_MC']*100:5.1f}% | Refit MC={res['Refit_MC']*100:5.1f}%"
            )

        df_16 = pd.DataFrame([{k: v for k, v in r.items() if k not in ("c0_nom_uM", "vals_nom")} for r in rows_16])
        df_16.to_csv(args.out_dir / "strict12_16gates_summary.csv", index=False)
        with open(args.out_dir / "strict12_library_full.json", "w") as f:
            json.dump({
                "mode": "strict12",
                "anchor": best_lib["xor_design_id"],
                "peptides": {nm: {"raw": p.lstrip("-"), "pad": p} for nm, p in zip(STAGE3_NAMES, pads_12)},
                "pkd_12x12": pkd_12.tolist(),
                "gates": rows_16,
            }, f, indent=2)
        _plot_16_gates(rows_16, args.out_dir / "strict12_16gates_grid.png", "Strict 12-Peptide Fig. S4")

    # --- Mode B: Shared (I1, I2, S) + gate-specific {Q, M} ---
    if args.mode in ("shared_ios", "both"):
        print(f"\n=== Mode B (shared_ios): Screening XNOR across {len(anchors)} top XOR anchors ===")
        best_b_score = -1e9
        anc0 = anchors[0]
        best_xnor_d = None
        for a_i, anc_cand in enumerate(anchors):
            f_ios = {k: anc_cand["pads"][k] for k in ("I1", "I2", "S")}
            cfg_x = _make_modeb_cfg("XNOR", f_ios, args.off_max, args.homo_max)
            _, des_x = run_graph_design(
                cfg=cfg_x, calib_path=args.calib, allow_5mer=args.allow_5mer,
                n_restarts=max(16, args.xnor_restarts // 2), n_steps=min(1800, args.xnor_steps),
                n_workers=args.workers, top_mc_audit=20, n_mc=80, tune_conc=True, seed=args.seed + 99 + a_i,
            )
            dx0 = des_x[0]
            xor_d = float(anc_cand["metrics"].get("Delta", 0.0))
            xnor_d = float(dx0["metrics"].get("Delta", 0.0))
            xnor_mc = float(dx0["metrics"].get("MC_Pass_rate", 0.0))
            b_score = min(xor_d, xnor_d) + 0.3 * (xor_d + xnor_d) + 0.5 * xnor_mc
            print(f"  Screen Anchor {a_i+1} ({anc_cand['design_id']}): XOR_D={xor_d:.3f}, XNOR_D={xnor_d:.3f}, XNOR_MC={xnor_mc*100:.1f}%")
            if b_score > best_b_score:
                best_b_score = b_score
                anc0 = anc_cand
                best_xnor_d = dx0

        fixed_ios = {k: anc0["pads"][k] for k in ("I1", "I2", "S")}
        print(f"\n=== Mode B (shared_ios): Selected {anc0['design_id']} + polishing auxiliaries ===")
        modeb_rows = []

        reopt_cache = {}
        for gname in ("XNOR", "NOR", "NIMPLY_I1", "NIMPLY_I2"):
            cfg_b = _make_modeb_cfg(gname, fixed_ios, args.off_max, args.homo_max)
            _, des_b = run_graph_design(
                cfg=cfg_b, calib_path=args.calib, allow_5mer=args.allow_5mer,
                n_restarts=args.xnor_restarts, n_steps=args.xnor_steps,
                n_workers=args.workers, top_mc_audit=25, n_mc=100, tune_conc=True, seed=args.seed + 199,
            )
            cand_b = des_b[0]
            if gname == "XNOR" and best_xnor_d is not None:
                sc_new = cand_b["metrics"].get("Delta", 0.0) + cand_b["metrics"].get("MC_Pass_rate", 0.0)
                sc_old = best_xnor_d["metrics"].get("Delta", 0.0) + best_xnor_d["metrics"].get("MC_Pass_rate", 0.0)
                if sc_old > sc_new:
                    cand_b = best_xnor_d
            reopt_cache[gname] = cand_b

        for g_i, gspec in enumerate(ALL_16_GATES):
            gnm = gspec["name"]
            if gnm in reopt_cache:
                d_g = reopt_cache[gnm]
                g_nodes_actual = list(d_g["seqs"].keys())
                pkd_sub = np.array(d_g["pkd_matrix"], dtype=float)
                gspec_b = dict(gspec, nodes=g_nodes_actual)
                res = _evaluate_gate_suite(gspec_b, pkd_sub, args, sigma_kd, seed=args.seed + 1700 + g_i)
                res["Aux_seqs"] = {k: v for k, v in d_g["seqs"].items() if k not in ("I1", "I2", "S")}
            else:
                src_d = reopt_cache["XNOR"] if gnm in ("AND", "IMPLY_I1", "IMPLY_I2", "ID_I1", "ID_I2") else anc0
                src_names = list(src_d["seqs"].keys())
                src_idx = {nm: i for i, nm in enumerate(src_names)}
                g_idx = np.array([src_idx[nm] for nm in gspec["nodes"]], dtype=int)
                pkd_src = np.array(src_d["pkd_matrix"], dtype=float)
                res = _evaluate_gate_suite(gspec, pkd_src[np.ix_(g_idx, g_idx)], args, sigma_kd, seed=args.seed + 1700 + g_i)
                res["Aux_seqs"] = {nm: src_d["seqs"][nm] for nm in gspec["nodes"] if nm not in ("I1", "I2", "S")}
            modeb_rows.append(res)
            print(
                f"  [ModeB] {res['Gate']:10s} | Nom D={res['Nom_Delta']:.3f} F={res['Nom_Fold']:.1f}x | "
                f"Static MC={res['Static_MC']*100:5.1f}% | Refit MC={res['Refit_MC']*100:5.1f}%"
            )

        if modeb_rows:
            df_b = pd.DataFrame([{k: v for k, v in r.items() if k not in ("c0_nom_uM", "vals_nom", "Aux_seqs")} for r in modeb_rows])
            df_b.to_csv(args.out_dir / "shared_ios_16gates_summary.csv", index=False)
            with open(args.out_dir / "shared_ios_full.json", "w") as f:
                json.dump({"mode": "shared_ios", "fixed_ios": fixed_ios, "gates": modeb_rows}, f, indent=2)
            _plot_16_gates(modeb_rows, args.out_dir / "shared_ios_16gates_grid.png", "Shared (I1, I2, S) + Gate-Specific Aux")

    print(f"\nAll outputs saved under {args.out_dir}")


if __name__ == "__main__":
    main()
