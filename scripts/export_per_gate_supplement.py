#!/usr/bin/env python3
"""Export clean per-system Supplementary Excel workbooks (3 sheets per file) matching Fig. 2 & Fig. 3."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
except ImportError as exc:
    raise SystemExit("openpyxl is required. Install with: pip install openpyxl") from exc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "src").is_dir() else HERE
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from src.circuit_eq import (
    Observable,
    evaluate_truth_table,
    pair_index_map,
    solve_general_equilibrium,
)


# 11 main gates (Figure 2 & Supp_MC_gates) + 3 comparison gates (Supp_Compact_vs_FigS4)
GATES_FIG2_AND_SUPP: List[str] = [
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
]

BANANA_GEOMETRY = {
    "center_x_nM": 81.60262722518003,
    "center_y_nM": -61.35139230766126,
    "x_shear": -0.026983573718282847,
    "y_scale": 0.4952714824652137,
    "radii_nM": [60.90715850262229, 95.56248405294735, 125.34507669381321],
}


def clean_seq(seq: str) -> str:
    return seq.strip().lstrip("-").upper()


def _c0_differs(a: np.ndarray, b: np.ndarray, tol: float = 1e-6) -> bool:
    return a.shape != b.shape or bool(np.any(np.abs(a - b) > tol))


def readout_conc_uM(
    obs: Observable, eq_m: np.ndarray, c0_m: np.ndarray, n: int
) -> Tuple[np.ndarray, np.ndarray]:
    pmap = pair_index_map(n)
    refs = obs.ref_nodes if obs.ref_nodes is not None else obs.nodes
    ref_uM = c0_m[:, refs[0]] * 1e6
    if obs.kind == "free_frac":
        return eq_m[:, obs.nodes[0]] * 1e6, ref_uM
    if obs.kind == "bound_frac":
        return (c0_m[:, refs[0]] - eq_m[:, obs.nodes[0]]) * 1e6, ref_uM
    if obs.kind == "dimer_frac":
        u, v = obs.nodes[0], obs.nodes[1]
        mult = 2.0 if (u == v and refs[0] == u) else 1.0
        return mult * eq_m[:, pmap[(u, v)]] * 1e6, ref_uM
    if obs.kind == "sum_free_frac":
        mean_free = np.mean([eq_m[:, u] * 1e6 for u in obs.nodes], axis=0)
        mean_ref = np.mean([c0_m[:, r] * 1e6 for r in refs], axis=0)
        return mean_free, mean_ref
    raise ValueError(f"Unknown observable kind: {obs.kind}")


def boundary_fn_2d(name: str, x: np.ndarray, y: np.ndarray, max_in: float) -> np.ndarray:
    b = name[:-2] if name.endswith("_2") else name
    s = max_in / 200.0
    if b == "line":
        return y > x
    if b == "circle":
        return x ** 2 + (y - max_in) ** 2 > max_in ** 2
    if b == "quadratic":
        return y > 4.0 * x * (1.0 - x / max_in)
    if b == "cubic":
        return y > 0.5 * max_in * (1.0 + (2.0 * x / max_in - 1.0) ** 3)
    if b == "full_circle":
        c, r = 100.0 * s, 30.0 * s
        return (x - c) ** 2 + (y - c) ** 2 > r ** 2
    if b == "angle":
        return (y > 0.5 * x) & (y < 2.0 * x)
    if b == "bandpass":
        return (y > 1.25 * x + 10.0 * s) & (y < 1.25 * x + 60.0 * s)
    raise ValueError(f"Unknown 2D boundary: {name}")


def banana_band_labels_pm(points_native: np.ndarray, bands: int) -> np.ndarray:
    x, y = points_native.T
    g = BANANA_GEOMETRY
    dist = np.hypot(x - g["center_x_nM"] - g["x_shear"] * y, g["y_scale"] * (y - g["center_y_nM"]))
    idx = np.searchsorted(g["radii_nM"][: bands - 1], dist)
    return np.where((idx % 2) == 1, 1, -1).astype(int)


# ---------------------------------------------------------------------------
# Styling helpers
# ---------------------------------------------------------------------------

FONT_HEADER = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
FONT_SUB = Font(name="Calibri", size=10, bold=True, color="1F3864")
FONT_BODY = Font(name="Calibri", size=10, color="111111")
FONT_MONO = Font(name="Consolas", size=10, color="111111")

FILL_HEADER = PatternFill("solid", fgColor="1F3864")
FILL_SUB = PatternFill("solid", fgColor="D9E1F2")
FILL_ZEBRA = PatternFill("solid", fgColor="F5F7FA")

THIN_SIDE = Side(style="thin", color="D0D7DE")
BORDER_CELL = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)


def style_cell(
    cell: Any,
    font: Font,
    fill: Optional[PatternFill],
    align: str,
    num_fmt: Optional[str] = None,
) -> None:
    cell.font = font
    cell.border = BORDER_CELL
    cell.alignment = Alignment(horizontal=align, vertical="center")
    if fill is not None:
        cell.fill = fill
    if num_fmt is not None:
        cell.number_format = num_fmt


def autofit_columns(ws: Any, min_w: int = 10, max_w: int = 48) -> None:
    for col_idx in range(1, ws.max_column + 1):
        max_len = 0
        for r_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=r_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[get_column_letter(col_idx)].width = max(
            min_w, min(max_w, max_len + 4)
        )


def write_peptides_sheet(
    wb: openpyxl.Workbook,
    rows: List[Tuple[str, str, str, int, float, float]],
    col_min: str,
    col_max: str,
) -> None:
    ws = wb.create_sheet("Peptides")
    ws.freeze_panes = "A2"

    headers = ["Peptide", "Role", "Sequence", "Length_aa", col_min, col_max]
    for col_idx, h in enumerate(headers, start=1):
        style_cell(ws.cell(row=1, column=col_idx, value=h), FONT_HEADER, FILL_HEADER, "center")

    for i, row_vals in enumerate(rows):
        r_idx = i + 2
        fill = FILL_ZEBRA if i % 2 == 1 else None
        for col_idx, val in enumerate(row_vals, start=1):
            h = headers[col_idx - 1]
            font = FONT_MONO if h == "Sequence" else FONT_BODY
            num_fmt = None
            if h in ("Peptide", "Role"):
                align = "center"
            elif isinstance(val, float):
                align = "right"
                num_fmt = "0.00000"
            elif isinstance(val, int):
                align = "right"
            else:
                align = "left"
            style_cell(ws.cell(row=r_idx, column=col_idx, value=val), font, fill, align, num_fmt=num_fmt)

    autofit_columns(ws)


def write_pkd_matrix_sheet(
    wb: openpyxl.Workbook,
    nodes: List[str],
    pkd_mat: np.ndarray,
) -> None:
    ws = wb.create_sheet("Affinity_pKd")
    ws.freeze_panes = "B2"

    style_cell(ws.cell(row=1, column=1, value="pKd"), FONT_HEADER, FILL_HEADER, "center")
    for j, nd in enumerate(nodes):
        style_cell(ws.cell(row=1, column=j + 2, value=nd), FONT_HEADER, FILL_HEADER, "center")

    for i, nd_i in enumerate(nodes):
        r_idx = i + 2
        style_cell(ws.cell(row=r_idx, column=1, value=nd_i), FONT_SUB, FILL_SUB, "center")
        for j in range(len(nodes)):
            val = float(pkd_mat[i, j])
            style_cell(
                ws.cell(row=r_idx, column=j + 2, value=val),
                FONT_BODY,
                None,
                "right",
                num_fmt="0.000",
            )

    autofit_columns(ws, min_w=9)


# ---------------------------------------------------------------------------
# Gates (Figure 2 + Supp)
# ---------------------------------------------------------------------------

def _pick_best_design(designs: List[dict], is_adam_full: bool) -> dict:
    """Exact match to make_gate_figures.py _pick_best_design."""
    if is_adam_full:
        for d in designs:
            if d.get("design_id") == "D01":
                return d
    valid = [d for d in designs if d.get("metrics", {}).get("min_slip_margin", 0.0) >= 0.0]
    pool = valid if valid else designs
    return max(
        pool,
        key=lambda d: (
            d.get("metrics", {}).get("MC_Pass_rate", 0.0),
            -d.get("metrics", {}).get("total_loss", 0.0),
        ),
    )


def load_gate_design(
    results_dir: Path,
    name: str,
    design_id: Optional[str],
    use_adam: bool,
) -> Optional[Dict[str, Any]]:
    cdir = results_dir / "graph_designs" / name
    adam_full_path = cdir / f"{name}_adam_full.json"
    base_full_path = cdir / f"{name}_full.json"

    base_data = json.loads(base_full_path.read_text(encoding="utf-8")) if base_full_path.exists() else None
    adam_data = (
        json.loads(adam_full_path.read_text(encoding="utf-8"))
        if (use_adam and adam_full_path.exists())
        else None
    )
    if base_data is None and adam_data is None:
        return None

    ref_data = adam_data if adam_data is not None else base_data
    cfg = ref_data.get("config", {})
    if cfg.get("mode") != "truth_table":
        return None

    adam_designs = adam_data.get("designs", []) if adam_data else []
    base_designs = base_data.get("designs", []) if base_data else []

    design = None
    from_adam_full = False
    if design_id is not None:
        design = next((d for d in adam_designs if d.get("design_id") == design_id), None)
        if design is not None:
            from_adam_full = True
        else:
            design = next((d for d in base_designs if d.get("design_id") == design_id), None)
            if design is None:
                raise ValueError(f"Design ID '{design_id}' not found in {name}")
    else:
        if adam_designs:
            design = _pick_best_design(adam_designs, is_adam_full=True)
            from_adam_full = True
        elif base_designs:
            design = _pick_best_design(base_designs, is_adam_full=False)

    if design is None:
        return None

    did = design.get("design_id", "D01")
    seqs: Dict[str, str] = design.get("seqs", {})
    nodes_cfg = [n["name"] for n in cfg.get("nodes", [])]
    nodes = nodes_cfg if (nodes_cfg and set(nodes_cfg) == set(seqs.keys())) else list(seqs.keys())

    c0_uM = np.atleast_2d(np.array(design["c0_uM"], dtype=float))
    adam_applied = False

    if from_adam_full:
        base_d = next((d for d in base_designs if d.get("design_id") == did), None)
        if base_d is None or _c0_differs(c0_uM, np.atleast_2d(np.array(base_d["c0_uM"], dtype=float))):
            adam_applied = True

    if use_adam and not from_adam_full:
        adam_path = results_dir / "adam_tuning" / f"{name}_adam.json"
        if adam_path.exists():
            cand_adam = json.loads(adam_path.read_text(encoding="utf-8"))
            if cand_adam.get("design_id") == did:
                d_full = design.get("metrics", {}).get("Delta")
                d_before = cand_adam.get("before", {}).get("Delta")
                if d_full is not None and d_before is not None and abs(float(d_full) - float(d_before)) < 1e-3:
                    adam_names = cand_adam.get("node_names", nodes)
                    adam_map = {nm: k for k, nm in enumerate(adam_names)}
                    c0_adam_raw = np.atleast_2d(np.array(cand_adam["c0_uM_after"], dtype=float))
                    c0_uM = np.column_stack([c0_adam_raw[:, adam_map[nm]] for nm in nodes])
                    adam_applied = True

    pkd_mat = np.array(design["pkd_matrix"], dtype=float)
    obs_configs = cfg.get("observables", [])

    input_nodes = [
        nd for i, nd in enumerate(nodes)
        if len({round(float(v), 6) for v in c0_uM[:, i]}) > 1
    ]
    output_set = {nd for obs in obs_configs for nd in obs.get("nodes", [])}

    return {
        "name": name,
        "design_id": did,
        "nodes": nodes,
        "seqs": seqs,
        "c0_uM": c0_uM,
        "pkd_mat": pkd_mat,
        "obs_configs": obs_configs,
        "input_nodes": input_nodes,
        "output_set": output_set,
        "adam_applied": adam_applied,
    }


def write_truth_table_sheet(
    wb: openpyxl.Workbook,
    nodes: List[str],
    input_nodes: List[str],
    c0_uM: np.ndarray,
    pkd_mat: np.ndarray,
    obs_configs: List[dict],
    include_fraction: bool,
) -> Tuple[float, float]:
    ws = wb.create_sheet("Truth_Table")
    ws.freeze_panes = "A2"

    n = len(nodes)
    node_idx = {nd: i for i, nd in enumerate(nodes)}
    c0_m = c0_uM * 1e-6
    kd_m_mat = 10.0 ** (-pkd_mat)
    eq_m = solve_general_equilibrium(c0_m, kd_m_mat)

    multi_obs = len(obs_configs) > 1
    obs_results: List[Dict[str, Any]] = []
    deltas: List[float] = []
    folds: List[float] = []

    for obs_cfg in obs_configs:
        obs_nodes_idx = tuple(node_idx[nd] for nd in obs_cfg["nodes"])
        obs_refs_idx = (
            tuple(node_idx[nd] for nd in obs_cfg["ref_nodes"])
            if obs_cfg.get("ref_nodes")
            else None
        )
        obs = Observable(kind=obs_cfg["kind"], nodes=obs_nodes_idx, ref_nodes=obs_refs_idx)
        targets = obs_cfg["targets"]

        read_uM, ref_uM = readout_conc_uM(obs, eq_m, c0_m, n)
        frac = np.where(ref_uM > 0.0, read_uM / ref_uM, 0.0)
        ev = evaluate_truth_table(kd_m_mat, c0_m, obs, targets)
        deltas.append(float(ev["Delta"]))
        folds.append(float(ev["Fold_uncensored"]))

        obs_label = "_".join(obs_cfg["nodes"])
        obs_results.append(
            {
                "label": obs_label,
                "targets": targets,
                "read_uM": read_uM,
                "frac": frac,
            }
        )

    headers: List[str] = ["State"] + [f"{nd}_uM" for nd in input_nodes]
    for ores in obs_results:
        lbl = ores["label"]
        t_col = f"Target_{lbl}" if multi_obs else "Target"
        headers.append(t_col)
        headers.append(f"Output_{lbl}_Free_uM")
        if include_fraction:
            headers.append(f"Output_{lbl}_Free_Frac")

    for col_idx, h in enumerate(headers, start=1):
        style_cell(ws.cell(row=1, column=col_idx, value=h), FONT_HEADER, FILL_HEADER, "center")

    # Sort rows in standard binary order (00, 01, 10, 11 / 000..111) to match Fig. 2C
    n_states = c0_uM.shape[0]
    row_records: List[Tuple[str, List[Any]]] = []
    for s_idx in range(n_states):
        if input_nodes:
            state_str = "".join(
                "1" if c0_uM[s_idx, node_idx[nd]] > 0.0 else "0" for nd in input_nodes
            )
        else:
            state_str = f"S{s_idx}"

        row_vals: List[Any] = [state_str]
        for nd in input_nodes:
            row_vals.append(float(c0_uM[s_idx, node_idx[nd]]))

        for ores in obs_results:
            row_vals.append(int(ores["targets"][s_idx]))
            row_vals.append(float(ores["read_uM"][s_idx]))
            if include_fraction:
                row_vals.append(float(ores["frac"][s_idx]))

        row_records.append((state_str, row_vals))

    row_records.sort(key=lambda rec: rec[0])

    for r_offset, (_, row_vals) in enumerate(row_records):
        r_idx = r_offset + 2
        fill = FILL_ZEBRA if r_offset % 2 == 1 else None
        for col_idx, val in enumerate(row_vals, start=1):
            h = headers[col_idx - 1]
            cell = ws.cell(row=r_idx, column=col_idx, value=val)
            if h == "State":
                style_cell(cell, FONT_BODY, fill, "center", num_fmt="@")
            elif h.startswith("Target"):
                style_cell(cell, FONT_BODY, fill, "center")
            elif h.endswith("_Free_Frac"):
                style_cell(cell, FONT_BODY, fill, "right", num_fmt="0.0000")
            else:
                style_cell(cell, FONT_BODY, fill, "right", num_fmt="0.00000")

    autofit_columns(ws, min_w=11)
    return min(deltas), min(folds)


def export_gates(
    results_dir: Path,
    out_dir: Path,
    picks: Dict[str, str],
    default_design_id: Optional[str],
    use_adam: bool,
    include_fraction: bool,
    include_ortho2: bool,
) -> int:
    gate_list = list(GATES_FIG2_AND_SUPP)
    if include_ortho2:
        gate_list.append("ortho2_6node")

    out_dir.mkdir(parents=True, exist_ok=True)
    exported = 0

    for name in gate_list:
        gate = load_gate_design(
            results_dir=results_dir,
            name=name,
            design_id=picks.get(name, default_design_id),
            use_adam=use_adam,
        )
        if gate is None:
            continue

        wb = openpyxl.Workbook()
        wb.remove(wb.active)

        nodes = gate["nodes"]
        input_set = set(gate["input_nodes"])
        output_set = gate["output_set"]
        c0_uM = gate["c0_uM"]
        pep_rows = []
        for i, nd in enumerate(nodes):
            raw_seq = clean_seq(gate["seqs"][nd])
            role = "Input" if nd in input_set else ("Output (Fixed)" if nd in output_set else "Fixed")
            c_off = float(np.min(c0_uM[:, i]))
            c_on = float(np.max(c0_uM[:, i]))
            pep_rows.append((nd, role, raw_seq, len(raw_seq), c_off, c_on))

        write_peptides_sheet(wb, pep_rows, col_min="Conc_OFF_uM", col_max="Conc_ON_uM")
        write_pkd_matrix_sheet(wb, nodes, gate["pkd_mat"])
        delta, fold = write_truth_table_sheet(
            wb=wb,
            nodes=nodes,
            input_nodes=gate["input_nodes"],
            c0_uM=c0_uM,
            pkd_mat=gate["pkd_mat"],
            obs_configs=gate["obs_configs"],
            include_fraction=include_fraction,
        )

        out_path = out_dir / f"{name}.xlsx"
        wb.save(out_path)
        exported += 1
        adam_tag = "ADAM c0" if gate["adam_applied"] else "base c0"
        print(
            f"[ok] {out_path} ({gate['design_id']}, {adam_tag}, "
            f"N={len(nodes)}, Delta={delta:.3f}, Fold={fold:.1f}x)"
        )

    return exported


# ---------------------------------------------------------------------------
# Nonlinear 2D + Banana (Figure 3)
# ---------------------------------------------------------------------------

def write_grid_sheet(
    wb: openpyxl.Workbook,
    headers: List[str],
    columns: List[np.ndarray],
) -> None:
    ws = wb.create_sheet("Decision_Grid")
    ws.freeze_panes = "A2"

    for col_idx, h in enumerate(headers, start=1):
        style_cell(ws.cell(row=1, column=col_idx, value=h), FONT_HEADER, FILL_HEADER, "center")
        ws.column_dimensions[get_column_letter(col_idx)].width = max(14, len(h) + 4)

    n_rows = len(columns[0])
    formatted_cols = []
    for col_arr in columns:
        if np.issubdtype(col_arr.dtype, np.integer):
            formatted_cols.append(col_arr.tolist())
        else:
            formatted_cols.append(col_arr.astype(float).tolist())

    for r in range(n_rows):
        ws.append([col[r] for col in formatted_cols])


def export_nonlinear(
    results_dir: Path,
    out_dir: Path,
    cubic_5mer: bool,
    include_grid: bool,
) -> int:
    from design_2d_boundary import evaluate_full_2d
    from design_banana import eval_readouts, parse_readouts, solve_eq_pos_with_jac

    des_dir = results_dir / "des_bounds_designs"
    ban_dir = results_dir / "banana_designs"
    cubic_folder = "cubic_yd_5mer_cfit_s15_kmin0.5" if cubic_5mer else "cubic_yd_4mer_cfit_s15_kmin0.5"

    jobs_2d = [
        ("line", des_dir / "line_s1" / "line_report.json"),
        ("circle", des_dir / "circle_cfit_s5_kmin2" / "circle_report.json"),
        ("quadratic", des_dir / "quadratic_cfit_s10_seed" / "quadratic_report.json"),
        ("cubic", des_dir / cubic_folder / "cubic_report.json"),
        ("angle", des_dir / "angle_cfit_s15_seed" / "angle_report.json"),
        ("bandpass", des_dir / "bandpass_2_cfit_s15_seed" / "bandpass_2_report.json"),
        ("full_circle", des_dir / "full_circle_cfit_s15_seed" / "full_circle_report.json"),
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    exported = 0

    for out_name, rep_path in jobs_2d:
        if not rep_path.exists():
            print(f"[skip] missing {rep_path}")
            continue
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        b_name = rep["boundary"]
        s = float(rep["conc_scale"])
        max_in = 200.0 * s
        thresh = float(rep["threshold_nM"])
        nodes: List[str] = rep["nodes"]
        seqs: Dict[str, str] = rep["seqs"]
        tots_nM: Dict[str, float] = rep["fitted_total_nM"]
        pkd_mat = np.array(rep["pkd_matrix"], dtype=float)
        kd_mat_nM = 10.0 ** (9.0 - pkd_mat)

        pep_rows = []
        for nd in nodes:
            raw_seq = clean_seq(seqs[nd])
            if nd in ("X", "Y"):
                role = "Input (2D grid)"
                c_min, c_max = 0.0, float(max_in)
            elif nd == "A":
                role = "Output (Fixed)"
                c_min = c_max = float(tots_nM[nd])
            else:
                role = "Fixed"
                c_min = c_max = float(tots_nM[nd])
            pep_rows.append((nd, role, raw_seq, len(raw_seq), c_min, c_max))

        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        write_peptides_sheet(wb, pep_rows, col_min="Conc_Min_nM", col_max="Conc_Max_nM")
        write_pkd_matrix_sheet(wb, nodes, pkd_mat)

        try:
            metrics, values, (gx, gy) = evaluate_full_2d(b_name, kd_mat_nM, tots_nM, nodes, s, use_jax=True)
        except Exception:
            metrics, values, (gx, gy) = evaluate_full_2d(b_name, kd_mat_nM, tots_nM, nodes, s, use_jax=False)

        if include_grid:
            x_flat = gx.ravel()
            y_flat = gy.ravel()
            free_a = values.ravel()
            tgt_cls = boundary_fn_2d(b_name, x_flat, y_flat, max_in=max_in).astype(int)
            pred_cls = (free_a > thresh).astype(int)
            write_grid_sheet(
                wb,
                headers=["X_nM", "Y_nM", "Target_Class", "Output_Free_A_nM", f"Pred_Class (A>{thresh:g}nM)"],
                columns=[x_flat, y_flat, tgt_cls, free_a, pred_cls],
            )

        out_path = out_dir / f"{out_name}.xlsx"
        wb.save(out_path)
        exported += 1
        print(f"[ok] {out_path} (2D, s={s:g}, N={len(nodes)}, Acc={metrics['accuracy']:.2%})")

    ban_path = ban_dir / "monomer_3_5mer_s8" / "monomer_3_report.json"
    if ban_path.exists():
        rep = json.loads(ban_path.read_text(encoding="utf-8"))
        s = float(rep["conc_scale"])
        max_in = 200.0 * s
        nodes = rep["nodes"]
        seqs = rep["seqs"]
        readouts = rep["outputs"]
        tots_scaled = rep["fitted_total_scaled_nM"]
        pkd_mat = np.array(rep["pkd_matrix"], dtype=float)
        kd_real_nM = 10.0 ** (9.0 - pkd_mat)

        pep_rows = []
        for nd in nodes:
            raw_seq = clean_seq(seqs[nd])
            if nd in ("X", "Y"):
                role = "Input (2D grid)"
                c_min, c_max = 0.0, float(max_in)
            elif nd == "A":
                role = "Output -1 (Fixed)"
                c_min = c_max = float(tots_scaled[nd])
            elif nd == "B":
                role = "Output +1 (Fixed)"
                c_min = c_max = float(tots_scaled[nd])
            else:
                role = "Fixed"
                c_min = c_max = float(tots_scaled[nd])
            pep_rows.append((nd, role, raw_seq, len(raw_seq), c_min, c_max))

        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        write_peptides_sheet(wb, pep_rows, col_min="Conc_Min_nM", col_max="Conc_Max_nM")
        write_pkd_matrix_sheet(wb, nodes, pkd_mat)

        grid = ((np.arange(160) + 0.5) * 200.0 / 160.0) * s
        gx, gy = np.meshgrid(grid, grid)
        xy = np.column_stack((gx.ravel(), gy.ravel()))
        internal = list(nodes[2:])
        c0 = np.column_stack((xy, np.broadcast_to([tots_scaled[k] for k in internal], (xy.shape[0], len(internal)))))
        free, _ = solve_eq_pos_with_jac(c0, kd_real_nM, max_newton=50)
        vals = eval_readouts(free, parse_readouts(nodes, kd_real_nM, readouts))
        out_a, out_b = vals[:, 0], vals[:, 1]
        tgt_cls = banana_band_labels_pm(xy / s, bands=3)
        pred_cls = np.where(out_b > out_a, 1, -1).astype(int)
        grid_acc = float(np.mean(tgt_cls == pred_cls))

        if include_grid:
            write_grid_sheet(
                wb,
                headers=["X_nM", "Y_nM", "Target_Class", "Output_Free_A_nM", "Output_Free_B_nM", "Pred_Class (B>A)"],
                columns=[xy[:, 0], xy[:, 1], tgt_cls, out_a, out_b, pred_cls],
            )

        out_path = out_dir / "banana.xlsx"
        wb.save(out_path)
        exported += 1
        print(f"[ok] {out_path} (Banana, s={s:g}, N={len(nodes)}, GridAcc={grid_acc:.2%})")
    else:
        print(f"[skip] missing {ban_path}")

    return exported


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export clean 3-sheet per-system Excel workbooks matching Figure 2 and Figure 3."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/supplement_per_gate"))
    parser.add_argument("--design-id", type=str, default=None, help="Optional override design ID for all gates.")
    parser.add_argument("--picks-json", type=Path, default=None, help="JSON mapping {gate_name: design_id}.")
    parser.add_argument("--pick", action="append", default=[], help="Per-gate override, e.g. --pick and_5node=D02")
    parser.add_argument("--no-adam", action="store_true", help="Ignore ADAM-tuned c0.")
    parser.add_argument("--no-fraction", action="store_true", help="Omit Output_Free_Frac column on Truth_Table.")
    parser.add_argument("--include-ortho2", action="store_true", help="Also include ortho2_6node.")
    parser.add_argument("--only-gates", action="store_true", help="Export only logic gates (Fig. 2).")
    parser.add_argument("--only-nonlinear", action="store_true", help="Export only 2D + Banana (Fig. 3).")
    parser.add_argument("--cubic-5mer", action="store_true", help="Use 5mer cubic instead of 4mer cubic.")
    parser.add_argument("--no-2d-grid", action="store_true", help="Omit Decision_Grid sheet for 2D/Banana.")
    args = parser.parse_args()

    picks: Dict[str, str] = {}
    if args.picks_json is not None:
        picks.update(json.loads(args.picks_json.read_text(encoding="utf-8")))
    for item in args.pick:
        if "=" not in item:
            raise SystemExit(f"Invalid --pick '{item}', expected gate=D02")
        g_name, d_id = item.split("=", 1)
        picks[g_name.strip()] = d_id.strip()

    n_gates = 0
    n_nonlin = 0
    if not args.only_nonlinear:
        n_gates = export_gates(
            results_dir=args.results_dir,
            out_dir=args.out_dir / "gates",
            picks=picks,
            default_design_id=args.design_id,
            use_adam=not args.no_adam,
            include_fraction=not args.no_fraction,
            include_ortho2=args.include_ortho2,
        )
    if not args.only_gates:
        n_nonlin = export_nonlinear(
            results_dir=args.results_dir,
            out_dir=args.out_dir / "nonlinear",
            cubic_5mer=args.cubic_5mer,
            include_grid=not args.no_2d_grid,
        )

    print(f"Done: exported {n_gates} gate files and {n_nonlin} nonlinear files into {args.out_dir}")


if __name__ == "__main__":
    main()
