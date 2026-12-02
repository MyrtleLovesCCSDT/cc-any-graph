"""3D Boltz-2 + PyRosetta physical scorecard for graph, 2D boundary, and Banana designs."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.circuit_eq import evaluate_curve, evaluate_truth_table
from src.graph_design import _parse_config


def _load_source_spec(path: Path, is_report: bool) -> dict:
    with open(path, "r") as f:
        obj = json.load(f)
    if not is_report:
        parsed = _parse_config(obj["config"], allow_5mer=True)
        return {
            "name": parsed["name"],
            "is_report": False,
            "mode": parsed["mode"],
            "node_names": parsed["node_names"],
            "edges": parsed["edges"],
            "target_pairs": parsed["target_pairs"],
            "ignored_pairs": parsed["ignored_pairs"],
            "hierarchies": parsed["hierarchies"],
            "observables": parsed["observables"],
            "designs": obj["designs"],
        }

    names = list(obj["nodes"])
    n_idx = {nm: i for i, nm in enumerate(names)}
    edges_raw = obj["edges"]
    edge_strs = list(edges_raw.keys()) if isinstance(edges_raw, dict) else list(edges_raw)
    edges = []
    target_pairs = set()
    for pair in edge_strs:
        u, v = n_idx[pair[0]], n_idx[pair[1]]
        u2, v2 = min(u, v), max(u, v)
        if (u2, v2) not in target_pairs:
            target_pairs.add((u2, v2))
            edges.append({"u": u2, "v": v2, "u_name": names[u2], "v_name": names[v2]})

    mc_med = np.nan
    if isinstance(obj.get("mc_uniform_val"), dict):
        mc_med = obj["mc_uniform_val"].get("MC_Acc_med", np.nan)
    elif isinstance(obj.get("fitted_metrics"), dict):
        mc_med = obj["fitted_metrics"].get("accuracy", np.nan)

    des_obj = {
        "design_id": "D01",
        "seqs": obj["seqs"],
        "pkd_matrix": obj["pkd_matrix"],
        "c0_uM": [],
        "metrics": {"MC_Pass_rate": mc_med},
    }
    return {
        "name": path.parent.name,
        "is_report": True,
        "mode": "banana" if "topology" in obj else "boundary_2d",
        "node_names": names,
        "edges": edges,
        "target_pairs": target_pairs,
        "ignored_pairs": set(),
        "hierarchies": [],
        "observables": [],
        "designs": [des_obj],
    }


def _score_one_spec(spec: dict, man: pd.DataFrame, ros_idx: dict, cdf: pd.DataFrame, ref_homo_dg, args) -> List[dict]:
    names = spec["node_names"]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    design_lookup = {d["design_id"]: d for d in spec["designs"]}
    has_calib = len(cdf) >= 3
    if has_calib:
        sl_ros, in_ros, r_ros, _, _ = stats.linregress(cdf["dG"], cdf["exp_log10Kd"])
        rho_ros, _ = stats.spearmanr(cdf["dG"], cdf["exp_log10Kd"])
    else:
        sl_ros = in_ros = r_ros = rho_ros = np.nan

    des_man = man[man["design_id"] != "CTRL"].copy()
    if "circuit" in des_man.columns:
        des_man = des_man[des_man["circuit"] == spec["name"]]
    if des_man.empty:
        print(f"No manifest entries for {spec['name']}; skipping.")
        return []

    master = []
    for dtag, grp in des_man.groupby("design_id", sort=False):
        if dtag not in design_lookup:
            continue
        des_obj = design_lookup[dtag]
        pkd_1d = np.array(des_obj["pkd_matrix"], dtype=float)

        def _seq_len(idx: int) -> int:
            return len(str(des_obj["seqs"][names[idx]]).strip().lstrip("-"))

        def _reg_offset(idx: int) -> int:
            raw_s = str(des_obj["seqs"][names[idx]]).strip()
            if raw_s.startswith("-"):
                return max(0, (len(raw_s) - len(raw_s.lstrip("-"))) - 1)
            return 4 if (len(raw_s) == 24 and raw_s.startswith("L")) else 0

        def _pair_sum_len(k: Tuple[int, int]) -> int:
            return _seq_len(k[0]) + _seq_len(k[1])

        pair_data: Dict[Tuple[int, int], Dict[str, float]] = {}
        trimer_rows = []
        expected_jids = set(grp["job_id"].astype(str))
        expected_trimer_jids = set(grp[grp["pair_type"] == "trimer"]["job_id"].astype(str))
        found_jids = set()

        for _, mr in grp.iterrows():
            jid = str(mr["job_id"])
            if jid not in ros_idx:
                continue
            found_jids.add(jid)
            rdat = ros_idx[jid]
            ptype = str(mr.get("pair_type", ""))
            if ptype == "trimer":
                u_i = name_to_idx.get(str(mr.get("u", "")), -1)
                v_i = name_to_idx.get(str(mr.get("v", "")), -1)
                w_i = name_to_idx.get(str(mr.get("w", "")), -1)
                trimer_rows.append((str(mr["role"]), u_i, v_i, w_i, rdat))
            elif str(mr["u"]) in name_to_idx and str(mr["v"]) in name_to_idx:
                u = name_to_idx[str(mr["u"])]
                v = name_to_idx[str(mr["v"])]
                rdat_c = dict(rdat)
                rdat_c["_expected_3d_shift"] = float(_reg_offset(u) - _reg_offset(v))
                pair_data[(min(u, v), max(u, v))] = rdat_c

        if not pair_data:
            continue

        pair_dg = {k: float(v["dG_separated"]) for k, v in pair_data.items() if pd.notna(v.get("dG_separated"))}
        pair_sasa = {k: float(v["dG_per_SASA100"]) for k, v in pair_data.items() if pd.notna(v.get("dG_per_SASA100"))}
        all_targets_present = all((ed["u"], ed["v"]) in pair_dg for ed in spec["edges"])
        all_hiers_present = all((h["su"], h["sv"]) in pair_dg and (h["wu"], h["wv"]) in pair_dg for h in spec["hierarchies"])
        complete_3d = bool(all_targets_present and all_hiers_present and expected_jids.issubset(found_jids))

        fail_reasons: List[str] = []
        if not complete_3d:
            fail_reasons.append("INCOMPLETE_3D")

        target_unsats, target_packs, target_scs, target_rmsds, target_same_chgs = [], [], [], [], []
        anti_targets = 0
        strong_target_keys = []
        for ed in spec["edges"]:
            key = (ed["u"], ed["v"])
            ename = f"{ed['u_name']}:{ed['v_name']}"
            rdat = pair_data.get(key)
            if rdat is None:
                continue
            pred_pkd = float(pkd_1d[ed["u"], ed["v"]])
            is_weak_designed = spec["is_report"] and (pred_pkd < args.weak_report_pkd)
            if not is_weak_designed and key in pair_dg:
                strong_target_keys.append(key)

            cos_v = rdat.get("cos_AB")
            iptm_v = rdat.get("iptm")
            hel_v = rdat.get("helix_frac")
            asn_v = rdat.get("min_Asn_CA")
            uns_v = rdat.get("delta_unsatHbonds")
            pck_v = rdat.get("packstat")
            sc_v = rdat.get("sc_value")
            sh_v = rdat.get("best_3d_shift")
            rmsd_v = rdat.get("relax_ca_rmsd")
            schg_v = rdat.get("same_chg_close")

            if pd.notna(cos_v) and float(cos_v) < args.min_cos_ab:
                anti_targets += 1
                fail_reasons.append(f"ANTI({ename}={float(cos_v):.2f})")
            if (not is_weak_designed) and pd.notna(iptm_v) and float(iptm_v) < args.min_target_iptm:
                fail_reasons.append(f"LOW_IPTM({ename}={float(iptm_v):.2f})")
            if pd.notna(hel_v) and float(hel_v) < args.min_helix_frac:
                fail_reasons.append(f"LOW_HELIX({ename}={float(hel_v):.2f})")
            exp_sh = float(rdat.get("_expected_3d_shift", 0.0))
            if (not is_weak_designed) and pd.notna(sh_v) and abs(float(sh_v) - exp_sh) > args.max_3d_shift:
                fail_reasons.append(f"SLIP3D({ename}={float(sh_v):+.0f},exp={exp_sh:+.0f})")
            if (not is_weak_designed) and pd.notna(asn_v) and float(asn_v) > args.max_asn_ca:
                fail_reasons.append(f"BAD_ASN({ename}={float(asn_v):.1f})")
            if pd.notna(rmsd_v):
                target_rmsds.append(float(rmsd_v))
                if float(rmsd_v) > args.max_relax_rmsd:
                    fail_reasons.append(f"HIGH_RMSD({ename}={float(rmsd_v):.2f})")
            if pd.notna(uns_v):
                target_unsats.append(float(uns_v))
                if float(uns_v) > args.max_dimer_unsat:
                    fail_reasons.append(f"UNSAT({ename}={float(uns_v):.0f})")
            if pd.notna(pck_v):
                target_packs.append(float(pck_v))
                if float(pck_v) < args.min_target_pack:
                    fail_reasons.append(f"LOW_PACK({ename}={float(pck_v):.3f})")
            if pd.notna(sc_v):
                target_scs.append(float(sc_v))
                if float(sc_v) < args.min_target_sc:
                    fail_reasons.append(f"LOW_SC({ename}={float(sc_v):.2f})")
            if pd.notna(schg_v):
                schg_val = int(round(float(schg_v)))
                target_same_chgs.append(schg_val)
                if (not is_weak_designed) and schg_val > args.max_target_same_chg:
                    fail_reasons.append(f"SAME_CHG({ename}={schg_val})")

        target_keys = [(ed["u"], ed["v"]) for ed in spec["edges"] if (ed["u"], ed["v"]) in pair_dg]
        ref_target_keys = strong_target_keys if strong_target_keys else target_keys
        off_keys = [(u, v) for (u, v) in pair_dg if u != v and (u, v) not in spec["target_pairs"] and (u, v) not in spec["ignored_pairs"]]
        homo_keys = [(u, v) for (u, v) in pair_dg if u == v and (u, v) not in spec["target_pairs"]]

        weak_t_key = max(ref_target_keys, key=lambda k: pair_dg[k]) if ref_target_keys else None
        best_off_key = min(off_keys, key=lambda k: pair_dg[k]) if off_keys else None
        best_homo_key = min(homo_keys, key=lambda k: pair_dg[k]) if homo_keys else None

        weakest_target_dg = pair_dg[weak_t_key] if weak_t_key else np.nan
        best_off_dg = pair_dg[best_off_key] if best_off_key else np.nan
        best_homo_dg = pair_dg[best_homo_key] if best_homo_key else np.nan

        weak_t_sasa = max([pair_sasa[k] for k in ref_target_keys if k in pair_sasa], default=np.nan)
        best_off_sasa = min([pair_sasa[k] for k in off_keys if k in pair_sasa], default=np.nan)
        best_homo_sasa = min([pair_sasa[k] for k in homo_keys if k in pair_sasa], default=np.nan)

        gap_sasa_off = (best_off_sasa - weak_t_sasa) if (pd.notna(best_off_sasa) and pd.notna(weak_t_sasa)) else np.nan
        gap_sasa_homo = (best_homo_sasa - weak_t_sasa) if (pd.notna(best_homo_sasa) and pd.notna(weak_t_sasa)) else np.nan

        max_target_unsat = max(target_unsats) if target_unsats else np.nan
        min_target_pack = min(target_packs) if target_packs else np.nan
        min_target_sc = min(target_scs) if target_scs else np.nan
        max_target_rmsd = max(target_rmsds) if target_rmsds else np.nan
        max_target_same_chg = max(target_same_chgs) if target_same_chgs else np.nan

        hier_gaps = []
        for h in spec["hierarchies"]:
            ks, kw = (h["su"], h["sv"]), (h["wu"], h["wv"])
            if ks in pair_dg and kw in pair_dg:
                hier_gaps.append(pair_dg[kw] - pair_dg[ks])
        min_hier_gap = min(hier_gaps) if hier_gaps else np.nan

        gap_target_off = (best_off_dg - weakest_target_dg) if (pd.notna(best_off_dg) and pd.notna(weakest_target_dg)) else np.nan
        gap_target_homo = (best_homo_dg - weakest_target_dg) if (pd.notna(best_homo_dg) and pd.notna(weakest_target_dg)) else np.nan

        if spec["hierarchies"] and (pd.isna(min_hier_gap) or min_hier_gap < args.min_gap_hier):
            fail_reasons.append(f"HIER_GAP({min_hier_gap:.1f})")

        if not spec["is_report"]:
            if off_keys:
                same_len_off = weak_t_key and best_off_key and abs(_pair_sum_len(best_off_key) - _pair_sum_len(weak_t_key)) <= 4
                if pd.notna(gap_sasa_off):
                    if gap_sasa_off < args.min_gap_sasa:
                        fail_reasons.append(f"OFF_SASA({gap_sasa_off:+.2f})")
                    elif same_len_off and gap_target_off < args.min_gap_off:
                        fail_reasons.append(f"OFF_GAP({gap_target_off:.1f})")
                elif pd.isna(gap_target_off) or gap_target_off < args.min_gap_off:
                    fail_reasons.append(f"OFF_GAP({gap_target_off:.1f})")

            if homo_keys:
                same_len_homo = weak_t_key and best_homo_key and abs(_pair_sum_len(best_homo_key) - _pair_sum_len(weak_t_key)) <= 4
                if pd.notna(gap_sasa_homo):
                    if gap_sasa_homo < args.min_gap_sasa:
                        fail_reasons.append(f"HOMO_SASA({gap_sasa_homo:+.2f})")
                    elif same_len_homo and gap_target_homo < args.min_gap_homo:
                        fail_reasons.append(f"HOMO_GAP({gap_target_homo:.1f})")
                elif pd.isna(gap_target_homo) or gap_target_homo < args.min_gap_homo:
                    fail_reasons.append(f"HOMO_GAP({gap_target_homo:.1f})")

        # Off-target / homodimer high-confidence well-packed trap check (for all modes)
        for u, v in off_keys + homo_keys:
            rdat = pair_data[(u, v)]
            dg = pair_dg[(u, v)]
            sdg = pair_sasa.get((u, v), np.nan)
            lmax = max(_seq_len(u), _seq_len(v))
            iptm_v = rdat.get("iptm")
            sc_v = rdat.get("sc_value")
            asn_v = rdat.get("min_Asn_CA")
            uns_v = rdat.get("delta_unsatHbonds")
            schg_v = rdat.get("same_chg_close")
            sasa_hot = pd.isna(sdg) or (sdg <= args.max_5mer_sasa_dg)
            phys_clean = (
                (pd.isna(asn_v) or float(asn_v) <= args.max_asn_ca)
                and (pd.isna(uns_v) or float(uns_v) <= args.max_dimer_unsat)
                and (pd.isna(schg_v) or int(round(float(schg_v))) <= args.max_target_same_chg)
            )
            if (
                lmax >= 32
                and dg <= args.max_5mer_nontarget_dg
                and sasa_hot
                and phys_clean
                and (pd.isna(iptm_v) or float(iptm_v) >= 0.85)
                and (pd.isna(sc_v) or float(sc_v) >= 0.80)
            ):
                tag_nt = f"{names[u]}:{names[v]}" if u != v else f"homo_{names[u]}"
                fail_reasons.append(f"5MER_TRAP({tag_nt}={dg:.1f},{sdg:.2f})")

        if not expected_trimer_jids.issubset(found_jids):
            trimer_safe = False
            fail_reasons.append("MISSING_TRIMERS")
        else:
            trimer_traps = []
            for trole, u_i, v_i, w_i, rdat in trimer_rows:
                min_p_cont = rdat.get("min_pair_contacts_45A")
                c_cont = rdat.get("C_to_AB_contacts")
                m_piptm = rdat.get("min_pair_iptm")
                max_ppae = rdat.get("max_pair_inter_pae")
                t_dg = rdat.get("dG_separated")
                t_unsat = rdat.get("delta_unsatHbonds")
                t_pack = rdat.get("packstat")
                t_sc = rdat.get("sc_value")
                if any(pd.isna(v) for v in (c_cont, m_piptm, t_unsat, t_pack, t_sc)):
                    trimer_traps.append(True)
                    fail_reasons.append(f"TRIMER_NAN({trole})")
                    continue
                contacts_ok = (float(min_p_cont) >= args.min_trimer_pair_contacts) if pd.notna(min_p_cont) else (float(c_cont) >= args.min_trimer_contacts)
                pae_ok = (float(max_ppae) <= args.max_trimer_pair_pae) if pd.notna(max_ppae) else True
                dg_ok = (float(t_dg) <= args.max_trimer_dg) if pd.notna(t_dg) else True
                assembled = contacts_ok and pae_ok and (float(m_piptm) >= args.min_trimer_iptm)
                clean_core = (
                    dg_ok
                    and (float(t_unsat) <= args.max_clean_trimer_unsat)
                    and (float(t_pack) >= args.min_clean_trimer_pack)
                    and (float(t_sc) >= args.min_clean_trimer_sc)
                )

                # Obligate homotrimer check: AA dimer fails (<0.75) while AAA trimer assembles tightly (>=0.85, PAE<=3.5)
                obligate_homo = False
                if u_i >= 0 and u_i == v_i == w_i and (u_i, u_i) in pair_data and (u_i, u_i) not in spec["target_pairs"]:
                    homo_iptm = pair_data[(u_i, u_i)].get("iptm")
                    pae_tight = (float(max_ppae) <= args.homotrimer_max_pae) if pd.notna(max_ppae) else True
                    if (
                        pd.notna(homo_iptm)
                        and float(homo_iptm) < args.homotrimer_dimer_iptm_max
                        and float(m_piptm) >= args.homotrimer_min_iptm
                        and pae_tight
                        and contacts_ok
                        and dg_ok
                    ):
                        obligate_homo = True

                if (assembled and clean_core) or obligate_homo:
                    trimer_traps.append(True)
                    tag = f"{trole}_obligate" if obligate_homo and not (assembled and clean_core) else trole
                    fail_reasons.append(f"TRIMER_TRAP({tag})")
                else:
                    trimer_traps.append(False)
            trimer_safe = not any(trimer_traps)

        eq_3d_metric, eq_3d_fold_or_r2 = np.nan, np.nan
        if has_calib and spec["mode"] in ("truth_table", "curve") and spec["observables"]:
            c0_m = np.array(des_obj["c0_uM"], dtype=float) * 1e-6
            log10_kd_3d = -np.array(des_obj["pkd_matrix"], dtype=float)
            for (u, v), dg in pair_dg.items():
                l10 = float(sl_ros * dg + in_ros)
                log10_kd_3d[u, v] = l10
                log10_kd_3d[v, u] = l10
            kd_3d_m = 10.0 ** np.minimum(log10_kd_3d, -2.0)
            if spec["mode"] == "truth_table":
                deltas, folds = [], []
                for obs in spec["observables"]:
                    tt = evaluate_truth_table(kd_3d_m, c0_m, obs["obj"], obs["targets"])
                    deltas.append(tt["Delta"])
                    folds.append(tt["Fold"])
                eq_3d_metric, eq_3d_fold_or_r2 = float(min(deltas)), float(min(folds))
            else:
                rmses, r2s = [], []
                for obs in spec["observables"]:
                    cv = evaluate_curve(kd_3d_m, c0_m, obs["obj"], obs["targets"], affine_fit=obs["affine_fit"])
                    rmses.append(cv["RMSE"])
                    r2s.append(cv["R2"])
                eq_3d_metric, eq_3d_fold_or_r2 = float(max(rmses)), float(min(r2s))

        passed_3d = len(fail_reasons) == 0
        mc_val = des_obj["metrics"].get("MC_Pass_rate", 0.0)
        mc_clean = float(mc_val) if (mc_val is not None and np.isfinite(mc_val)) else 0.0
        score_3d = (
            15.0 * (gap_sasa_off if pd.notna(gap_sasa_off) else 0.0)
            + 15.0 * (gap_sasa_homo if pd.notna(gap_sasa_homo) else 0.0)
            + 1.0 * (min_hier_gap if pd.notna(min_hier_gap) else 0.0)
            - 2.0 * (max_target_unsat if pd.notna(max_target_unsat) else 0.0)
            + 20.0 * (min_target_sc - 0.80 if pd.notna(min_target_sc) else 0.0)
            + 5.0 * (min_target_pack - 0.50 if pd.notna(min_target_pack) else 0.0)
            + 15.0 * mc_clean
        )

        rec = {
            "Circuit": spec["name"],
            "Mode": spec["mode"],
            "Design_ID": dtag,
            "Passed_3D": passed_3d,
            "Complete_3D": complete_3d,
            "Trimer_Safe": trimer_safe,
            "Anti_Targets": anti_targets,
            "Score_3D": score_3d,
            "1D_MC_or_Acc": des_obj["metrics"].get("MC_Pass_rate", np.nan),
            "Weakest_Target_dG": weakest_target_dg,
            "Best_OffTarget_dG": best_off_dg,
            "Best_Homo_dG": best_homo_dg,
            "Gap_Target_Off_REU": gap_target_off,
            "Gap_Target_Homo_REU": gap_target_homo,
            "Gap_SASA_Off": gap_sasa_off,
            "Gap_SASA_Homo": gap_sasa_homo,
            "Min_Hier_Gap_REU": min_hier_gap,
            "Max_Target_unsatHB": max_target_unsat,
            "Min_Target_pack": min_target_pack,
            "Min_Target_sc": min_target_sc,
            "Max_Target_RMSD": max_target_rmsd,
            "Max_Target_SameChg": max_target_same_chg,
            "Fail_Reasons": "; ".join(fail_reasons) if fail_reasons else "OK",
        }
        if spec["mode"] == "truth_table":
            rec["3D_EQTK_Delta"] = eq_3d_metric
            rec["3D_EQTK_Fold"] = eq_3d_fold_or_r2
        elif spec["mode"] == "curve":
            rec["3D_EQTK_RMSE"] = eq_3d_metric
            rec["3D_EQTK_R2"] = eq_3d_fold_or_r2

        for ed in spec["edges"]:
            rec[f"dG_{ed['u_name']}:{ed['v_name']}"] = pair_dg.get((ed["u"], ed["v"]), np.nan)
        for nm, sq in des_obj["seqs"].items():
            rec[f"{nm}_seq"] = sq
        master.append(rec)

    if not master:
        return []

    mdf = pd.DataFrame(master).sort_values(["Passed_3D", "Score_3D"], ascending=[False, False]).reset_index(drop=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = spec["name"]
    out_csv = args.out_dir / f"{tag}_3d_scorecard.csv"
    mdf.to_csv(out_csv, index=False)

    show_cols = [c for c in [
        "Circuit", "Design_ID", "Passed_3D", "Trimer_Safe", "Anti_Targets",
        "Gap_Target_Off_REU", "Gap_Target_Homo_REU", "Max_Target_unsatHB",
        "Min_Target_pack", "Min_Target_sc", "Max_Target_SameChg", "Max_Target_RMSD", "Fail_Reasons",
    ] if c in mdf.columns]
    print("\n" + mdf[show_cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=150)
    ax = axes[0]
    if has_calib:
        ax.scatter(cdf["dG"], cdf["exp_log10Kd"], s=70, color="#2b8cbe", zorder=4, label="Exp. controls")
        xs = np.linspace(cdf["dG"].min() - 3, cdf["dG"].max() + 3, 50)
        ax.plot(xs, sl_ros * xs + in_ros, "k--", lw=1.2, label=f"r={r_ros:.2f}, rho={rho_ros:.2f}")
    top1 = mdf.iloc[0]
    for ed in spec["edges"]:
        col = f"dG_{ed['u_name']}:{ed['v_name']}"
        if pd.notna(top1.get(col)):
            ax.axvline(top1[col], ls=":", lw=1.5, label=f"{ed['u_name']}:{ed['v_name']} ({top1[col]:.1f})")
    if pd.notna(top1["Best_OffTarget_dG"]):
        ax.axvline(top1["Best_OffTarget_dG"], color="#e41a1c", ls="--", lw=1.5, label=f"Worst off ({top1['Best_OffTarget_dG']:.1f})")
    ax.set_title(f"{tag} | Controls & {top1['Design_ID']} ({'PASS' if top1['Passed_3D'] else 'FAIL'})")
    ax.set_xlabel("Rosetta dG_separated (REU)")
    ax.set_ylabel("Experimental log10(Kd [M])")
    ax.legend(fontsize=7.5)

    ax = axes[1]
    top_k = mdf.head(5)
    x_pos = np.arange(len(top_k))
    ax.bar(x_pos - 0.25, -top_k["Weakest_Target_dG"], width=0.24, color="#1b9e77", label="Weakest target edge")
    if top_k["Best_OffTarget_dG"].notna().any():
        ax.bar(x_pos, -top_k["Best_OffTarget_dG"], width=0.24, color="#e41a1c", label="Strongest off-target")
    if top_k["Best_Homo_dG"].notna().any():
        ax.bar(x_pos + 0.25, -top_k["Best_Homo_dG"], width=0.24, color="#377eb8", label="Strongest homodimer")
    if ref_homo_dg is not None:
        ax.axhline(-ref_homo_dg, color="purple", ls="--", lw=1, label=f"BN4 homo ({ref_homo_dg:.1f})")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(top_k["Design_ID"])
    ax.set_ylabel("-dG_separated (REU, higher = stronger)")
    ax.set_title("Top Candidates: Target vs Off/Homo Gap")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(args.out_dir / f"{tag}_3d_summary.png")
    plt.close(fig)
    return mdf.to_dict(orient="records")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score 3D Rosetta/Boltz physical filters.")
    parser.add_argument("--full-json", type=Path, nargs="*", default=[], help="One or more <name>_full.json paths")
    parser.add_argument("--report-json", type=Path, nargs="*", default=[], help="One or more *_report.json paths (2D/Banana)")
    parser.add_argument("--manifest", type=Path, default=ROOT / "results" / "3d_inputs" / "manifest.csv")
    parser.add_argument("--rosetta-summary", type=Path, default=ROOT / "results" / "rosetta_3d_summary.csv")
    parser.add_argument("--boltz-summary", type=Path, default=ROOT / "results" / "boltz_3d_summary.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "3d_scorecards")
    parser.add_argument("--master-out", type=Path, default=None, help="Optional consolidated CSV across all circuits.")
    # Target dimer structural gates (benchmarked on 37 experimental coiled-coil controls)
    parser.add_argument("--min-cos-ab", type=float, default=0.50)
    parser.add_argument("--min-target-iptm", type=float, default=0.90)
    parser.add_argument("--min-helix-frac", type=float, default=0.85)
    parser.add_argument("--max-3d-shift", type=float, default=2.0)
    parser.add_argument("--max-asn-ca", type=float, default=7.5)
    parser.add_argument("--max-relax-rmsd", type=float, default=2.0)
    parser.add_argument("--max-dimer-unsat", type=float, default=2.0)
    parser.add_argument("--min-target-pack", type=float, default=0.48)
    parser.add_argument("--min-target-sc", type=float, default=0.80)
    parser.add_argument("--max-target-same-chg", type=int, default=2)
    parser.add_argument("--weak-report-pkd", type=float, default=6.3, help="Weak-edge pKd cutoff for 2D/Banana reports.")
    # Non-target / hierarchy Rosetta REU & SASA-normalized gates
    parser.add_argument("--min-gap-hier", type=float, default=-2.0)
    parser.add_argument("--min-gap-off", type=float, default=-2.0)
    parser.add_argument("--min-gap-homo", type=float, default=-2.0)
    parser.add_argument("--min-gap-sasa", type=float, default=-0.15)
    parser.add_argument("--max-5mer-nontarget-dg", type=float, default=-64.0)
    parser.add_argument("--max-5mer-sasa-dg", type=float, default=-3.80)
    # Trimer trap detector (calibrated for 3-chain InterfaceAnalyzerMover + obligate AAA trimers)
    parser.add_argument("--min-trimer-contacts", type=int, default=25)
    parser.add_argument("--min-trimer-pair-contacts", type=int, default=15)
    parser.add_argument("--max-trimer-pair-pae", type=float, default=10.0)
    parser.add_argument("--max-trimer-dg", type=float, default=-10.0)
    parser.add_argument("--min-trimer-iptm", type=float, default=0.70)
    parser.add_argument("--max-clean-trimer-unsat", type=float, default=1.5)
    parser.add_argument("--min-clean-trimer-pack", type=float, default=0.58)
    parser.add_argument("--min-clean-trimer-sc", type=float, default=0.76)
    parser.add_argument("--homotrimer-dimer-iptm-max", type=float, default=-1.0)
    parser.add_argument("--homotrimer-min-iptm", type=float, default=0.85)
    parser.add_argument("--homotrimer-max-pae", type=float, default=3.5)
    args = parser.parse_args()

    if not args.full_json and not args.report_json:
        raise SystemExit("Provide at least one --full-json or --report-json path.")

    man = pd.read_csv(args.manifest)
    ros = pd.read_csv(args.rosetta_summary)
    if args.boltz_summary is not None and args.boltz_summary.exists():
        boltz = pd.read_csv(args.boltz_summary)
        boltz_cols = ["job_id"] + [
            c for c in (
                "iptm", "plddt", "helix_frac", "cos_AB", "min_Asn_CA", "min_pair_iptm",
                "C_to_AB_contacts", "min_pair_contacts_45A", "weakest_chain_contacts",
                "axial_shift_res", "best_3d_shift", "inter_pae", "max_pair_inter_pae",
                "frac_par_samples", "salt_bridges", "same_chg_close",
            )
            if c in boltz.columns and c not in ros.columns
        ]
        if len(boltz_cols) > 1:
            ros = ros.merge(boltz[boltz_cols].drop_duplicates("job_id"), on="job_id", how="left")
    ros_idx = ros.drop_duplicates("job_id").set_index("job_id").to_dict(orient="index")

    ctrl_rows = man[(man["design_id"] == "CTRL") & man["exp_log10_kd"].notna()][["job_id", "role", "exp_log10_kd"]].drop_duplicates("job_id")
    c_data = []
    ref_homo_dg = None
    for _, cr in ctrl_rows.iterrows():
        jid = cr["job_id"]
        if jid in ros_idx and pd.notna(ros_idx[jid].get("dG_separated")):
            dg = float(ros_idx[jid]["dG_separated"])
            c_data.append({"job_id": jid, "role": cr["role"], "exp_log10Kd": float(cr["exp_log10_kd"]), "dG": dg})
            if cr["role"] == "BN4:BN4":
                ref_homo_dg = dg
    cdf = pd.DataFrame(c_data)
    if len(cdf) >= 3:
        _, _, r_ros, _, _ = stats.linregress(cdf["dG"], cdf["exp_log10Kd"])
        rho_ros, _ = stats.spearmanr(cdf["dG"], cdf["exp_log10Kd"])
        print(f"Rosetta controls (n={len(cdf)}): r={r_ros:+.3f}, rho={rho_ros:+.3f}")

    all_rows = []
    for fp in args.full_json:
        all_rows.extend(_score_one_spec(_load_source_spec(fp, is_report=False), man, ros_idx, cdf, ref_homo_dg, args))
    for rp in args.report_json:
        all_rows.extend(_score_one_spec(_load_source_spec(rp, is_report=True), man, ros_idx, cdf, ref_homo_dg, args))

    if args.master_out is not None and all_rows:
        master_df = pd.DataFrame(all_rows)
        summary_cols = [
            "Circuit", "Mode", "Design_ID", "Passed_3D", "Complete_3D", "Trimer_Safe",
            "Anti_Targets", "1D_MC_or_Acc", "Weakest_Target_dG", "Best_OffTarget_dG",
            "Best_Homo_dG", "Gap_Target_Off_REU", "Gap_Target_Homo_REU",
            "Min_Hier_Gap_REU", "Max_Target_unsatHB", "Min_Target_pack",
            "Min_Target_sc", "Max_Target_SameChg", "Max_Target_RMSD", "Fail_Reasons",
        ]
        keep = [c for c in summary_cols if c in master_df.columns]
        args.master_out.parent.mkdir(parents=True, exist_ok=True)
        master_df[keep].to_csv(args.master_out, index=False)
        print(f"\n=== MASTER SCORECARD ({args.master_out}) ===")
        print(master_df[keep].to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
