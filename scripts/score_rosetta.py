import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
import time
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
import pyrosetta
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_SFXN = None
_RELAX = None


def _init_worker() -> None:
    global _SFXN, _RELAX
    pyrosetta.init("-mute all -ignore_unrecognized_res -ex1 -ex2")
    _SFXN = pyrosetta.get_fa_scorefxn()
    _RELAX = pyrosetta.rosetta.protocols.relax.FastRelax(_SFXN, 1)


def cif_to_pdb(cif_path: Path, pdb_path: Path) -> None:
    st = gemmi.read_structure(str(cif_path))
    st.write_pdb(str(pdb_path))


def _run_iam_jump(pose, jump: int, sfxn) -> dict:
    p = pose.clone()
    iam = pyrosetta.rosetta.protocols.analysis.InterfaceAnalyzerMover(jump, False, sfxn, True, False, True)
    if hasattr(iam, "set_compute_interface_sc"):
        iam.set_compute_interface_sc(True)
    iam.apply(p)
    return dict(p.scores)


def _run_iam_str(pose, iface_str: str, sfxn) -> dict:
    p = pose.clone()
    iam = pyrosetta.rosetta.protocols.analysis.InterfaceAnalyzerMover(iface_str, False, sfxn, True, False, True)
    if hasattr(iam, "set_compute_interface_sc"):
        iam.set_compute_interface_sc(True)
    iam.apply(p)
    return dict(p.scores)


def _score_one_job(task):
    job_id, cif_path_str, skip_existing, tmp_dir_str, rel_dir_str = task
    global _SFXN, _RELAX
    if _SFXN is None:
        _init_worker()

    cif_path = Path(cif_path_str)
    if not cif_path.exists():
        return None

    pdb_in = Path(tmp_dir_str) / f"{job_id}.pdb"
    pdb_rel = Path(rel_dir_str) / f"{job_id}_relaxed.pdb"

    pre_total_score = np.nan
    pre_fa_rep = np.nan
    relax_ca_rmsd = np.nan

    if skip_existing and pdb_rel.exists():
        pose = pyrosetta.pose_from_pdb(str(pdb_rel))
        n_chains = pose.num_chains()
        if n_chains < 2:
            return None
        if pdb_in.exists():
            pose_in = pyrosetta.pose_from_pdb(str(pdb_in))
            pre_total_score = float(_SFXN(pose_in))
            pre_fa_rep = float(pose_in.energies().total_energies()[pyrosetta.rosetta.core.scoring.fa_rep])
            try:
                relax_ca_rmsd = float(pyrosetta.rosetta.core.scoring.CA_rmsd(pose_in, pose))
            except Exception:
                pass
    else:
        cif_to_pdb(cif_path, pdb_in)
        pose_in = pyrosetta.pose_from_pdb(str(pdb_in))
        n_chains = pose_in.num_chains()
        if n_chains < 2:
            return None
        pre_total_score = float(_SFXN(pose_in))
        pre_fa_rep = float(pose_in.energies().total_energies()[pyrosetta.rosetta.core.scoring.fa_rep])
        pose = pose_in.clone()
        _RELAX.apply(pose)
        pose.dump_pdb(str(pdb_rel))
        try:
            relax_ca_rmsd = float(pyrosetta.rosetta.core.scoring.CA_rmsd(pose_in, pose))
        except Exception:
            pass

    total_score = float(_SFXN(pose))
    energies = pose.energies().total_energies()
    fa_elec = float(energies[pyrosetta.rosetta.core.scoring.fa_elec])
    fa_sol = float(energies[pyrosetta.rosetta.core.scoring.fa_sol])
    fa_rep = float(energies[pyrosetta.rosetta.core.scoring.fa_rep])
    hbond_sc = float(energies[pyrosetta.rosetta.core.scoring.hbond_sc])

    if n_chains == 2:
        iface = "A_B"
        sc = _run_iam_jump(pose, 1, _SFXN)
        trimer_worst_iface = ""
    else:
        # Score all 3 single-helix extractions (A_BC, B_AC, C_AB) and report the weakest link
        ch_letters = [pose.pdb_info().chain(pose.chain_begin(i)) for i in range(1, 4)]
        iface_strs = [
            f"{ch_letters[0]}_{ch_letters[1]}{ch_letters[2]}",
            f"{ch_letters[1]}_{ch_letters[0]}{ch_letters[2]}",
            f"{ch_letters[2]}_{ch_letters[0]}{ch_letters[1]}",
        ]
        cand_scs = []
        for istr in iface_strs:
            try:
                cand_scs.append((istr, _run_iam_str(pose, istr, _SFXN)))
            except Exception:
                pass
        if cand_scs:
            # Weakest extraction = highest (least negative) dG_separated
            trimer_worst_iface, sc_weak = max(
                cand_scs,
                key=lambda kv: float(kv[1].get("dG_separated", 999.0)) if np.isfinite(kv[1].get("dG_separated", np.nan)) else 999.0,
            )
            sc = dict(sc_weak)
            for k_min in ("packstat", "sc_value"):
                vals = [float(v[k_min]) for _, v in cand_scs if np.isfinite(v.get(k_min, np.nan))]
                if vals:
                    sc[k_min] = min(vals)
            uns_vals = [float(v["delta_unsatHbonds"]) for _, v in cand_scs if np.isfinite(v.get("delta_unsatHbonds", np.nan))]
            if uns_vals:
                sc["delta_unsatHbonds"] = max(uns_vals)
            iface = trimer_worst_iface
        else:
            iface = "AB_C"
            trimer_worst_iface = "AB_C"
            sc = _run_iam_jump(pose, 2, _SFXN)

    return {
        "job_id": job_id,
        "interface_checked": iface,
        "trimer_worst_iface": trimer_worst_iface,
        "pre_total_score": pre_total_score,
        "pre_fa_rep": pre_fa_rep,
        "total_score": total_score,
        "fa_elec": fa_elec,
        "fa_sol": fa_sol,
        "fa_rep": fa_rep,
        "hbond_sc": hbond_sc,
        "relax_ca_rmsd": relax_ca_rmsd,
        "dG_separated": sc.get("dG_separated", np.nan),
        "dG_per_SASA100": sc.get("dG_separated/dSASAx100", np.nan),
        "dSASA_int": sc.get("dSASA_int", np.nan),
        "dSASA_hphobic": sc.get("dSASA_hphobic", np.nan),
        "dSASA_polar": sc.get("dSASA_polar", np.nan),
        "hbonds_int": sc.get("hbonds_int", np.nan),
        "delta_unsatHbonds": sc.get("delta_unsatHbonds", np.nan),
        "packstat": sc.get("packstat", np.nan),
        "sc_value": sc.get("sc_value", np.nan),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--boltz-summary", type=Path, default=ROOT / "results" / "boltz_3d_summary.csv")
    parser.add_argument("--manifest", type=Path, default=ROOT / "results" / "3d_inputs" / "manifest.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "rosetta")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "rosetta_3d_summary.csv")
    parser.add_argument("--workers", type=int, default=12, help="Parallel PyRosetta worker processes.")
    parser.add_argument("--skip-existing", action="store_true", help="Resume from existing CSV and relaxed PDBs.")
    args = parser.parse_args()

    boltz_df = pd.read_csv(args.boltz_summary)
    manifest = pd.read_csv(args.manifest)
    ctrl_meta = manifest[manifest["exp_log10_kd"].notna()][["job_id", "exp_log10_kd"]].drop_duplicates("job_id")

    tmp_dir = args.out_dir / "tmp_pdb"
    rel_dir = args.out_dir / "relaxed_pdb"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rel_dir.mkdir(parents=True, exist_ok=True)

    rosetta_cols = [
        "job_id", "interface_checked", "trimer_worst_iface", "pre_total_score", "pre_fa_rep",
        "total_score", "fa_elec", "fa_sol", "fa_rep", "hbond_sc", "relax_ca_rmsd",
        "dG_separated", "dG_per_SASA100", "dSASA_int", "dSASA_hphobic", "dSASA_polar",
        "hbonds_int", "delta_unsatHbonds", "packstat", "sc_value",
    ]
    done_map = {}
    if args.skip_existing and args.out.exists():
        prev_df = pd.read_csv(args.out)
        keep_cols = [c for c in rosetta_cols if c in prev_df.columns]
        for _, prow in prev_df[keep_cols].dropna(subset=["dG_separated"]).iterrows():
            done_map[str(prow["job_id"])] = prow.to_dict()

    boltz_cols = [c for c in [
        "job_id", "category", "iptm", "min_pair_iptm", "plddt", "ipde",
        "min_Asn_CA", "C_to_AB_contacts", "min_pair_contacts_45A", "weakest_chain_contacts",
        "axial_shift_res", "best_3d_shift", "max_pair_inter_pae", "frac_par_samples",
    ] if c in boltz_df.columns]

    def _flush_csv(cur_rows):
        if not cur_rows:
            return pd.DataFrame()
        out_df = (
            pd.DataFrame(cur_rows)
            .merge(boltz_df[boltz_cols], on="job_id", how="left")
            .merge(ctrl_meta, on="job_id", how="left")
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(args.out, index=False)
        return out_df

    rows = []
    tasks = []
    for _, row in boltz_df.iterrows():
        jid = str(row["job_id"])
        if jid in done_map:
            rows.append(done_map[jid])
        else:
            tasks.append((jid, str(row["cif_path"]), bool(args.skip_existing), str(tmp_dir), str(rel_dir)))

    t0 = time.time()
    n_tasks = len(tasks)
    print(f"Scoring {n_tasks} jobs with {args.workers} workers ({len(rows)} cached)...", flush=True)

    if n_tasks > 0:
        if args.workers <= 1:
            _init_worker()
            for idx, t in enumerate(tasks, 1):
                rec = _score_one_job(t)
                if rec is not None:
                    rows.append(rec)
                    print(
                        f"[{idx:3d}/{n_tasks}] {rec['job_id']:38s} | dG={rec['dG_separated']:7.2f} | "
                        f"unsat={rec['delta_unsatHbonds']:4.1f} | sc={rec['sc_value']:.2f} | "
                        f"rmsd={rec['relax_ca_rmsd']:.2f} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )
                if idx % 20 == 0:
                    _flush_csv(rows)
        else:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
                futs = [ex.submit(_score_one_job, t) for t in tasks]
                for idx, fut in enumerate(as_completed(futs), 1):
                    rec = fut.result()
                    if rec is not None:
                        rows.append(rec)
                        print(
                            f"[{idx:3d}/{n_tasks}] {rec['job_id']:38s} | dG={rec['dG_separated']:7.2f} | "
                            f"unsat={rec['delta_unsatHbonds']:4.1f} | sc={rec['sc_value']:.2f} | "
                            f"rmsd={rec['relax_ca_rmsd']:.2f} ({time.time() - t0:.1f}s)",
                            flush=True,
                        )
                    if idx % 20 == 0:
                        _flush_csv(rows)

    res_df = _flush_csv(rows)
    if res_df.empty:
        print("No Rosetta scores generated.")
        return

    ctrl = res_df[res_df["exp_log10_kd"].notna()]
    if len(ctrl) >= 4:
        print("\nControl correlations:")
        for col in ["dG_separated", "dG_per_SASA100", "hbonds_int", "sc_value"]:
            sub = ctrl[[col, "exp_log10_kd"]].dropna()
            if len(sub) >= 4:
                r_v, _ = stats.pearsonr(sub[col], sub["exp_log10_kd"])
                rho_v, _ = stats.spearmanr(sub[col], sub["exp_log10_kd"])
                print(f"  {col:18s}: r={r_v:+.3f} | rho={rho_v:+.3f}")

    print(f"\nSaved {len(res_df)} rows to {args.out}")


if __name__ == "__main__":
    main()
