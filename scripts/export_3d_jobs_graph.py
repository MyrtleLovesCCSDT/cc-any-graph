"""Export Boltz-2 / ColabFold 3D validation jobs for graph, 2D boundary, and Banana designs."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.anchors import ARONSSON_PAIRS, ARONSSON_PEPTIDES, THOMAS_PAIRS, THOMAS_PEPTIDES
from src.graph_design import _parse_config


def _clean_seq(seq: str) -> str:
    return str(seq).strip().lstrip("-")


def _safe_tag(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")


def write_3d_job(out_dir: Path, job_id: str, chains: List[str]) -> None:
    fasta_dir = out_dir / "colabfold_fasta"
    yaml_dir = out_dir / "boltz_yaml"
    fasta_dir.mkdir(parents=True, exist_ok=True)
    yaml_dir.mkdir(parents=True, exist_ok=True)

    clean = [_clean_seq(s) for s in chains]
    with open(fasta_dir / f"{job_id}.fasta", "w") as f:
        f.write(f">{job_id}\n" + ":".join(clean) + "\n")

    chain_ids = ["A", "B", "C", "D"]
    with open(yaml_dir / f"{job_id}.yaml", "w") as f:
        f.write("version: 1\nsequences:\n")
        for cid, seq in zip(chain_ids, clean):
            f.write(f"  - protein:\n      id: {cid}\n      sequence: {seq}\n      msa: empty\n")


def _parse_design_map(items: List[str]) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    for item in items:
        if ":" not in item:
            raise ValueError(f"Invalid --design-map entry '{item}', expected circuit:D02,D05")
        circ, dids = item.split(":", 1)
        out[circ.strip()] = {d.strip() for d in dids.split(",") if d.strip()}
    return out


def _parse_top_n_map(items: List[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for item in items:
        if ":" not in item:
            raise ValueError(f"Invalid --top-n-map entry '{item}', expected circuit:2")
        circ, cnt = item.split(":", 1)
        out[circ.strip()] = int(cnt.strip())
    return out


def _collect_jobs_for_design(
    names: List[str],
    seqs: List[str],
    pkd_mat: np.ndarray,
    target_pairs: Set[Tuple[int, int]],
    ignored_pairs: Set[Tuple[int, int]],
    max_offtargets: int,
    trimer_mode: str,
    max_trimers: int,
) -> List[Tuple[str, str, int, int, int, List[str], float]]:
    n = len(names)
    jobs: List[Tuple[str, str, int, int, int, List[str], float]] = []

    for u, v in sorted(target_pairs):
        role = f"edge_{names[u]}__{names[v]}"
        jobs.append((role, "target_dimer", u, v, -1, [seqs[u], seqs[v]], float(pkd_mat[u, v])))

    for u in range(n):
        if (u, u) in target_pairs:
            continue
        role = f"homo_{names[u]}"
        jobs.append((role, "homodimer", u, u, -1, [seqs[u], seqs[u]], float(pkd_mat[u, u])))

    off_list = []
    for u in range(n):
        for v in range(u + 1, n):
            if (u, v) in target_pairs or (u, v) in ignored_pairs:
                continue
            off_list.append((float(pkd_mat[u, v]), u, v))
    off_list.sort(reverse=True)
    if max_offtargets >= 0:
        off_list = off_list[:max_offtargets]
    for pkd_v, u, v in off_list:
        role = f"off_{names[u]}__{names[v]}"
        jobs.append((role, "off_target", u, v, -1, [seqs[u], seqs[v]], pkd_v))

    if trimer_mode != "none":
        trimer_cands = []
        # Priority 0: homotrimers (AAA) and multi-edge hub/triangle heterotrimers (A:B:C)
        if trimer_mode in ("hubs", "hubs_only"):
            for u in range(n):
                trimer_cands.append((2, float(pkd_mat[u, u]), u, u, u, f"trimer_{names[u]}_{names[u]}_{names[u]}"))
        for u in range(n):
            for v in range(u + 1, n):
                for w in range(v + 1, n):
                    n_edges = int((u, v) in target_pairs) + int((u, w) in target_pairs) + int((v, w) in target_pairs)
                    if n_edges >= 2:
                        top2 = sorted([float(pkd_mat[u, v]), float(pkd_mat[u, w]), float(pkd_mat[v, w])])[1:]
                        trimer_cands.append((1, 0.5 * sum(top2), u, v, w, f"trimer_{names[u]}_{names[v]}_{names[w]}"))
        if trimer_mode in ("targets", "hubs"):
            for u, v in sorted(target_pairs):
                if u != v:
                    trimer_cands.append((0, float(pkd_mat[u, v]), u, u, v, f"trimer_{names[u]}_{names[u]}_{names[v]}"))
                    trimer_cands.append((0, float(pkd_mat[u, v]), u, v, v, f"trimer_{names[u]}_{names[v]}_{names[v]}"))
        trimer_cands.sort(reverse=True)
        if max_trimers >= 0:
            trimer_cands = trimer_cands[:max_trimers]
        for _, pkd_v, u, v, w, role in trimer_cands:
            jobs.append((role, "trimer", u, v, w, [seqs[u], seqs[v], seqs[w]], pkd_v))

    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 3D dimer/trimer jobs from *_full.json and/or *_report.json files.")
    parser.add_argument("--full-json", type=Path, nargs="*", default=[], help="<name>_full.json paths from design_graph.py")
    parser.add_argument("--report-json", type=Path, nargs="*", default=[], help="*_report.json paths from design_2d_boundary.py / design_banana.py")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "3d_inputs")
    parser.add_argument("--top-n", type=int, default=1, help="Default number of top designs per *_full.json circuit.")
    parser.add_argument("--top-n-map", type=str, nargs="*", default=[], help="Per-circuit override for top-n, e.g. xor_4node:2")
    parser.add_argument("--design-map", type=str, nargs="*", default=[], help="Explicit design IDs per circuit, e.g. xor_4node:D01,D02")
    parser.add_argument("--existing-manifest", type=Path, default=None, help="Optional existing manifest.csv to reuse identical chain tuples.")
    parser.add_argument("--max-offtargets", type=int, default=-1, help="Worst 1D off-target heterodimers per design (-1 for all).")
    parser.add_argument("--trimer-mode", type=str, default="hubs", choices=["none", "targets", "hubs", "hubs_only"])
    parser.add_argument("--report-trimer-mode", type=str, default="hubs_only", choices=["none", "targets", "hubs", "hubs_only"])
    parser.add_argument("--max-trimers", type=int, default=-1, help="Max trimer jobs per design (-1 for all).")
    parser.add_argument("--no-controls", action="store_true")
    args = parser.parse_args()

    if not args.full_json and not args.report_json:
        raise SystemExit("Provide at least one --full-json or --report-json path.")

    design_map = _parse_design_map(args.design_map)
    top_n_map = _parse_top_n_map(args.top_n_map)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    seen_jobs: Dict[Tuple[str, ...], str] = {}
    reused_count = 0
    new_count = 0

    if args.existing_manifest is not None and args.existing_manifest.exists():
        old_man = pd.read_csv(args.existing_manifest)
        for _, r in old_man.iterrows():
            if pd.notna(r.get("seqs")) and pd.notna(r.get("job_id")):
                key = tuple(_clean_seq(s) for s in str(r["seqs"]).split(":"))
                seen_jobs.setdefault(key, str(r["job_id"]))

    def _register_jobs(raw_name: str, circ_tag: str, dtag: str, names: List[str], jobs, source_kind: str):
        nonlocal reused_count, new_count
        for role, pair_type, u, v, w, chains, pred_pkd in jobs:
            key = tuple(chains)
            if key not in seen_jobs:
                job_id = _safe_tag(f"{circ_tag}_{dtag}__{role}")
                seen_jobs[key] = job_id
                write_3d_job(args.out_dir, job_id, chains)
                new_count += 1
            else:
                job_id = seen_jobs[key]
                reused_count += 1

            rows.append({
                "job_id": job_id,
                "circuit": raw_name,
                "source_kind": source_kind,
                "design_id": dtag,
                "role": role,
                "pair_type": pair_type,
                "u": names[u],
                "v": names[v],
                "w": names[w] if w >= 0 else "",
                "category": "design",
                "seqs": ":".join(chains),
                "pred_1d_pKd": pred_pkd,
                "exp_log10_kd": np.nan,
            })

    for json_path in args.full_json:
        with open(json_path, "r") as f:
            bundle = json.load(f)
        cfg = bundle["config"]
        parsed = _parse_config(cfg, allow_5mer=True)
        raw_name = parsed["name"]
        circ_name = _safe_tag(raw_name)

        if design_map and (raw_name in design_map or circ_name in design_map):
            wanted = design_map.get(raw_name, design_map.get(circ_name, set()))
            designs = [d for d in bundle["designs"] if d["design_id"] in wanted]
        else:
            k_top = top_n_map.get(raw_name, top_n_map.get(circ_name, args.top_n))
            designs = bundle["designs"][:k_top]

        names = parsed["node_names"]
        target_pairs = parsed["target_pairs"]
        ignored_pairs = parsed["ignored_pairs"]

        for des in designs:
            dtag = des["design_id"]
            seqs = [_clean_seq(des["seqs"][nm]) for nm in names]
            pkd_mat = np.array(des["pkd_matrix"], dtype=float)
            jobs = _collect_jobs_for_design(
                names, seqs, pkd_mat, target_pairs, ignored_pairs,
                args.max_offtargets, args.trimer_mode, args.max_trimers,
            )
            _register_jobs(raw_name, circ_name, dtag, names, jobs, "graph")

    for rpath in args.report_json:
        with open(rpath, "r") as f:
            rep = json.load(f)
        raw_name = rpath.parent.name
        circ_name = _safe_tag(raw_name)
        names = list(rep["nodes"])
        n_idx = {nm: i for i, nm in enumerate(names)}
        edges_raw = rep["edges"]
        edge_strs = list(edges_raw.keys()) if isinstance(edges_raw, dict) else list(edges_raw)
        target_pairs = set()
        for pair in edge_strs:
            u, v = n_idx[pair[0]], n_idx[pair[1]]
            target_pairs.add((min(u, v), max(u, v)))
        seqs = [_clean_seq(rep["seqs"][nm]) for nm in names]
        pkd_mat = np.array(rep["pkd_matrix"], dtype=float)
        src_kind = "banana" if "topology" in rep else "boundary_2d"
        jobs = _collect_jobs_for_design(
            names, seqs, pkd_mat, target_pairs, set(),
            args.max_offtargets, args.report_trimer_mode, args.max_trimers,
        )
        _register_jobs(raw_name, circ_name, "D01", names, jobs, src_kind)

    if not args.no_controls:
        for dataset, pep_dict, pair_list in [
            ("Thomas_2013", THOMAS_PEPTIDES, THOMAS_PAIRS),
            ("Aronsson_2015", ARONSSON_PEPTIDES, ARONSSON_PAIRS),
        ]:
            for p1, p2, _, kd, _ in pair_list:
                if kd is None or kd <= 0:
                    continue
                s1 = _clean_seq(pep_dict[p1][0])
                s2 = _clean_seq(pep_dict[p2][0])
                chains = [s1, s2]
                key = tuple(chains)
                if key not in seen_jobs:
                    job_id = _safe_tag(f"CTRL_{dataset}_{p1}__{p2}")
                    seen_jobs[key] = job_id
                    write_3d_job(args.out_dir, job_id, chains)
                    new_count += 1
                else:
                    job_id = seen_jobs[key]
                    reused_count += 1

                rows.append({
                    "job_id": job_id,
                    "circuit": "CTRL",
                    "source_kind": "control",
                    "design_id": "CTRL",
                    "role": f"{p1}:{p2}",
                    "pair_type": "control",
                    "u": p1,
                    "v": p2,
                    "w": "",
                    "category": dataset,
                    "seqs": ":".join(chains),
                    "pred_1d_pKd": np.nan,
                    "exp_log10_kd": float(np.log10(kd)),
                })

    manifest = pd.DataFrame(rows)
    manifest_path = args.out_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"Exported {new_count} NEW 3D jobs (reused {reused_count}, {len(manifest)} manifest entries) to {args.out_dir}")
    print(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
