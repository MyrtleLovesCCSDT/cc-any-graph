import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.structure_3d import analyze_cif


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--boltz-dir", type=Path, default=ROOT / "results" / "boltz_out")
    parser.add_argument("--manifest", type=Path, default=ROOT / "results" / "3d_inputs" / "manifest.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "boltz_3d_summary.csv")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    meta = manifest[["job_id", "category"]].drop_duplicates("job_id")

    rows = []
    pattern = str(args.boltz_dir / "**" / "confidence_*_model_0.json")
    for jp in sorted(glob.glob(pattern, recursive=True)):
        jp_path = Path(jp)
        with open(jp_path, "r") as f:
            conf = json.load(f)
        folder = jp_path.parent
        job_id = folder.name
        cif_path = folder / f"{job_id}_model_0.cif"
        if not cif_path.exists():
            cifs = sorted(folder.glob("*_model_0.cif"))
            if not cifs:
                continue
            cif_path = cifs[0]

        geom = analyze_cif(cif_path)

        # Multi-sample consistency stats (if diffusion_samples > 1)
        sample_jsons = sorted(folder.glob("confidence_*_model_*.json"))
        sample_iptms = []
        for sj in sample_jsons:
            try:
                with open(sj, "r") as f:
                    sc = json.load(f)
                if "iptm" in sc:
                    sample_iptms.append(float(sc["iptm"]))
            except Exception:
                pass
        sample_cifs = sorted(folder.glob("*_model_*.cif"))
        par_flags = []
        for scif in sample_cifs:
            try:
                g_s = analyze_cif(scif)
                if np.isfinite(g_s.get("cos_AB", np.nan)):
                    par_flags.append(float(g_s["cos_AB"] >= 0.50))
            except Exception:
                pass

        pc = conf.get("pair_chains_iptm", {})
        off_diag_iptm = [
            float(val)
            for k1, sub in pc.items()
            for k2, val in sub.items()
            if k1 != k2
        ]
        min_pair_iptm = min(off_diag_iptm) if off_diag_iptm else np.nan
        max_pair_iptm = max(off_diag_iptm) if off_diag_iptm else np.nan

        inter_pae = np.nan
        min_pair_inter_pae = np.nan
        max_pair_inter_pae = np.nan
        pae_files = sorted(folder.glob("pae_*_model_0.npz"))
        if pae_files:
            try:
                npz = np.load(pae_files[0])
                pae = npz[list(npz.keys())[0]]
                if pae.ndim == 3:
                    pae = pae[0]
                lens = geom["chain_lens"]
                if len(lens) >= 2 and pae.shape[0] >= sum(lens):
                    offsets = np.cumsum([0] + list(lens))
                    pair_paes = []
                    for i in range(len(lens)):
                        for j in range(i + 1, len(lens)):
                            b1 = pae[offsets[i] : offsets[i + 1], offsets[j] : offsets[j + 1]]
                            b2 = pae[offsets[j] : offsets[j + 1], offsets[i] : offsets[i + 1]]
                            pair_paes.append(float(0.5 * (np.mean(b1) + np.mean(b2))))
                    if pair_paes:
                        inter_pae = pair_paes[0]
                        min_pair_inter_pae = float(min(pair_paes))
                        max_pair_inter_pae = float(max(pair_paes))
            except Exception:
                pass

        rows.append({
            "job_id": job_id,
            "cif_path": str(cif_path),
            "n_samples": len(sample_jsons),
            "iptm": conf.get("iptm", np.nan),
            "protein_iptm": conf.get("protein_iptm", np.nan),
            "iptm_std": float(np.std(sample_iptms)) if len(sample_iptms) > 1 else 0.0,
            "frac_par_samples": float(np.mean(par_flags)) if par_flags else np.nan,
            "min_pair_iptm": min_pair_iptm,
            "max_pair_iptm": max_pair_iptm,
            "plddt": conf.get("complex_plddt", np.nan),
            "iplddt": conf.get("complex_iplddt", np.nan),
            "ipde": conf.get("complex_ipde", np.nan),
            "inter_pae": inter_pae,
            "min_pair_inter_pae": min_pair_inter_pae,
            "max_pair_inter_pae": max_pair_inter_pae,
            **{k: v for k, v in geom.items() if k != "chain_lens"},
        })

    df = pd.DataFrame(rows)
    if df.empty:
        print(f"No Boltz-2 predictions found in {args.boltz_dir}")
        return

    df = df.merge(meta, on="job_id", how="left")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    cols = [c for c in [
        "job_id", "category", "iptm", "min_pair_iptm", "plddt", "cos_AB",
        "axial_shift_res", "min_Asn_CA", "AB_contacts_45A", "min_pair_contacts_45A", "max_pair_inter_pae",
    ] if c in df.columns]
    print(df.sort_values(["category", "job_id"])[cols].head(40).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nSaved {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
