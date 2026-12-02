#!/usr/bin/env python3
"""Create Boltz-2 YAML jobs and manifest.csv for the 3D validation benchmark (no pyccscore needed)."""

import argparse
import csv
from pathlib import Path

# 37 experimental cases -> 48 Boltz-2 jobs (strictly 2-mer and 3-mer, compatible with score_rosetta.py)
CASES = [
    # --- Block 1: Antiparallel dimers, heterotrimers, and matched parallel controls (10 jobs) ---
    ("apCC_Di", "1_antiparallel", "homodimer", "ANTIPAR", "2xA", "GQLEQELAALDQQIAALKQRRAALKWQIQG", "", "", "Rhys 2022 PDB 7Q1R (1.08A)"),
    ("apCC_Di_AB", "1_antiparallel", "heterodimer", "ANTIPAR", "A+B", "GQLEQELAALDQEIAAAEQELAALDWQIQG", "GQLKQRRAALKQRIAALKQRRAALKWQIQG", "", "Rhys 2022 PDB 7Q1T"),
    ("Acid_a1_Base_a1", "1_antiparallel", "heterodimer", "ANTIPAR", "A+B", "AQLEKELQALEKELAQLEWENQALEKELAQ", "AQLKKKLQANKKKLAQLKWKLQALKKKLAQ", "", "Oakley & Kim 1998 (>105x AP)"),
    ("Acid_p1_Base_p1_PAR", "1_antiparallel", "heterodimer", "PAR", "A+B", "AQLEKELQALEKENAQLEWELQALEKELAQ", "AQLKKKLQALKKKNAQLKWKLQALKKKLAQ", "", "OShea 1993 PAR twin of Acid_a1:Base_a1"),
    ("P9_AP10", "1_antiparallel", "heterodimer", "ANTIPAR", "A+B", "SPEDENQALEQKNAQLKQEIAALEQEIAQLEY", "SPEDKLAQIKEKLQQIKEELAANEEKLQANKY", "", "Fink 2019 antiparallel heterodimer"),
    ("P3_AP4mS", "1_antiparallel", "heterodimer", "ANTIPAR", "A+B", "SPEDEIQQLEEEIAQLEQKNAALKEKNQALKY", "SPEDELQSNEEELQQNEQKLQQIKQKLQSIKY", "", "Fink 2019 Addgene #119300 AP"),
    ("P3_P4_PAR", "1_antiparallel", "heterodimer", "PAR", "A+B", "SPEDEIQQLEEEIAQLEQKNAALKEKNQALKY", "SPEDKIAQLKQKIQALKQENQQLEEENAALEY", "", "Lebar 2020 PAR twin of P3:AP4mS"),
    ("apCCTri_BAN_CW", "1_antiparallel", "heterotrimer", "ANTIPAR_UDU", "A+B+C", "GLAALEKELAATEKELAALEWELAALEG", "GLAALKEKLAALKEKNAALKYKLAALKG", "GKLAALEKKLAALEKKTAALEYKLAALG", "Leng Chem Sci 2025 AP heterotrimer CW"),
    ("apCCTri_BAN_ACW", "1_antiparallel", "heterotrimer", "ANTIPAR_UDU", "A+B+C", "GLAALEKELAATEKELAALEWELAALEG", "GLAALKEKLAALKEKNAALKYKLAALKG", "GELAALKEELAALKEETAALKYELAALG", "Leng Chem Sci 2025 AP heterotrimer ACW"),
    ("IAAL_E3_K3", "1_antiparallel", "heterodimer", "MIXED_PAR_AP", "A+B", "EIAALEKEIAALEKEIAALEK", "KIAALKEKIAALKEKIAALKE", "", "Litowski 2002 / Aerssens 2023 mixed PAR+AP"),

    # --- Block 2: Dimer vs Trimer switches (11 sequences x 2 stoichiometries = 22 jobs) ---
    ("GCN4_p1", "2_trimer_switch", "homodimer", "PAR", "2x_vs_3x", "MKQLEDKVEELLSKNYHLENEVARLKKLVGER", "", "", "OShea 1991 PDB 2ZTA (dimer, Asn16@a)"),
    ("GCN4_pIL", "2_trimer_switch", "homodimer", "PAR", "2x_vs_3x", "RMKQLEDKIEELLSKIYHLENEIARLKKLIGER", "", "", "Harbury 1993 (dimer, a=I d=L)"),
    ("GCN4_pII", "2_trimer_switch", "homotrimer", "PAR", "2x_vs_3x", "RMKQIEDKIEEILSKIYHIENEIARIKKLIGER", "", "", "Harbury 1993 PDB 1GCM (trimer, a=I d=I)"),
    ("GCN4_pIqI", "2_trimer_switch", "homotrimer", "PAR", "2x_vs_3x", "RMKQIEDKIEEILSKQYHIENEIARIKKLIGER", "", "", "Thompson 2012 (trimer, Asn16->Gln)"),
    ("CC_pIL_I17N_CCDi", "2_trimer_switch", "homodimer", "PAR", "2x_vs_3x", "GEIAALKQEIAALKKENAALKWEIAALKQGYY", "", "", "Fletcher (dimer, AUC=2.1, Tm=70C)"),
    ("CC_pIL_I3N", "2_trimer_switch", "homotrimer", "PAR", "2x_vs_3x", "GENAALKQEIAALKKEIAALKWEIAALKQGYA", "", "", "Fletcher (trimer, AUC=3.0, Tm>90C)"),
    ("CC_pIL_I10N", "2_trimer_switch", "borderline_2_3", "PAR", "2x_vs_3x", "GEIAALKQENAALKKEIAALKWEIAALKQGWG", "", "", "Fletcher (borderline 2/3, AUC=2.6)"),
    ("CC_pIL_L13N", "2_trimer_switch", "trimer_tetramer", "PAR", "2x_vs_3x", "GEIAALKQEIAANKKEIAALKWEIAALKQGYY", "", "", "Fletcher (trimer/tetramer, AUC=3.7)"),
    ("CC_pII_I13N", "2_trimer_switch", "homotrimer", "PAR", "2x_vs_3x", "GEIAAIKQEIAANKKEIAAIKWEIAAIKQGYG", "", "", "Fletcher PDB 4DZK (trimer, AUC=3.1)"),
    ("CC_pII_I20N", "2_trimer_switch", "homotrimer", "PAR", "2x_vs_3x", "GEIAAIKQEIAAIKKEIAANKWEIAAIKQGWA", "", "", "Fletcher (trimer, AUC=2.9)"),
    ("CC_pII_I27N", "2_trimer_switch", "homotrimer", "PAR", "2x_vs_3x", "GEIAAIKQEIAAIKKEIAAIKWEIAANKQGYW", "", "", "Fletcher (trimer, AUC=3.2)"),

    # --- Block 3: Unstable / Non-binders + matched positives (16 jobs) ---
    ("VSAL_E3_K3", "3_unstable_neg", "nonbinder", "NONE", "A+B", "EVSALEKEVSALEKEVSALEK", "KVSALKEKVSALKEKVSALKE", "", "Litowski 2002 unfolded (Val@a core failure)"),
    ("IAAL_E3_homo", "3_unstable_neg", "nonbinder", "NONE", "2xA", "EIAALEKEIAALEKEIAALEK", "", "", "Unfolded monomer (E-E repulsion)"),
    ("IAAL_K3_homo", "3_unstable_neg", "nonbinder", "NONE", "2xA", "KIAALKEKIAALKEKIAALKE", "", "", "Unfolded monomer (K-K repulsion)"),
    ("apCC_Di_A_homo", "3_unstable_neg", "nonbinder", "NONE", "2xA", "GQLEQELAALDQEIAAAEQELAALDWQIQG", "", "", "Rhys 2022 15% helix monomer"),
    ("apCC_Di_B_homo", "3_unstable_neg", "nonbinder", "NONE", "2xA", "GQLKQRRAALKQRIAALKQRRAALKWQIQG", "", "", "Rhys 2022 23% helix monomer"),
    ("Acid_a1_homo", "3_unstable_neg", "nonbinder", "NONE", "2xA", "AQLEKELQALEKELAQLEWENQALEKELAQ", "", "", "Oakley 1998 unfolded in PBS 37C"),
    ("Base_a1_homo", "3_unstable_neg", "nonbinder", "NONE", "2xA", "AQLKKKLQANKKKLAQLKWKLQALKKKLAQ", "", "", "Oakley 1998 unfolded in PBS 37C"),
    ("apCCTri_A_homo", "3_unstable_neg", "nonbinder", "NONE", "2xA", "GLAALEKELAATEKELAALEWELAALEG", "", "", "Leng 2025 unfolded alone at 100 uM"),
    ("P1_P4_offtarget", "3_unstable_neg", "nonbinder", "NONE", "A+B", "SPEDEIQALEEENAQLEQENAALEEEIAQLEY", "SPEDKIAQLKQKIQALKQENQQLEEENAALEY", "", "Lebar 2020 / MP3-seq orthogonal nonbinder"),
    ("P3_P6_offtarget", "3_unstable_neg", "nonbinder", "NONE", "A+B", "SPEDEIQQLEEEIAQLEQKNAALKEKNQALKY", "SPEDKNAALKEEIQALEEENQALEEKIAQLKY", "", "Lebar 2020 / MP3-seq orthogonal nonbinder"),
    ("P5_P8_offtarget", "3_unstable_neg", "nonbinder", "NONE", "A+B", "SPEDENAALEEKIAQLKQKNAALKEEIQALEY", "SPEDKIAQLKEENQQLEQKIQALKEENAALEY", "", "Lebar 2020 / MP3-seq orthogonal nonbinder"),
    ("P7_P10_offtarget", "3_unstable_neg", "nonbinder", "NONE", "A+B", "SPEDEIQALEEKNAQLKQEIAALEEKNQALKY", "SPEDKNAQLKEENAALEEKIQQLKEKIQALKY", "", "Lebar 2020 / MP3-seq orthogonal nonbinder"),
    ("N5_N8_offtarget", "3_unstable_neg", "nonbinder", "NONE", "A+B", "EIAALEAKIAALKAKNAALKAEIAALEA", "KIAALKAENAALEAKIAALKAEIAALEA", "", "Plaper 2021 / MP3-seq hard nonbinder (Ala-rich)"),
    ("N6_N7_offtarget", "3_unstable_neg", "nonbinder", "NONE", "A+B", "KIAALKAEIAALEAENAALEAKIAALKA", "EIAALEAKNAALKAEIAALEAKIAALKA", "", "Plaper 2021 / MP3-seq hard nonbinder (Ala-rich)"),
    ("P5_P6_POS", "3_unstable_neg", "heterodimer", "PAR", "A+B", "SPEDENAALEEKIAQLKQKNAALKEEIQALEY", "SPEDKNAALKEEIQALEEENQALEEKIAQLKY", "", "Lebar 2020 matched positive control"),
    ("N5_N6_POS", "3_unstable_neg", "heterodimer", "PAR", "A+B", "EIAALEAKIAALKAKNAALKAEIAALEA", "KIAALKAEIAALEAENAALEAKIAALKA", "", "Plaper 2021 matched tight positive (Tm>70C)"),
]


def write_job(out_dir: Path, job_id: str, chains: list[str]) -> None:
    yaml_dir = out_dir / "boltz_yaml"
    fasta_dir = out_dir / "colabfold_fasta"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    fasta_dir.mkdir(parents=True, exist_ok=True)

    with open(fasta_dir / f"{job_id}.fasta", "w") as f:
        f.write(f">{job_id}\n" + ":".join(chains) + "\n")

    with open(yaml_dir / f"{job_id}.yaml", "w") as f:
        f.write("version: 1\nsequences:\n")
        for cid, seq in zip(["A", "B", "C", "D"], chains):
            f.write(f"  - protein:\n      id: {cid}\n      sequence: {seq}\n      msa: empty\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for bench_id, block, exp_oligo, exp_orient, mode, s1, s2, s3, notes in CASES:
        if mode == "2x_vs_3x":
            jobs = [(f"BENCH_{bench_id}__2x", 2, [s1, s1]), (f"BENCH_{bench_id}__3x", 3, [s1, s1, s1])]
        elif mode == "2xA":
            jobs = [(f"BENCH_{bench_id}", 2, [s1, s1])]
        elif mode == "A+B":
            jobs = [(f"BENCH_{bench_id}", 2, [s1, s2])]
        elif mode == "A+B+C":
            jobs = [(f"BENCH_{bench_id}", 3, [s1, s2, s3])]
        else:
            raise ValueError(mode)

        for job_id, stoich, chains in jobs:
            write_job(args.out_dir, job_id, chains)
            rows.append({
                "job_id": job_id,
                "category": block,
                "bench_id": bench_id,
                "block": block,
                "expected_oligomer": exp_oligo,
                "expected_orient": exp_orient,
                "stoich": stoich,
                "seqs": ":".join(chains),
                "exp_log10_kd": "",
                "notes": notes,
            })

    man_path = args.out_dir / "manifest.csv"
    with open(man_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Created {len(rows)} Boltz-2 YAML jobs and manifest at {man_path}")


if __name__ == "__main__":
    main()
