# CC-any-graph

Code and data accompanying the manuscript *"Identifying proteins for constructing nonlinear decision-making systems through molecular commutation"* (E. S. Korenkov, A. A. Pavlov, M. P. Nikitin).

The repository implements *de novo* coiled-coil peptide network design and equilibrium verification (EQTK / JAX) for:
- **Consensus 1D coiled-coil affinity prediction** (`configs/consensus_calibration.json`, calibrated with LOO-CV `r = 0.917`, `RMSE = 0.643 pKd`).
- **Boolean logic gates (`mode: "truth_table"`)**: representative `YES` gate (Fig. 2B), all 16 two-input Boolean functions sharing fixed `(I1, I2, S)` peptides (Fig. 3), and 11 compact standalone topologies (`Supplementary Fig. 1`) plus 6/7-node cascades, evaluated under per-realization geometric-mean thresholding ($T_{\text{geom}} = \sqrt{y_{\min}\cdot y_{\max}}$) both statically and with per-draw concentration titration (`Refit-c0`).
- **2D nonlinear decision boundaries** (`design_2d_boundary.py`, `validate_and_fix_2d.py`): five target geometries (`circle`, `quadratic`, `bandpass_2`, `angle`, `full_circle`; Fig. 4).
- **Banana benchmark classifier** (`design_banana.py`, `eval_banana_test.py`): eight-peptide three-region classifier (`monomer_3_5mer_s8`; Fig. 5, `97.05%` grid accuracy, `83.9%` test accuracy on 4,900 samples).

---

## Summary of Results

Monte Carlo robustness is evaluated under paired Gaussian affinity perturbations (`sigma_pKd = 0.643`, `n_mc = 400`) and `1.5%` pipetting noise (`conc_std = 0.015`) using Nikitin's per-realization max–min geometric-mean threshold ($T_{\text{geom}} = \sqrt{y_{\min}\cdot y_{\max}}$ computed independently from each realization's own $M$ normalized outputs `[S]_free / [S]_total`; constant gates `CONST_0` and `CONST_1` are evaluated by signal retention `<= 0.20` and `>= 0.80`, respectively). In `Refit-c0`, concentrations are re-optimized per $pK_d$ draw within `[0.1, 20.0] uM` (fixed `S`) via vectorized JAX `ADAM` + exact `EQTK` Nelder–Mead polish.

### 1. Shared-`(I1, I2, S)` 16 Boolean Gates (Fig. 3, 19 unique peptides)

| Gate | Targets (`00,10,01,11`) | Nom `Delta` (`Fold`) | Static `eval_geom` (`n=400`) | Paired `Static -> Refit (+pip)` (`n=400`) | `Refit` `med_Delta` | `Refit` `med_Fold` | Worst Off / Homo pKd | Min Slip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CONST_0` | `0000` | `0.979` (`-`) | `95.0%*` | `94.2%* -> 94.2%*` | `-` | `-` | `- / 3.86` | `22.0` |
| `AND` | `0001` | `0.790` (`19.2x`) | `59.0%` | `57.0% -> 99.8%` | `0.694` | `10.7x` | `4.83 / 4.17` | `27.9` |
| `NIMPLY_I2` (`I2 & ~I1`) | `0010` | `0.525` (`6.2x`) | `37.8%` | `39.2% -> 98.8%` | `0.387` | `3.2x` | `5.01 / 4.59` | `22.0` |
| `ID_I1` (`I1`) | `0101` | `0.925` (`42.1x`) | `100.0%` | `100.0% -> 100.0%` | `0.902` | `23.2x` | `3.09 / 2.79` | `32.7` |
| `NIMPLY_I1` (`I1 & ~I2`) | `0100` | `0.716` (`13.9x`) | `54.5%` | `51.2% -> 99.8%` | `0.642` | `9.5x` | `4.69 / 3.63` | `24.1` |
| `ID_I2` (`I2`) | `0011` | `0.847` (`23.0x`) | `100.0%` | `100.0% -> 100.0%` | `0.809` | `18.5x` | `3.81 / 4.17` | `27.9` |
| `OR` | `0111` | `0.844` (`17.6x`) | `97.8%` | `98.2% -> 100.0%` | `0.742` | `11.4x` | `3.81 / 3.40` | `25.0` |
| `XOR` | `0110` | `0.547` (`4.8x`) | `44.5%` | `38.0% -> 99.8%` | `0.397` | `2.9x` | `5.40 / 4.50` | `22.0` |
| `XNOR` | `1001` | `0.522` (`4.7x`) | `38.5%` | `39.8% -> 98.5%` | `0.411` | `2.5x` | `5.55 / 4.17` | `27.9` |
| `NOR` | `1000` | `0.522` (`17.8x`) | `98.0%` | `96.8% -> 100.0%` | `0.571` | `9.0x` | `4.70 / 5.33` | `9.7` |
| `NOT_I2` | `1100` | `0.719` (`18.4x`) | `100.0%` | `100.0% -> 100.0%` | `0.717` | `10.3x` | `4.52 / 4.50` | `22.0` |
| `IMPLY_I1` (`~I1 \| I2`) | `1011` | `0.715` (`14.2x`) | `95.5%` | `94.2% -> 99.8%` | `0.666` | `8.1x` | `4.98 / 4.17` | `27.9` |
| `NOT_I1` | `1010` | `0.556` (`10.3x`) | `99.8%` | `100.0% -> 100.0%` | `0.598` | `6.7x` | `5.19 / 3.86` | `22.0` |
| `IMPLY_I2` (`I1 \| ~I2`) | `1101` | `0.739` (`17.4x`) | `97.2%` | `97.2% -> 100.0%` | `0.744` | `10.0x` | `4.83 / 3.40` | `28.9` |
| `NAND` | `1110` | `0.584` (`9.2x`) | `90.0%` | `90.5% -> 99.8%` | `0.520` | `4.8x` | `5.40 / 4.50` | `22.0` |
| `CONST_1` | `1111` | `1.000` (`-`) | `100.0%*` | `100.0%* -> 100.0%*` | `-` | `-` | `- / 2.53` | `-` |
| **Mean (all 16)** | - | `0.720` (`-`) | `81.7%` | **`81.0% -> 99.4%`** | - | - | - | - |
| **Mean (non-const 14)** | - | - | `79.5%` | **`78.7% -> 99.7%`** | - | - | - | - |

### 2. Standalone & Compact Logic Topologies (`Supplementary Fig. 1`, `D01`)

| Circuit | Topology / Class | Nom `Delta` (`Fold`) | Static `eval_geom` (`n=400`) | Paired `Static -> Refit (+pip)` (`n=400`) | `Refit` `med_Delta` | `Refit` `med_Fold` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `yes_3node` | Compact 11 (`I-Q-S`) | `0.959` (`27.7x`) | `100.0%` | `100.0% -> 100.0%` | `0.968` | `54.2x` |
| `not_4node` | Compact 11 (`I-M1-Q1-S`) | `0.947` (`27.2x`) | `100.0%` | `100.0% -> 100.0%` | `0.924` | `21.9x` |
| `or_4node` | Compact 11 (`I1,I2-Q-S`) | `0.936` (`21.9x`) | `99.8%` | `100.0% -> 100.0%` | `0.925` | `26.9x` |
| `nor_5node` | Compact 11 (`I1,I2-M5-Q1-S`) | `0.946` (`40.6x`) | `99.8%` | `99.2% -> 100.0%` | `0.935` | `35.2x` |
| `and_5node` | Compact 11 (`I1-Q4-S`, `I2-Q3-S`) | `0.859` (`70.7x`) | `77.2%` | `76.5% -> 99.5%` | `0.807` | `32.8x` |
| `nand_6node` | Compact 11 | `0.830` (`14.8x`) | `98.0%` | `97.8% -> 100.0%` | `0.690` | `10.2x` |
| `imply_5node` | Compact 11 (`NOT I1 OR I2`) | `0.937` (`29.4x`) | `99.8%` | `100.0% -> 100.0%` | `0.903` | `24.6x` |
| `nimply_4node_sink` | Compact 11 (`I1:I2` sink) | `0.948` (`36.9x`) | `98.5%` | `96.8% -> 100.0%` | `0.925` | `27.7x` |
| `xor_4node` | Compact 11 (`I1:I2` sink) | `0.794` (`7.0x`) | `95.2%` | `95.2% -> 100.0%` | `0.627` | `6.1x` |
| `xnor_5node` | Compact 11 (`I1:I2` sink) | `0.731` (`5.7x`) | `89.5%` | `87.2% -> 99.8%` | `0.567` | `4.7x` |
| `or3_5node` | Compact 11 (3-input OR, 8 states) | `0.964` (`39.0x`) | `100.0%` | `100.0% -> 100.0%` | `0.960` | `74.2x` |
| `nimply_6node` | `I1:I2`-free 6-mer topology | `0.787` (`13.6x`) | `56.8%` | `57.5% -> 99.5%` | `0.663` | `8.3x` |
| `xor_7node` | `I1:I2`-free 7-mer topology | `0.628` (`4.9x`) | `47.0%` | `43.5% -> 100.0%` | `0.430` | `3.0x` |
| `xnor_7node` | `I1:I2`-free 7-mer topology | `0.568` (`3.9x`) | `43.0%` | `41.5% -> 99.8%` | `0.393` | `2.6x` |
| `ortho2_6node` | Dual orthogonal YES outputs | `0.919` (`14.0x`) | `100.0%` | `100.0% -> 100.0%` | `0.893` | `20.1x` |
| **Mean (Compact 11)** | - | - | `96.2%` | **`95.7% -> 99.9%`** | - | - |
| **Mean (All 15)** | - | - | `87.0%` | **`86.4% -> 99.9%`** | - | - |

### 3. 2D Decision Boundaries (Fig. 4 & Supplementary Table 2)

Classified by `Free A > 50 * conc_scale` nM on a `121 x 121` evaluation grid (`4mer` mixed-charge peptides):

| Boundary | Folder (`results/des_bounds_designs/`) | Ideal Acc | Fitted Acc | BCE Loss | Contour Error (`% domain`) | Off / Homo pKd | Registers |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `circle` | `circle_cfit_s5_kmin2` (`s=5`) | `99.77%` | **`99.69%`** | `0.2004` | `4.27 nM (0.43%)` | `4.94 / 4.34` | `5/5 PAR, 0` |
| `quadratic` | `quadratic_cfit_s10_seed` (`s=10`) | `94.19%` | **`99.16%`** | `0.4550` | `10.84 nM (0.54%)` | `4.99 / 3.78` | `5/5 PAR, 0` |
| `bandpass_2` | `bandpass_2_cfit_s15_seed` (`s=15`) | `99.88%` | **`96.78%`** | `0.2865` | `43.37 nM (1.45%)` | `4.06 / 4.30` | `7/7 PAR, 0` |
| `angle` | `angle_cfit_s15_seed` (`s=15`) | `97.81%` | **`98.65%`** | `0.4226` | `20.97 nM (0.70%)` | `4.45 / 4.34` | `5/5 PAR, 0` |
| `full_circle` | `full_circle_cfit_s15_seed` (`s=15`) | `99.74%` | **`99.49%`** | `0.2568` | `17.61 nM (0.59%)` | `5.03 / 4.20` | `7/7 PAR, 0` |

### 4. Banana Benchmark Classifier (Fig. 5 & Supplementary Table 2)

Winner-take-all classification between two free output species (`S1` vs `S2`) across `[0, 1600]` nM (`s = 8`, `160 x 160` grid and 4,900-sample Banana test partition):

| Topology | Folder (`results/banana_designs/`) | Lengths | Ideal Grid Acc | Refitted Grid Acc | Test Acc (`n=4900`, target `85.6%`) | Off / Homo pKd | Registers |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `monomer_3` | `monomer_3_5mer_s8` (`s=8`) | `4/5mer` | `98.44%` | **`97.05%`** | **`83.9%`** | `4.63 / 4.51` | `9/9 PAR, 0` |

---

## Quickstart

```bash
# 1. Design a standalone logic gate
python3 scripts/design_graph.py --config configs/circuits/and_5node.json --out-dir results/graph_designs --tune-conc --restarts 32 --steps 2500

# 2. Evaluate Static & Refit-c0 Monte Carlo robustness under Nikitin's per-realization T_geom
python3 scripts/eval_geom_mean_mc.py --detailed
python3 scripts/eval_refit_geom_mean_mc.py --n-mc 400 --n-pip 1 --eqtk-polish

# 3. Design / audit the shared-(I1, I2, S) 16-gate library
python3 scripts/design_16gates_shared.py --mode shared_ios --allow-5mer --eqtk-polish --workers 4 --n-mc 200 --out-dir results/shared_16gates
python3 scripts/audit_shared_16gates.py --json results/shared_16gates/shared_ios_full.json

# 4. Design & validate 2D boundaries and Banana classifier
python3 scripts/design_2d_boundary.py --boundary bandpass_2 --use-seed --contour-fit --conc-scale 15 --off-max-pkd 4.1 --restarts 48 --steps 2500 --top-fit 24 --workers 4 --seed 42
python3 scripts/validate_and_fix_2d.py --mc-and-slippage --reports results/des_bounds_designs/angle_cfit_s15_seed/angle_report.json results/des_bounds_designs/bandpass_2_cfit_s15_seed/bandpass_2_report.json results/des_bounds_designs/full_circle_cfit_s15_seed/full_circle_report.json
python3 scripts/design_banana.py --topology monomer_3 --conc-scale 8 --allow-5mer --restarts 40 --steps 2500 --top-fit 24 --workers 4
python3 scripts/eval_banana_test.py
```

---

## Repository Structure

```text
CC-any-graph/
├── configs/
│   ├── consensus_calibration.json       # 4-model Ridge fit (loo_r=0.917, loo_rmse=0.643)
│   └── circuits/                        # Circuit JSON specs for standalone Boolean gates
├── src/
│   ├── anchors.py                       # Experimental calibration & test anchor datasets
│   ├── circuit_eq.py                    # Generalized EQTK equilibrium solver + observables
│   ├── consensus.py                     # Symmetric ConsensusModel & slippage_margin
│   ├── sequence_space.py                # PeptideSpec & heptad-constrained sequence pools
│   └── graph_design.py                  # Multi-start SA + concentration tuning
├── scripts/
│   ├── calibrate.py                     # Refits consensus_calibration.json
│   ├── design_graph.py                  # Standalone Boolean gate sequence optimizer
│   ├── simulate_circuit.py              # Dense concentration sweep & equilibrium diagnostics
│   ├── check_eqconc_and_adam.py         # Differentiable JAX eq_conc & ADAM c0 optimization
│   ├── design_16gates_shared.py         # All 16 Boolean gates sharing fixed (I1, I2, S)
│   ├── audit_shared_16gates.py          # 1D quality, peptide count & unused-input audit
│   ├── eval_geom_mean_mc.py             # Per-realization geometric-mean MC evaluation
│   ├── eval_refit_geom_mean_mc.py       # Paired Static vs Refit-c0 geometric-mean MC
│   ├── design_2d_boundary.py            # 2D nonlinear decision-boundary design
│   ├── validate_and_fix_2d.py           # 2D boundary verification, register & MC checks
│   ├── design_banana.py                 # Banana classifier design & concentration refitting
│   └── eval_banana_test.py              # Evaluation on the 4,900-sample Banana test split
├── results/
│   ├── graph_designs/                   # Final *_full.json and *.csv records per gate
│   ├── shared_16gates/                  # Shared-(I1, I2, S) 16-gate library (shared_ios_full.json)
│   ├── des_bounds_designs/              # Final 2D boundary designs (Fig. 4)
│   ├── banana_designs/                  # Final Banana classifier (monomer_3_5mer_s8, Fig. 5)
│   └── geom_mean_*.csv                  # Per-realization Static & Refit-c0 MC tables
└── requirements.txt
```

## Calibration Scope
- **1D model domain**: calibrated on canonical parallel dimers (`BN4:BN4` Kd = 48 uM, pKd = 4.32 is the sole homodimer anchor). Homodimers with pKd > 4.32, 5-mers, antiparallel flips, register shifts, and higher-order oligomerization traps lie outside the 1D parallel-dimer calibration set and require structural pre-screening or experimental validation prior to synthesis.
