# CC-any-graph

Universal 1D + EQTK + 3D validation framework for *de novo* coiled-coil peptide design across arbitrary interaction graphs, Boolean logic gates, and analog concentration-response curves.

Extended from [coiled-coil-consensus](https://github.com/MyrtleLovesCCSDT/coiled-coil-consensus) (YES-gate pipeline) to support:
- **`mode: "graph"`**: arbitrary target interaction topologies, edge hierarchies, and off-target/homodimer suppression.
- **`mode: "truth_table"`**: all 10 non-trivial input-permutation equivalence classes of two-input Boolean logic (unified under `free_frac(S)` fluorophore-quencher readout, comparing compact `I1:I2`-sink vs Fig. S4 topologies for `NIMPLY`, `XOR`, `XNOR`), plus 3-input `OR` (`or3_5node`) and dual-output `ortho2_6node`.
- **`mode: "curve"`**: quantitative concentration-response curves (quadratic decay, prozone bandpass domes, and decoy-buffered sharp threshold switches).

---

## Summary of 1D + EQTK Results

All pairwise 1D affinities are computed with symmetric `(A,B)/(B,A)` scoring and clean buffer resets in `src/consensus.py`, and final design metrics are recomputed directly from the saved `pkd_matrix` and `c0_uM`.

Two Monte Carlo stages are reported separately:
1. **`Design MC` (`design_graph.py`, `n_mc = 200`, `sigma_pKd = 0.643`)**: post-SA ranking stage with `mc_conc_rel_std = 0.0` for all configs except `xor_4node` (`0.05`).
2. **`Sim MC` (`simulate_circuit.py`, `n_mc = 400`, `sigma_pKd = 0.643`, `conc_std = 0.015`)**: dense diagnostic sweep modeling `1.5%` nanoliter dispenser pipetting noise (matching all diagnostic plots in `assets/`).

### Logic Circuits (`mode: "truth_table"`, unified `free_frac(S)` readout)

All two-input, 3-input, and dual-output logic gates now share the exact same fluorophore-on-`S` / quencher-on-`Q` readout (`free_frac(S)`, unlabeled `I`/`M` that never directly bind `S`). For `NIMPLY`, `XOR`, and `XNOR`, both compact coiled-coil-native `I1:I2`-sink topologies (`4–5` nodes) and strict Fig. S4 topologies (`6–7` nodes, no `I1:I2` edge) are benchmarked side by side.

| Circuit | Topology / Readout | Delta | Fold | Thresh (`0.85*min_Δ`) | `MC_Delta_p10` | Design MC (`n=200`) | Sim MC (`n=400, std=0.015`) | Worst Off / Homo pKd | Min Slip Margin |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yes_3node` | Buffer (`I-Q-S`, `free_frac(S)`) | 0.959 | 27.7x | 0.383 | 0.795 | 99.5% | 96.2% | 1.70 / 3.30 | 3.3 |
| `not_4node` | Fig. S4 NOT (`I-M1-Q1-S`, `free_frac(S)`) | 0.910 | 13.3x | 0.425 | 0.665 | 84.5% | 82.8% | 4.61 / 3.18 | 48.1 |
| `or_4node` | OR (`I1,I2-Q-S`, `free_frac(S)`) | 0.936 | 21.9x | 0.383 | 0.663 | 98.0% | 92.8% | 2.52 / 3.05 | 13.2 |
| `nor_5node` | Fig. S4 NOR (`I1,I2-M5-Q1-S`, `free_frac(S)`) | 0.942 | 33.0x | 0.425 | 0.656 | 94.0% | 91.2% | 4.10 / 4.38 | 32.3 |
| `and_5node` | Fig. S4 AND (`I1-Q4-S`, `I2-Q3-S`, `free_frac(S)`) | 0.879 | 33.4x | 0.552 | 0.418 | 58.0% | 56.5% | 4.55 / 4.32 | 27.9 |
| `nand_6node` | Fig. S4 NAND (`free_frac(S)`) | 0.730 | 7.9x | 0.425 | 0.141 | 43.5% | 37.8% | 4.45 / 3.96 | 19.2 |
| `imply_5node` | Fig. S4 `NOT I1 OR I2` (`free_frac(S)`) | 0.905 | 17.5x | 0.425 | 0.574 | 84.0% | 80.0% | 4.26 / 4.01 | 21.6 |
| `nimply_4node_sink` | Compact `I1 AND NOT I2` (`I1:I2` sink, `free_frac(S)`) | 0.925 | 22.6x | 0.468 | 0.681 | 90.5% | 84.0% | 4.45 / 3.13 | 27.9 |
| `nimply_6node` | Fig. S4 `I1 AND NOT I2` (`free_frac(S)`) | 0.768 | 7.4x | 0.425 | 0.210 | 42.0% | 35.8% | 4.63 / 4.11 | 27.9 |
| `xor_4node` | Compact XOR (`A:B >> A,B:Q > Q:S`, `free_frac(S)`) | 0.748 | 5.9x | 0.297 | 0.184 | 68.0% (`std=0.05`) | 71.0% | 2.91 / 3.97 | 19.9 |
| `xor_7node` | Fig. S4 XOR (7-node, `free_frac(S)`) | 0.572 | 4.3x | 0.425 | -0.162 | 4.0% | 2.5% | 5.03 / 4.63 | 9.8 |
| `xnor_5node` | Compact XNOR (`A:B > A,B:M > M:Q > Q:S`, `free_frac(S)`) | 0.621 | 4.1x | 0.383 | 0.130 | 30.0% | 28.7% | 4.18 / 4.56 | 27.6 |
| `xnor_7node` | Fig. S4 XNOR (7-node, `free_frac(S)`) | 0.537 | 3.4x | 0.425 | -0.159 | 2.5% | 1.2% | 5.33 / 3.96 | 17.7 |
| `or3_5node` | 3-input OR (8 states, 4-mer) | 0.964 | 39.0x | 0.510 | 0.774 | 93.5% | 87.8% | 3.44 / 3.91 | 22.8 |
| `ortho2_6node` | Dual orthogonal YES outputs | 0.919 | 14.0x | 0.383 | 0.645 | 89.5% (joint) | 93.2% / 90.5% (per-obs) | 3.28 / 3.98 | 32.7 |

*All redesigned edges have positive slippage margins (`min_slip_margin >= +9.8`, zero `shift != 0` register slips). Note that `not_3node`, `nor_4node`, `and_6node`, `xnor_4node` (dimer/bound readouts), and old `nimply_4node` (`I2:S`) were retired for experimental assay consistency.*

### Analog Curves (`mode: "curve"`)

| Design (Source) | Objective | R2 | RMSE | Span | Design MC Exact (`n=200, std=0`) | Sim MC Exact (`n=400, std=0.015`) | Sim Shape Preserved (`Exact + Shifted/Scaled`) | Worst Off / Homo pKd | Min Slip |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `analog_bandpass` (preset `bandpass`) | Prozone bandpass dome | 0.890 | 0.077 | 0.661 | 17.5% | 13.0% | 80.2% (13.0% + 67.2%) | - / 4.02 | 35.3 |
| `dome_3node` (`dome_3node.json`, D01) | Prozone bandpass dome | 0.890 | 0.070 | 0.745 | 24.0% | 15.8% | 91.6% (15.8% + 75.8%) | - / 4.46 | 32.4 |
| `analog_neg_x2` (preset `neg_x2`) | `0.95*(1-(X/8.5)^2)` | 0.957 | 0.059 | 0.747 | 23.5% | 19.8% | 77.3% (19.8% + 57.5%) | 4.29 / 3.90 | 21.2 |
| `threshold_decoy_4node` (`threshold_decoy_4node.json`) | Decoy-buffered sharp switch | 0.991 | 0.031 | 0.926 | 69.5% | 69.2% | 97.4% (69.2% + 28.2%) | 3.09 / 4.11 | 22.5 |

*Note on `dome_3node`: D01 (`worst_homo = 4.46`) is shown in `assets/dome_3node.png`; D08 (`R2 = 0.883`, `RMSE = 0.072`, `worst_homo = 2.64`) is the preferred low-homodimer candidate.*

### Arbitrary Interaction Graphs (`mode: "graph"`)

| Design (Config File) | Topology | `graph_loss` | Graph MC (`gap>=1 / order`, `n=400`) | Worst Off / Homo pKd | Min Slip Margin |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `custom_graph_xor_topo` (`configs/circuits/custom_graph_test.json`) | Triangle + tail (`A:B > A,B:Q > Q:S`) | -1.110 | 65.8% / 72.2% | 3.09 / 3.74 | 16.8 |
| `cycle_c4` (`configs/circuits/cycle_c4.json`) | 4-cycle (`A-B-C-D-A`, no diagonals) | -1.350 | 100.0% / 100.0% | 2.72 / 2.79 | 32.7 |
| `bipartite_k23` (`configs/circuits/bipartite_k23.json`) | `K2,3` bipartite graph | -2.025 | 100.0% / 100.0% | 2.66 / 2.39 | 23.9 |
| `cascade_5node` (`configs/circuits/cascade_5node.json`) | Weighted chain (`A:B > B:C > C:D > D:E`) | -2.107 | 38.2% / 55.8% | 4.06 / 3.08 | 13.8 |
| `barbell_6node` (`configs/circuits/barbell_6node.json`) | Two triangles + bridge (`C1:C2`) | 3.715 | 37.2% / 89.0% | 4.35 / 4.49 | 16.4 |

---

### JAX Solver Cross-Check & Robust `c0` Tuning (`check_eqconc_and_adam.py`)

Verified equilibrium equivalence between `EQTK` and the JAX fixed-point solver `eq_conc` (van Dorp et al., *Phys. Rev. E* 84, 036114, 2011; damped variant `damping=0.5` removes stoichiometric oscillations on stiff pairs, e.g. `xor_4node` max mass-balance residual `3.07e-01 -> 9.55e-03`), followed by MC-ensemble `c0` optimization via `optimize_batch_c0_ADAM` (`256` MC + nominal draws, `con_max = 20.0 uM`, fixed reporter) and independent `EQTK` validation (`n_mc = 400`, `sigma_pKd = 0.643`, `conc_std = 0.015`):

| Circuit (Design) | Nominal Delta (`Before -> After`) | Fold (`Before -> After`) | `MC_Delta_p10` (`Before -> After`) | Sim MC Pass (`Before -> After`) |
| :--- | :---: | :---: | :---: | :---: |
| `not_4node` (`D01`) | `0.910 -> 0.947` | `13.3x -> 27.2x` | `0.590 -> 0.674` | `82.8% -> 90.0%` |
| `nor_5node` (`D01`) | `0.942 -> 0.946` | `33.0x -> 40.6x` | `0.631 -> 0.660` | `91.2% -> 93.8%` |
| `and_5node` (`D01`) | `0.879 -> 0.859` | `33.4x -> 70.7x` | `0.396 -> 0.380` | `56.5% -> 63.7%` |
| `imply_5node` (`D01`) | `0.905 -> 0.937` | `17.5x -> 29.4x` | `0.474 -> 0.551` | `80.0% -> 88.2%` |
| `nand_6node` (`D01`) | `0.730 -> 0.830` | `7.9x -> 14.8x` | `0.127 -> 0.193` | `37.8% -> 59.8%` |
| `nimply_4node_sink` (`D01`) | `0.925 -> 0.948` | `22.6x -> 36.9x` | `0.585 -> 0.663` | `84.0% -> 89.2%` |
| `nimply_6node` (`D01`) | `0.768 -> 0.787` | `7.4x -> 13.6x` | `0.190 -> 0.199` | `35.8% -> 53.0%` |
| `xor_4node` (`D01`) | `0.748 -> 0.794` | `5.9x -> 7.0x` | `0.193 -> 0.210` | `71.0% -> 75.2%` |
| `xor_7node` (`D01`) | `0.572 -> 0.628` | `4.3x -> 4.9x` | `-0.086 -> -0.055` | `2.5% -> 5.8%` |
| `xnor_5node` (`D01`) | `0.621 -> 0.731` | `4.1x -> 5.7x` | `0.134 -> 0.173` | `28.7% -> 42.0%` |
| `xnor_7node` (`D01`) | `0.537 -> 0.568` | `3.4x -> 3.9x` | `-0.172 -> -0.128` | `1.2% -> 3.0%` |

### Titration-Rescued MC (`eval_refit_mc.py`) & Shared-`(I1, I2, S)` 16-Gate Library (`design_16gates_shared.py`)

To model wet-lab concentration titration after peptide synthesis, `scripts/eval_refit_mc.py` draws `n_mc = 200` paired symmetric `pKd` perturbations (`sigma_pKd = 0.643`), independently re-optimizes `c0` in `[0.1, 20.0] uM` (fixed `S`, 6-start vectorized JAX `ADAM` + exact `EQTK` verification and Nelder-Mead polish), and evaluates pipetting stability (`conc_std = 0.015`, `n_pip = 10` per `pKd` draw) at the **unified strict threshold (`Delta >= 0.425, Fold >= 3.83x`)**:

| Circuit (`D01`) | Static MC (`exact` / `+1.5% pip`) | Refit MC (`exact` / `+1.5% pip`) | Refit `med_Delta` / `med_Fold` |
| :--- | :---: | :---: | :---: |
| `xor_4node` | `37.0%` / `36.5%` | `75.0%` / **`70.2%`** | `0.647` / `4.4x` |
| `xor_7node` | `1.0%` / `1.0%` | `32.0%` / **`29.3%`** | `0.420` / `3.2x` |
| `xnor_7node` | `0.0%` / `0.0%` | `20.5%` / **`18.6%`** | `0.393` / `2.9x` |

Using `scripts/design_16gates_shared.py` (`--allow-5mer` on `I1, I2, M*`, fixed `S = 0.4 uM`, `--off-max 4.6 --homo-max 4.4`, no `I1:I2` edge), all 16 two-input Boolean functions were designed sharing identical `(I1, I2, S)` sequences (`results/shared_16gates/`):
- **Strict 12-peptide Fig. S4 library (`strict12`, `n_mc = 150`, `0.425 / 3.825x`)**: `15/16` gates achieve `Nom Delta = 0.419–1.000` (`Refit MC = 18.9%–100.0%`), whereas `XNOR` drops to `Nom Delta = 0.376, Fold = 1.9x` (`Refit MC = 2.3%`) due to electrostatic crowding among `Q1/Q3/Q4` binding shared `S` and cross-talk with `M1/M2` in `NIMPLY`.
- **Shared `(I1, I2, S)` + gate-specific `{Q, M}` cores (`shared_ios` / Mode B, `n_mc = 200`, `+1.5% pip`)**: screening across top unconstrained `XOR` anchors resolves the `XNOR` bottleneck, yielding **16/16 working gates** (`Nom Delta = 0.522–1.000`, `Fold = 4.7x–42.1x`; mean `Refit MC = 74.7%` at `0.425 / 3.825x` and **`86.3%`** at the operational binary threshold `0.35 / 2.50x`):

| Gate | Targets (`00,10,01,11`) | Nom `Delta` (`Fold`) | Strict `0.425 / 3.83x` (`Static -> Refit`) | Operational `0.35 / 2.50x` (`Static -> Refit`) |
| :--- | :---: | :---: | :---: | :---: |
| `CONST_0` | `0000` | `0.979` (`-`) | `93.5% -> 93.5%` | `93.5% -> 93.5%` |
| `AND` | `0001` | `0.790` (`19.2x`) | `48.8% -> 82.3%` | `64.8% -> 94.5%` |
| `NIMPLY_I2` (`I2 & ~I1`) | `0010` | `0.525` (`6.2x`) | `14.9% -> 36.4%` | `27.1% -> 60.2%` |
| `ID_I1` (`I1`) | `0101` | `0.925` (`42.1x`) | `90.8% -> 98.0%` | `95.5% -> 99.0%` |
| `NIMPLY_I1` (`I1 & ~I2`) | `0100` | `0.716` (`13.9x`) | `45.2% -> 81.8%` | `61.0% -> 92.8%` |
| `ID_I2` (`I2`) | `0011` | `0.847` (`23.0x`) | `76.0% -> 90.5%` | `84.5% -> 96.7%` |
| `OR` | `0111` | `0.844` (`17.6x`) | `64.1% -> 91.1%` | `80.2% -> 96.5%` |
| `XOR` | `0110` | `0.547` (`4.8x`) | `0.5% -> 31.6%` | `10.8% -> 56.4%` |
| `XNOR` | `1001` | `0.522` (`4.7x`) | `6.5% -> 30.0%` | `15.8% -> 54.7%` |
| `NOR` | `1000` | `0.522` (`17.8x`) | `36.2% -> 75.0%` | `53.1% -> 90.8%` |
| `NOT_I2` | `1100` | `0.719` (`18.4x`) | `63.2% -> 89.0%` | `75.2% -> 96.3%` |
| `IMPLY_I1` (`~I1 \| I2`) | `1011` | `0.715` (`14.2x`) | `48.8% -> 82.0%` | `68.5% -> 89.3%` |
| `NOT_I1` | `1010` | `0.556` (`10.3x`) | `37.4% -> 69.9%` | `55.9% -> 83.6%` |
| `IMPLY_I2` (`I1 \| ~I2`) | `1101` | `0.739` (`17.4x`) | `61.6% -> 85.5%` | `77.0% -> 94.7%` |
| `NAND` | `1110` | `0.584` (`9.2x`) | `24.9% -> 58.3%` | `38.0% -> 81.9%` |
| `CONST_1` | `1111` | `1.000` (`-`) | `100.0% -> 100.0%` | `100.0% -> 100.0%` |
| **Mean (all 16 gates)** | - | `0.720` (`-`) | **`50.8% -> 74.7%`** | **`62.6% -> 86.3%`** |

![shared_16gates_modeB](assets/shared_16gates_modeB.png)

### 2D Decision Boundaries (`design_2d_boundary.py`, `des_boundaries` integration)

*De novo* coiled-coil sequence designs classifying `(X, Y)` concentrations by `Free A > 50 * conc_scale` nM (`121x121` exact `eq_conc` + Newton verification, SA + `L-BFGS-B` contour/concentration fitting, and `n_mc = 200` stress test at `sigma_pKd = 0.643, conc_std = 0.015`):

| Boundary | Folder (`results/des_bounds_designs/`) | Lengths | Ideal Acc | Fitted Acc | BCE Loss | Contour Error (`% domain`) | Off / Homo pKd | Registers | MC Med Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `line` | `line_s1` (`s=1`) | `4mer` | 99.47% | **98.25%** | 0.0819 | `2.86 nM (1.43%)` | `4.93 / 4.38` | 3/3 `PAR, 0` | 82.2% |
| `circle` | `circle_cfit_s5_kmin2` (`s=5`) | `4mer` | 99.77% | **99.69%** | 0.2004 | `4.27 nM (0.43%)` | `4.94 / 4.34` | 5/5 `PAR, 0` | 77.4% |
| `quadratic` | `quadratic_cfit_s10_seed` (`s=10`) | `4mer` | 94.19% | **99.16%** | 0.4550 | `10.84 nM (0.54%)` | `4.99 / 3.78` | 5/5 `PAR, 0` | 56.5% |
| `cubic` (bipartite `YD`) | `cubic_yd_4mer_cfit_s15_kmin0.5` (`s=15`) | `4mer` | 98.45% | **96.52%** | 0.2500 | `68.97 nM (2.30%)` | `4.82 / 4.03` | 7/7 `PAR, 0` | 70.5% |
| `angle` | `angle_cfit_s15_seed` (`s=15`) | `4mer` | 97.81% | **98.65%** | 0.4226 | `20.97 nM (0.70%)` | `4.45 / 4.34` | 5/5 `PAR, 0` | 51.9% |
| `bandpass_2` | `bandpass_2_cfit_s15_seed` (`s=15`) | `4mer` | 99.88% | **96.78%** | 0.2865 | `43.37 nM (1.45%)` | `4.06 / 4.30` | 7/7 `PAR, 0` | 84.0% |
| `full_circle` | `full_circle_cfit_s15_seed` (`s=15`) | `4mer` | 99.74% | **99.49%** | 0.2568 | `17.61 nM (0.59%)` | `5.03 / 4.20` | 7/7 `PAR, 0` | 92.9% |

*(A mixed `4/5mer` variant `cubic_yd_5mer_cfit_s15_kmin0.5` achieves `97.04%` Acc, `2.06%` contour error, `7/7 PAR shift=0`, `off/homo = 4.47 / 4.44`, `MC med = 70.8%`.)*

### Banana Benchmark Classifiers (`design_banana.py`, `banana` integration)

*De novo* coiled-coil classifiers evaluated on the `160x160` concentric-band grid (`banana/topologies.json` geometric target, `[0, 200*s]` nM domain; class determined by larger output species, with concentration refitting via implicit-adjoint `L-BFGS-B` / `least_squares` on the full `N×N` predicted `Kd` matrix):

| Topology | Folder (`results/banana_designs/`) | Lengths | Ideal Grid Acc | Selected Acc | Refitted Grid Acc | Median Gap (native) | Off / Homo pKd | Registers |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `monomer_3` (3 bands, `-1:A / +1:B`) | `monomer_3_5mer_s8` (`s=8`) | `4/5mer` | 98.44% | 31.52% | **97.05%** | `0.0112 nM` | `4.63 / 4.51` | 9/9 `PAR, 0` |
| `monomer_3` (3 bands, 4-mer only) | `monomer_3_4mer_s12` (`s=12`) | `4mer` | 98.44% | 31.52% | **92.12%** | `0.0639 nM` | `4.95 / 4.70` | 9/9 `PAR, 0` |
| `dimer_3_compact` (3 bands, `-1:AC / +1:BD`) | `dimer_3_compact_4mer_s20` (`s=20`) | `4mer` | 98.36% | 68.48% | **82.94%** | `0.1 nM` | `4.46 / 4.81` | 10/10 `PAR, 0` |

---

## Diagnostic Examples (`simulate_circuit.py`, `n_mc = 400`, `conc_std = 0.015`)

| `and_5node` (Sim MC Pass: 67.5%) | `xor_4node` (Sim MC Pass: 71.0%) |
| :---: | :---: |
| ![and_5node](assets/and_5node.png) | ![xor_4node](assets/xor_4node.png) |

| `dome_3node` D01 (Exact: 15.8%, Dome: 91.6%) | `threshold_decoy_4node` (Exact: 69.2%, Shape: 97.4%) |
| :---: | :---: |
| ![dome_3node](assets/dome_3node.png) | ![threshold_decoy_4node](assets/threshold_decoy_4node.png) |

---

## Designed Sequences & Data

All top candidates per circuit (`*_full.json`, `*_designs.csv`) are committed under `results/graph_designs/<name>/`, alongside a consolidated top-3 summary table in [`designs_top3_summary.csv`](designs_top3_summary.csv).

---

## Quickstart

### 1. Design from preset or custom JSON
```bash
python3 scripts/design_graph.py --preset xor --allow-5mer --tune-conc --restarts 32 --steps 2500
python3 scripts/design_graph.py --config configs/circuits/and_5node.json --out-dir results/graph_designs --tune-conc --restarts 32 --steps 2500
```

### 2. Dense sweep & Monte Carlo failure diagnostics
```bash
python3 scripts/simulate_circuit.py --full-json results/graph_designs/and_5node/and_5node_full.json --conc-std 0.015 --n-mc 400
python3 scripts/plot_graph_mc.py --full-json results/graph_designs/cycle_c4/cycle_c4_full.json
```

### 3. 3D validation pipeline (Boltz-2 + PyRosetta)
```bash
python3 scripts/export_3d_jobs_graph.py --full-json results/graph_designs/*/*_full.json --top-n 1 --trimer-mode hubs --max-offtargets -1 --max-trimers 12
python3 scripts/analyze_boltz.py --boltz-dir results/boltz_out --manifest results/3d_inputs/manifest.csv --out results/boltz_3d_summary.csv
python3 scripts/score_rosetta.py --boltz-summary results/boltz_3d_summary.csv --manifest results/3d_inputs/manifest.csv --out-dir results/rosetta --out results/rosetta_3d_summary.csv --skip-existing
python3 scripts/scorecard_3d_graph.py --full-json results/graph_designs/and_5node/and_5node_full.json --manifest results/3d_inputs/manifest.csv --rosetta-summary results/rosetta_3d_summary.csv --out-dir results/3d_scorecards
```

---

### 4. JAX solver cross-check, ADAM `c0` tuning, 2D boundaries, and Banana benchmark
```bash
python3 scripts/check_eqconc_and_adam.py --full-json results/graph_designs/xor_4node/xor_4node_full.json --tune-adam --fix-reporter
python3 scripts/eval_refit_mc.py --full-json results/graph_designs/xor_7node/xor_7node_full.json --eqtk-polish
python3 scripts/design_16gates_shared.py --mode shared_ios --allow-5mer --eqtk-polish --workers 4 --n-mc 200 --out-dir results/shared_16gates
python3 scripts/design_2d_boundary.py --boundary bandpass_2 --use-seed --contour-fit --conc-scale 15 --off-max-pkd 4.1 --restarts 48 --steps 2500 --top-fit 24 --workers 4 --seed 42
python3 scripts/validate_and_fix_2d.py --mc-and-slippage --reports results/des_bounds_designs/angle_cfit_s15_seed/angle_report.json results/des_bounds_designs/bandpass_2_cfit_s15_seed/bandpass_2_report.json results/des_bounds_designs/full_circle_cfit_s15_seed/full_circle_report.json
python3 scripts/design_banana.py --topology monomer_3 --conc-scale 8 --allow-5mer --restarts 40 --steps 2500 --top-fit 24 --workers 4
```

---

## Repository Structure

```text
CC-any-graph/
├── configs/
│   ├── consensus_calibration.json   # 4-model Ridge fit (loo_r=0.917, loo_rmse=0.643)
│   └── circuits/                    # Arbitrary graph, logic gate & analog curve JSON specs
├── src/
│   ├── anchors.py                   # Experimental anchor datasets
│   ├── consensus.py                 # Symmetric + buffer-clean ConsensusModel & slippage_margin
│   ├── sequence_space.py            # PeptideSpec, mixed E/K barcodes, 3/35/4/5-mer spaces
│   ├── circuit_eq.py                # Generalized EQTK equilibrium + observables + MC
│   ├── graph_design.py              # Multi-start SA + Nelder-Mead concentration tuning
│   └── structure_3d.py              # Boltz-2 CIF structural metrics
├── scripts/
│   ├── calibrate.py                 # Refits consensus_calibration.json
│   ├── design_graph.py              # Main CLI (presets + --config)
│   ├── simulate_circuit.py          # Dense concentration sweep & MC failure modes
│   ├── make_extra_configs.py        # Reproduces extra gate/graph JSON configs
│   ├── plot_graph_mc.py             # 3-panel MC robustness plots for mode='graph'
│   ├── export_3d_jobs_graph.py      # Multi-circuit Boltz-2/ColabFold job exporter
│   ├── analyze_boltz.py             # Parses Boltz-2 outputs
│   ├── score_rosetta.py             # PyRosetta FastRelax + InterfaceAnalyzerMover
│   ├── scorecard_3d_graph.py        # 3D-EQTK consistency & Complete_3D scorecard
│   ├── make_3d_bench.py             # 37-case (48-job) experimental coiled-coil 3D benchmark
│   ├── eval_3d_bench.py             # Evaluates Boltz-2 + Rosetta benchmark (ROC AUC & gates)
│   ├── check_eqconc_and_adam.py     # EQTK vs JAX eq_conc verification & MC ADAM c0 tuning
│   ├── eval_refit_mc.py             # Per-draw c0 re-optimization MC & pipetting stress test
│   ├── design_16gates_shared.py     # All 16 Boolean gates sharing fixed (I1, I2, S)
│   ├── design_2d_boundary.py        # De novo 2D boundary design (des_bounds integration)
│   ├── validate_and_fix_2d.py       # 2D boundary v3 replot, register check & MC stress test
│   └── design_banana.py             # De novo Banana classifier design & concentration refitting
├── results/graph_designs/           # Committed *_full.json and *.csv designs per circuit
├── results/shared_16gates/          # Shared-(I1, I2, S) 16-gate designs, summaries & 4x4 grid
├── results/des_bounds_designs/      # Final 2D boundary designs (line, circle, quadratic, cubic_yd, angle, bandpass_2, full_circle)
├── results/banana_designs/          # Final Banana classifier designs (monomer_3, dimer_3_compact)
├── designs_top3_summary.csv         # Consolidated top-3 sequences & metrics across all 25 designs
└── assets/                          # Diagnostic plots
```

## 3D Validation Benchmark & Scorecard Calibration

The Boltz-2 + PyRosetta (`FastRelax` + `InterfaceAnalyzerMover`) filtering pipeline in `scripts/scorecard_3d_graph.py` was benchmarked and calibrated against an experimental panel of **37 coiled-coil systems (48 Boltz-2 2-mer/3-mer jobs, `n_samples=2`, `msa: empty`)** via `scripts/make_3d_bench.py` and `scripts/eval_3d_bench.py`:

1. **Orientation & Register Alignment (`Block 1`, 10 jobs):**
   - Boltz-2 achieves **7/7 (100%)** orientation accuracy on dimers (`cos_AB = -0.844 to -0.946` for 5 antiparallel dimers vs `+0.876 / +0.918` for parallel twins) and **16/16 (`best_3d_shift == 0`)** zero-slip alignment across all parallel 2-mer controls.
   - On the antiparallel up-down-up heterotrimer `apCCTri_BAN` (`CW`/`ACW`), Boltz-2 flips chains `A` and `B` parallel (`cos_AB = +0.88`, `iptm = 0.98`), though Rosetta interface complementarity flags suboptimal packing (`sc_value = 0.713–0.774`).
   - In `scorecard_3d_graph.py`, `SLIP3D` accounts for the intentional `+4` N-terminal register offset (`5 - 1 = 4` dashes) of 24-aa `35mer` peptides starting at heptad position `d` (`L...`), preventing false `-4` register-slip flags on in-register `4mer:35mer` reporter pairs (`min_Asn_CA = 5.62–5.66 A`).
2. **Dimer vs. Trimer Stoichiometry (`Block 2`, 11 peptides × `2x`/`3x`):**
   - Raw `dG_separated` systematically favors `3x` over `2x` even for true dimers (`GCN4_p1`, `GCN4_pIL`, `CC_pIL_I17N` are 4–17 REU deeper in `3x`), and single-helix `A_BC` extraction yields lower Voronoi `packstat` (`0.37–0.58`) than dimers.
   - All **5/5** obligate `Ile/Ile` trimers (`GCN4_pII`, `GCN4_pIqI`, `CC_pII_I13N/I20N/I27N`) fail directly at the `2x` dimer check (`iptm_2x = 0.427–0.601`, `sc_2x = 0.685–0.797`) with large `2x -> 3x` jumps (`iptm_3x = 0.903–0.937`, `ΔdG = -17 to -43 REU`).
   - Because `de novo` 4-heptad heterodimers also fold into `3x` bundles when forced into `3x` in Boltz-2 (`iptm ~ 0.90–0.94`, `pack ~ 0.49–0.57`), `scorecard_3d_graph.py` keeps strict core thresholds (`packstat >= 0.58`, `sc_value >= 0.76`, `delta_unsatHbonds <= 1.5`, with `obligate_homo` disabled via `--homotrimer-dimer-iptm-max -1.0`) as a **high-specificity heterotrimer-trap filter** (`0/3` false positives on Block 2 true dimers) rather than a general `Ile`-homotrimer classifier.
3. **Binders vs. Unstable / Off-Target Pairs (`Block 3`, 12 unambiguous dimers vs. 14 non-binders):**
   - **Failure of `packstat` on polar cores (`ROC AUC = 0.351`):** the legacy `--min-target-pack 0.595` cutoff rejected `5/12` true dimers (`apCC_Di = 0.496`, `Acid_a1:Base_a1 = 0.517`, `P3:P4 = 0.556`, `Acid_p1:Base_p1 = 0.566`, `P3:AP4mS = 0.580`) while passing hydrophobic non-binders (`N5:N8 = 0.687`, `N6:N7 = 0.670`).
   - **Top discriminators (`All 26` | `Length-matched 28–33 aa, n=23`):**
     - `dG_separated`: **`0.970` | `0.962`**
     - `same_chg_close` (pre-relax Boltz-2 structure): **`0.887` | `0.924`** (`0` on `9/9` heterodimers; catches `IAAL_E3/K3` homodimers where `FastRelax` masks repulsion with `unsat = 0`)
     - `dG_per_SASA100`: **`0.810` | `0.902`**
     - `sc_value`: **`0.804` | `0.848`**
   - **Calibrated dimer gate** (`iptm >= 0.90`, `packstat >= 0.48`, `sc_value >= 0.80`, `unsat <= 2.0`, `rmsd <= 2.0`, `|shift - exp| <= 2`, `same_chg_close <= 2`, `min_Asn_CA <= 7.5` when core Asn present):
     - Legacy gate (`pack >= 0.595`): `6/12` binders passed, `4/14` non-binders leaked.
     - Calibrated gate: **`9/12` binders passed (`8/9` heterodimers; `GCN4_pIL` misses due to surface `Asn21@f` and homodimer `same_chg=4`)** and only **`1/14` non-binders leaked** (**`0/13`** false positives across all 4-heptad off-targets and repulsive homodimers).
   - **Scope limit (3-heptad folding entropy):** the unfolded 21-aa control `VSAL_E3:K3` passes all 3D geometry checks (`iptm = 0.946`, `packstat = 0.686`, `sc_value = 0.828`, `unsat = 0`), confirming that 1D `Kd`-calibrated energetics remain essential for short 3-heptad stability.

---

## Preprint 3D Scorecard Summary (`MASTER_3d_scorecard.csv`)

Scoring all **23 candidate designs across 19 circuits/tasks** (`Rosetta controls n=16: r=+0.662, rho=+0.534`) yields **10/23 fully 3D-validated candidates (`8/19` unique circuits/tasks with `Passed_3D = True`)**:

- **Passed all 3D filters (`10/23`):**
  - **Logic gates (`4/15`):** `and_5node` (`D01`, `D02`), `xor_4node` (`D01`, `D02`)
  - **2D boundaries (`5/7`):** `line_s1`, `circle_cfit_s5_kmin2`, `quadratic_cfit_s10_seed`, `bandpass_2_cfit_s15_seed`, `full_circle_cfit_s15_seed`
  - **Banana classifier (`1/1`):** `monomer_3_4mer_s12` (`sc=0.84, unsat=2, RMSD=0.68`; previously falsely rejected by `LOW_PACK(C:D=0.544)`; `Max_Target_SameChg=3` occurs solely on an intentionally weak `<6.3` pKd edge, while all strong target edges across all 23 candidates have `same_chg_close <= 2`).
- **Flagged physical issues (`13/23`):**
  - `ANTI` flips / traps: `nand_6node D01` (`ANTI M1:Q1=-0.86`, `TRIMER_TRAP(trimer_I1_M1_M1)`, `UNSAT=3`), `nand_6node D02` (`5MER_TRAP homo_M2`), `nimply_4node_sink D01` (`ANTI I1:Q=-0.87`, `5MER_TRAP homo_I2`), `cubic_yd_4mer_cfit_s15_kmin0.5` (`ANTI A:B=-0.87`, `UNSAT=3`).
  - `UNSAT = 3–4` / borderline `2–3 REU` Rosetta `dG` noise (`HIER_GAP` / `HOMO_SASA` / `HOMO_GAP`): `yes_3node`, `not_4node`, `or_4node`, `nor_5node`, `imply_5node`, `xnor_5node (D01/D02)`, `or3_5node`, `angle_cfit_s15_seed`.

## Calibration Scope
- **1D model domain**: calibrated on 3–4 heptad canonical parallel dimers (`BN4:BN4` Kd = 48 uM, pKd = 4.32 is the sole homodimer anchor). Homodimers with pKd > 4.32 (e.g., prefer `dome_3node D08` over `D01`), 5-mers, mixed E/K antiparallel flips, register shifts, and trimer traps require 3D screening via `scorecard_3d_graph.py` prior to synthesis.
