# CC-any-graph

Universal 1D + EQTK / JAX framework for *de novo* coiled-coil peptide design across arbitrary interaction graphs, Boolean logic gates, and analog concentration-response curves.

Extended from [coiled-coil-consensus](https://github.com/MyrtleLovesCCSDT/coiled-coil-consensus) (YES-gate pipeline) to support:
- **`mode: "graph"`**: arbitrary target interaction topologies, edge hierarchies, and off-target/homodimer suppression.
- **`mode: "truth_table"`**: all 16 two-input Boolean functions (covering all 10 non-trivial input-permutation equivalence classes under unified `free_frac(S)` fluorophore-quencher readout, comparing compact `I1:I2`-sink vs Fig. S4 topologies for `NIMPLY`, `XOR`, `XNOR`, plus a shared-`(I1, I2, S)` 16-gate library), 3-input `OR` (`or3_5node`), and dual-output `ortho2_6node`.
- **`mode: "curve"`**: quantitative concentration-response curves (quadratic decay, prozone bandpass domes, and decoy-buffered sharp threshold switches).
- **2D nonlinear decision boundaries & Banana benchmark**: inverse design of compact peptide classifiers in continuous `(X, Y)` concentration space (`design_2d_boundary.py`, `design_banana.py`).

---

## Summary of 1D + EQTK / JAX Results

All pairwise 1D affinities are computed with symmetric `(A,B)/(B,A)` scoring and clean buffer resets in `src/consensus.py`, and final design metrics are recomputed directly from the saved `pkd_matrix` and `c0_uM`.

Two static Monte Carlo stages are reported alongside adaptive titration (`Refit-c0 MC`):
1. **`Design MC` (`design_graph.py`, `n_mc = 200`, `sigma_pKd = 0.643`)**: post-SA ranking stage with `mc_conc_rel_std = 0.0` for all configs except `xor_4node` (`0.05`).
2. **`Sim MC` (`simulate_circuit.py`, `n_mc = 400`, `sigma_pKd = 0.643`, `conc_std = 0.015`)**: dense diagnostic sweep modeling `1.5%` nanoliter dispenser pipetting noise (matching all diagnostic plots in `assets/`).

### Logic Circuits (`mode: "truth_table"`, unified `free_frac(S)` readout)

All two-input, 3-input, and dual-output logic gates share the exact same fluorophore-on-`S` / quencher-on-`Q` readout (`free_frac(S)`, unlabeled `I`/`M` that never directly bind `S`). For `NIMPLY`, `XOR`, and `XNOR`, both compact coiled-coil-native `I1:I2`-sink topologies (`4–5` nodes) and strict Fig. S4 topologies (`6–7` nodes, no `I1:I2` edge) are benchmarked side by side.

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

---

### Titration-Rescued MC (`eval_refit_mc.py`, `run_refit_fig2c.sh`)

To model wet-lab concentration titration after peptide synthesis, `scripts/eval_refit_mc.py` draws `n_mc = 200` paired symmetric `pKd` perturbations (`sigma_pKd = 0.643`), independently re-optimizes `c0` in `[0.1, 20.0] uM` (fixed `S`, 6-start vectorized JAX `ADAM` + exact `EQTK` verification and Nelder-Mead polish), and evaluates pipetting stability (`conc_std = 0.015`, `n_pip = 10` per `pKd` draw -> `2000` samples) at the **unified strict threshold (`Delta >= 0.425, Fold >= 3.825x`, i.e., `0.85` of standard `0.50 / 4.5` targets)**:

| Circuit (`D01`) | Topology Class | Static MC (`+1.5% pip`) | Refit MC (`+1.5% pip`) | Refit `med_Delta` | Refit `med_Fold` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `yes_3node` | Compact (Fig. 2C) | `93.5%` | **`99.5%`** | `0.968` | `54.8x` |
| `not_4node` | Compact (Fig. 2C) | `83.7%` | **`96.8%`** | `0.926` | `23.5x` |
| `or_4node` | Compact (Fig. 2C) | `90.0%` | **`98.5%`** | `0.926` | `28.6x` |
| `nor_5node` | Compact (Fig. 2C) | `91.5%` | **`99.0%`** | `0.936` | `35.2x` |
| `and_5node` | Compact (Fig. 2C) | `78.5%` | **`97.5%`** | `0.821` | `15.3x` |
| `nand_6node` | Compact (Fig. 2C) | `37.2%` | **`87.4%`** | `0.711` | `6.5x` |
| `imply_5node` | Compact (Fig. 2C) | `84.4%` | **`98.9%`** | `0.906` | `24.2x` |
| `nimply_4node_sink` | Compact (Fig. 2C, `I1:I2` sink) | `85.4%` | **`99.0%`** | `0.932` | `26.4x` |
| `xor_4node` | Compact (Fig. 2C, `I1:I2` sink) | `36.5%` (`37.0%` exact) | **`70.2%`** (`75.0%` exact) | `0.647` | `4.4x` |
| `xnor_5node` | Compact (Fig. 2C, `I1:I2` sink) | `16.9%` | **`65.8%`** | `0.574` | `4.2x` |
| `or3_5node` | 3-input OR (Fig. 2C) | `94.5%` | **`99.0%`** | `0.961` | `69.3x` |
| `nimply_6node` | Fig. S4 (`I1:I2`-free) | `31.6%` | **`86.0%`** | `0.708` | `5.1x` |
| `xor_7node` | Fig. S4 (`I1:I2`-free) | `1.0%` (`1.0%` exact) | **`29.3%`** (`32.0%` exact) | `0.420` | `3.2x` |
| `xnor_7node` | Fig. S4 (`I1:I2`-free) | `0.0%` (`0.0%` exact) | **`18.6%`** (`20.5%` exact) | `0.393` | `2.9x` |

Across all 11 compact gates in Fig. 2C, `Refit-c0 MC` yields **`65.8%–99.5%`** survival at the unified strict threshold (with **9/11 gates >= 87.4%**), and rescues 7-node cascades from `~0–1%` to `18.6%–29.3%`. Results are saved in `results/refit_fig2c_d0.425_f3.825.csv`.

---

### Shared-`(I1, I2, S)` 16-Gate Library (`design_16gates_shared.py`, `audit_shared_16gates.py`)

Using `scripts/design_16gates_shared.py` (`--allow-5mer` on `I1, I2, M*`, fixed `S = 0.4 uM`, `--off-max 4.6 --homo-max 4.4`, no `I1:I2` edge), all 16 two-input Boolean functions were designed sharing identical `(I1, I2, S)` sequences (`results/shared_16gates/`):
- **Strict 12-peptide Fig. S4 library (`strict12`, `n_mc = 150`, `0.425 / 3.825x`)**: tested across 6 diverse unconstrained `XOR` anchors; all 6 fail to build a robust `XNOR` (`Delta_XNOR = 0.11–0.28` pre-tuning). For the best anchor (`D03`), `15/16` gates achieve `Nom Delta = 0.419–1.000` (`Refit MC = 18.9%–100.0%`), whereas `XNOR` drops to `Nom Delta = 0.376, Fold = 1.9x` (`Refit MC = 2.3%` strict / `12.3%` alt) due to electrostatic crowding among `Q1/Q3/Q4` binding shared `S` and cross-talk with `M1/M2` in `NIMPLY`.
- **Modular shared-`(I1, I2, S)` library (`shared_ios` / Mode B, `n_mc = 200`, `+1.5% pip`)**: screening `XNOR` across 6 top unconstrained `XOR` anchors resolves the compatibility bottleneck (5/6 fail on `XNOR`, while `D01` succeeds), yielding **16/16 working gates using only 19 unique peptides total**:
  - `3` shared core peptides (`I1`: 28 aa, charge `-2`, homo `2.79`; `I2`: 35 aa, charge `-2`, homo `3.40`; `S`: 24 aa `35mer`, charge `+2`, homo `2.53`, fixed at `0.4 uM`);
  - `4` `XOR`-branch peptides (`M1, M2, Q1, Q2`) generating **7 gates by subsetting** (`XOR, OR, NAND, NOT_I1, NOT_I2, CONST_0, CONST_1`);
  - `4` `XNOR`-branch peptides (`M3, M4, Q3, Q4`) generating **6 gates by subsetting** (`XNOR, AND, IMPLY_I1, IMPLY_I2, ID_I1, ID_I2`);
  - dedicated `{Q, M}` adapters only for the 3 cross-branch gates (`NOR`: `M5, Q1`; `NIMPLY_I1`: `M, Qa, Qb`; `NIMPLY_I2`: `M, Qa, Qb`).
- **1D & Threshold Audit (`scripts/audit_shared_16gates.py`, `results/shared_16gates/audit_16gates.csv`)**:
  - Exact matrix/equilibrium verification (`max |Δvals_nom| = 0.0e+00` across all 16 gates).
  - `100%` `PAR` and `shift = 0` on all non-`S` intended edges (`min_slip = 9.7–32.7`, `>= 18.3` for 15/16 gates).
  - Strict `Fold >= 3.825x` vs `4.00x` Static MC check shows virtually no difference (mean `50.8%` vs `50.2%`).
  - Unused-input check (`+I1/+I2 = 20 uM` added to `CONST_0, CONST_1, ID_I1, ID_I2, NOT_I1, NOT_I2`): all 6 remain nominally functional (`NomD = 0.478–0.948`); without `c0` re-tuning, `CONST_0 (77.0%)`, `CONST_1 (63.0%)`, `ID_I1 (70.0%)`, and `ID_I2 (70.5%)` remain statically robust, whereas `NOT_I1 (19.4%)` and `NOT_I2 (26.0%)` drop statically due to `~5.2–5.4 pKd` `I1:M2 / I2:M1` crosstalk (when treated as 0/1-input subcircuits without unused inputs, `Refit MC` is `69.9%–100.0%`).

| Gate | Targets (`00,10,01,11`) | Nom `Delta` (`Fold`) | Strict `0.425 / 3.83x` (`Static -> Refit`) | Operational `0.35 / 2.50x` (`Static -> Refit`) | Worst Off / Homo pKd | Min Slip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `CONST_0` | `0000` | `0.979` (`-`) | `93.5% -> 93.5%` | `93.5% -> 93.5%` | `- / 3.86` | `22.0` |
| `AND` | `0001` | `0.790` (`19.2x`) | `48.8% -> 82.3%` | `64.8% -> 94.5%` | `4.83 / 4.17` | `27.9` |
| `NIMPLY_I2` (`I2 & ~I1`) | `0010` | `0.525` (`6.2x`) | `14.9% -> 36.4%` | `27.1% -> 60.2%` | `5.01 / 4.59` | `22.0` |
| `ID_I1` (`I1`) | `0101` | `0.925` (`42.1x`) | `90.8% -> 98.0%` | `95.5% -> 99.0%` | `3.09 / 2.79` | `32.7` |
| `NIMPLY_I1` (`I1 & ~I2`) | `0100` | `0.716` (`13.9x`) | `45.2% -> 81.8%` | `61.0% -> 92.8%` | `4.69 / 3.63` | `24.1` |
| `ID_I2` (`I2`) | `0011` | `0.847` (`23.0x`) | `76.0% -> 90.5%` | `84.5% -> 96.7%` | `3.81 / 4.17` | `27.9` |
| `OR` | `0111` | `0.844` (`17.6x`) | `64.1% -> 91.1%` | `80.2% -> 96.5%` | `3.81 / 3.40` | `25.0` |
| `XOR` | `0110` | `0.547` (`4.8x`) | `0.5% -> 31.6%` | `10.8% -> 56.4%` | `5.40 / 4.50` | `22.0` |
| `XNOR` | `1001` | `0.522` (`4.7x`) | `6.5% -> 30.0%` | `15.8% -> 54.7%` | `5.55 / 4.17` | `27.9` |
| `NOR` | `1000` | `0.522` (`17.8x`) | `36.2% -> 75.0%` | `53.1% -> 90.8%` | `4.70 / 5.33` | `9.7` |
| `NOT_I2` | `1100` | `0.719` (`18.4x`) | `63.2% -> 89.0%` | `75.2% -> 96.3%` | `4.52 / 4.50` | `22.0` |
| `IMPLY_I1` (`~I1 \| I2`) | `1011` | `0.715` (`14.2x`) | `48.8% -> 82.0%` | `68.5% -> 89.3%` | `4.98 / 4.17` | `27.9` |
| `NOT_I1` | `1010` | `0.556` (`10.3x`) | `37.4% -> 69.9%` | `55.9% -> 83.6%` | `5.19 / 3.86` | `22.0` |
| `IMPLY_I2` (`I1 \| ~I2`) | `1101` | `0.739` (`17.4x`) | `61.6% -> 85.5%` | `77.0% -> 94.7%` | `4.83 / 3.40` | `28.9` |
| `NAND` | `1110` | `0.584` (`9.2x`) | `24.9% -> 58.3%` | `38.0% -> 81.9%` | `5.40 / 4.50` | `22.0` |
| `CONST_1` | `1111` | `1.000` (`-`) | `100.0% -> 100.0%` | `100.0% -> 100.0%` | `- / 2.53` | `-` |
| **Mean (all 16 gates)** | - | `0.720` (`-`) | **`50.8% -> 74.7%`** | **`62.6% -> 86.3%`** | - | - |

![shared_16gates_modeB](assets/shared_16gates_modeB.png)

---

### Threshold-Free Geometric-Mean MC (`eval_geom_mean_mc.py`, `eval_refit_geom_mean_mc.py`)

Evaluates Boolean gate survival without arbitrary `Delta` or `Fold` cutoffs using Nikitin's per-realization max-min geometric-mean threshold ($T_{\text{geom}} = \sqrt{y_{\min}\cdot y_{\max}}$ computed independently from each realization's own $M$ normalized outputs, passing iff all True $> T_{\text{geom}}$ and all False $< T_{\text{geom}}$; constant gates `CONST_0`/`CONST_1` retain $y_k \le 0.20$ / $y_k \ge 0.80$).

- **`eval_geom_mean_mc.py`** (`n_mc = 400`, `sigma_pKd = 0.643`, `conc_std = 0.015`, `seed = 42`): static per-realization geometric-mean MC (`results/geom_mean_shared16_mc400.csv`, `results/geom_mean_shared16_audit200x10.csv`, `results/geom_mean_alt_topologies_mc400.csv`, `results/geom_mean_compact11_mc400.csv`).
- **`eval_refit_geom_mean_mc.py`** (`n_mc = 400`, `n_pip = 1`, `sigma_pKd = 0.643`, `conc_std = 0.015`, `[0.1, 20.0] uM`, fixed reporter `S`, `--eqtk-polish`): paired `Static` vs `Refit-c0` MC where `c0` is re-optimized per $pK_d$ draw via JAX `ADAM` + exact `EQTK` Nelder-Mead polish to maximize log-margin around $T_{\text{geom}}$ (`results/geom_mean_refit_shared16.csv`, `results/geom_mean_refit_alt_topologies.csv`, `results/geom_mean_refit_compact11.csv`).

#### Shared-`(I1, I2, S)` 16 Gates (`T_geom`)

| Gate | Static `eval_geom` (`n=400`) | Paired `Static -> Refit (+pip)` (`n=400`) | `Refit` `med_Delta` | `Refit` `med_Fold` |
| :--- | :---: | :---: | :---: | :---: |
| `CONST_0` | `95.0%*` | `94.2%* -> 94.2%*` | `-` | `-` |
| `AND` | `59.0%` | `57.0% -> 99.8%` | `0.694` | `10.7x` |
| `NIMPLY_I2` | `37.8%` | `39.2% -> 98.8%` (`99.5%` exact) | `0.387` | `3.2x` |
| `ID_I1` | `100.0%` | `100.0% -> 100.0%` | `0.902` | `23.2x` |
| `NIMPLY_I1` | `54.5%` | `51.2% -> 99.8%` | `0.642` | `9.5x` |
| `ID_I2` | `100.0%` | `100.0% -> 100.0%` | `0.809` | `18.5x` |
| `OR` | `97.8%` | `98.2% -> 100.0%` | `0.742` | `11.4x` |
| `XOR` | `44.5%` | `38.0% -> 99.8%` | `0.397` | `2.9x` |
| `XNOR` | `38.5%` | `39.8% -> 98.5%` (`99.2%` exact) | `0.411` | `2.5x` |
| `NOR` | `98.0%` | `96.8% -> 100.0%` | `0.571` | `9.0x` |
| `NOT_I2` | `100.0%` | `100.0% -> 100.0%` | `0.717` | `10.3x` |
| `IMPLY_I1` | `95.5%` | `94.2% -> 99.8%` | `0.666` | `8.1x` |
| `NOT_I1` | `99.8%` | `100.0% -> 100.0%` | `0.598` | `6.7x` |
| `IMPLY_I2` | `97.2%` | `97.2% -> 100.0%` | `0.744` | `10.0x` |
| `NAND` | `90.0%` | `90.5% -> 99.8%` | `0.520` | `4.8x` |
| `CONST_1` | `100.0%*` | `100.0%* -> 100.0%*` | `-` | `-` |
| **Mean (all 16)** | `81.7%` | **`81.0% -> 99.4%`** | - | - |
| **Mean (non-const 14)** | `79.5%` | **`78.7% -> 99.7%`** (`98.5%–100.0%`) | - | - |

*(In the `200 x 10` audit protocol, static `Geom_MM` averages `80.9%` across all 16 gates and `78.7%` across the 14 nonconstant gates.)*

#### Standalone & Alternative Topologies (`T_geom`, `D01`)

| Circuit | Class | Static `eval_geom` (`n=400`) | Paired `Static -> Refit (+pip)` (`n=400`) | `Refit` `med_Delta` | `Refit` `med_Fold` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `yes_3node` | Compact 11 (Fig. S1) | `100.0%` | `100.0% -> 100.0%` | `0.968` | `54.2x` |
| `not_4node` | Compact 11 (Fig. S1) | `100.0%` | `100.0% -> 100.0%` | `0.924` | `21.9x` |
| `or_4node` | Compact 11 (Fig. S1) | `99.8%` | `100.0% -> 100.0%` | `0.925` | `26.9x` |
| `nor_5node` | Compact 11 (Fig. S1) | `99.8%` | `99.2% -> 100.0%` | `0.935` | `35.2x` |
| `and_5node` | Compact 11 (Fig. S1) | `77.2%` | `76.5% -> 99.5%` | `0.807` | `32.8x` |
| `nand_6node` | Compact 11 (Fig. S1) | `98.0%` | `97.8% -> 100.0%` | `0.690` | `10.2x` |
| `imply_5node` | Compact 11 (Fig. S1) | `99.8%` | `100.0% -> 100.0%` | `0.903` | `24.6x` |
| `nimply_4node_sink` | Compact 11 (Fig. S1) | `98.5%` | `96.8% -> 100.0%` | `0.925` | `27.7x` |
| `xor_4node` | Compact 11 (Fig. S1) | `95.2%` | `95.2% -> 100.0%` | `0.627` | `6.1x` |
| `xnor_5node` | Compact 11 (Fig. S1) | `89.5%` | `87.2% -> 99.8%` | `0.567` | `4.7x` |
| `or3_5node` | Compact 11 (Fig. S1) | `100.0%` | `100.0% -> 100.0%` | `0.960` | `74.2x` |
| `nimply_6node` | Fig. S4 (`I1:I2`-free) | `56.8%` | `57.5% -> 99.5%` | `0.663` | `8.3x` |
| `xor_7node` | Fig. S4 (`I1:I2`-free) | `47.0%` | `43.5% -> 100.0%` | `0.430` | `3.0x` |
| `xnor_7node` | Fig. S4 (`I1:I2`-free) | `43.0%` | `41.5% -> 99.8%` | `0.393` | `2.6x` |
| `ortho2_6node` | Dual orthogonal YES | `100.0%` | `100.0% -> 100.0%` | `0.893` | `20.1x` |
| **Mean (Compact 11)** | - | `96.2%` | **`95.7% -> 99.9%`** (`99.5%–100.0%`) | - | - |
| **Mean (All 15)** | - | `87.0%` | **`86.4% -> 99.9%`** (`99.5%–100.0%`) | - | - |

---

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

### 3. JAX solver cross-check, `Refit-c0` MC, 16-gate shared library, 2D boundaries, and Banana benchmark
```bash
python3 scripts/check_eqconc_and_adam.py --full-json results/graph_designs/xor_4node/xor_4node_full.json --tune-adam --fix-reporter
python3 scripts/eval_refit_mc.py --full-json results/graph_designs/xor_7node/xor_7node_full.json --eqtk-polish
./scripts/run_refit_fig2c.sh 0.425 3.825
python3 scripts/design_16gates_shared.py --mode shared_ios --allow-5mer --eqtk-polish --workers 4 --n-mc 200 --out-dir results/shared_16gates
python3 scripts/audit_shared_16gates.py --json results/shared_16gates/shared_ios_full.json
python3 scripts/eval_geom_mean_mc.py --detailed
python3 scripts/eval_refit_geom_mean_mc.py --n-mc 400 --n-pip 1 --eqtk-polish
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
│   └── graph_design.py              # Multi-start SA + Nelder-Mead concentration tuning
├── scripts/
│   ├── calibrate.py                 # Refits consensus_calibration.json
│   ├── design_graph.py              # Main CLI (presets + --config)
│   ├── simulate_circuit.py          # Dense concentration sweep & MC failure modes
│   ├── make_extra_configs.py        # Reproduces extra gate/graph JSON configs
│   ├── plot_graph_mc.py             # 3-panel MC robustness plots for mode='graph'
│   ├── check_eqconc_and_adam.py     # EQTK vs JAX eq_conc verification & MC ADAM c0 tuning
│   ├── eval_refit_mc.py             # Per-draw c0 re-optimization MC & pipetting stress test
│   ├── run_refit_fig2c.sh           # Batch Refit-c0 MC benchmark across all 14 Fig. 2C/S4 gates
│   ├── design_16gates_shared.py     # All 16 Boolean gates sharing fixed (I1, I2, S)
│   ├── audit_shared_16gates.py      # 1D quality, peptide count & unused-input audit for shared_16gates
│   ├── eval_geom_mean_mc.py         # Per-realization Nikitin geometric-mean MC evaluation
│   ├── eval_refit_geom_mean_mc.py   # Paired Static vs Refit-c0 MC under geometric-mean threshold
│   ├── design_2d_boundary.py        # De novo 2D boundary design (des_bounds integration)
│   ├── validate_and_fix_2d.py       # 2D boundary v3 replot, register check & MC stress test
│   └── design_banana.py             # De novo Banana classifier design & concentration refitting
├── results/graph_designs/           # Committed *_full.json and *.csv designs per circuit
├── results/shared_16gates/          # Shared-(I1, I2, S) 16-gate designs, summaries, audit & 4x4 grid
├── results/des_bounds_designs/      # Final 2D boundary designs (line, circle, quadratic, cubic_yd, angle, bandpass_2, full_circle)
├── results/banana_designs/          # Final Banana classifier designs (monomer_3, dimer_3_compact)
├── designs_top3_summary.csv         # Consolidated top-3 sequences & metrics across all 25 designs
└── assets/                          # Diagnostic plots
```

## Calibration Scope
- **1D model domain**: calibrated on 3–4 heptad canonical parallel dimers (`BN4:BN4` Kd = 48 uM, pKd = 4.32 is the sole homodimer anchor). Homodimers with pKd > 4.32 (e.g., prefer `dome_3node D08` over `D01`), 5-mers, mixed E/K antiparallel flips, register shifts, and higher-order oligomerization traps lie outside the 1D parallel-dimer calibration set and require structural pre-screening or experimental validation prior to synthesis.
