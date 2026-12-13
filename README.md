# Radio Map and BS Site Planning Experiments

Selected experiment archive from `results_on_autodl`. This repository contains code, configurations, summaries, metrics, and best model checkpoints for:

- A1: Three-sector baseline and separate RSS run.
- A2: Seven three-sector ablations.
- A5: 3D interpolation comparison code (no separate saved result file).
- B1: RT greedy, RT Beam, and Radio Map Beam comparison across three validation regions and K=2..7.
- B2: Greedy, Beam, and combined swap/refinement stage results.
- B3: Amsterdam West K=7 timing benchmarks.
- B4: Radio Map prediction error and RT audit.
- B5: Greedy/Beam coverage competition diagnostics.

Start with `outputs/three_sector_dataset/RESULTS.md` and `site_planning/outputs/site_planning/site_planning_experiment_summary.md`. Raw Sionna-RT propagation tensors and external datasets are excluded. Existing configs may refer to the original data location; set data paths before rerunning.
