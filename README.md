# 3D Radio Map Reconstruction and Base Station Site Planning

This repository contains the code, configurations, recorded results, and selected model checkpoints for three-sector radio-map reconstruction and base-station site planning. Commands below are run from the repository root on Linux. Install the Python packages in `requirements.txt` and the dataset-specific requirements before running an experiment.

The raw OpenStreetMap PBF files, generated Sionna-RT RSS tensors, and external datasets are not included. Set `THREE_SECTOR_DATA` to the generated `artifacts` directory. The source and generation steps are documented in [`three_sector_dataset/README.md`](three_sector_dataset/README.md).

```bash
export THREE_SECTOR_DATA=/path/to/three_sector_dataset/artifacts
python -m pip install -r requirements.txt
python -m pip install -r three_sector_dataset/requirements-local.txt
```

## Generate the three-sector dataset

Place the OSM PBF files under `three_sector_dataset/artifacts/pbf/` using the city IDs in `three_sector_dataset/configs/cities_25.yaml`. Plan the regions, extract buildings and roads, build scenes, then generate and validate RSS on a machine with Sionna-RT and a suitable GPU:

```bash
python three_sector_dataset/plan_regions.py
python three_sector_dataset/build_dataset.py --stage extract
python three_sector_dataset/build_dataset.py --stage scene
python -m pip install -r three_sector_dataset/requirements-remote.txt
python three_sector_dataset/build_dataset.py --stage rss
```

## Train the three-sector Radio Map model

The suite runs the baseline and seven ablations: zero-observation probability, no observation, projection-only input, no antenna gain, local line-of-sight approximation, wider feature channels, and unshared unfolding parameters. Set the GPU in `configs/three_sector_rss.yaml` as needed. The suite uses the saved `outputs/` paths; copy the repository elsewhere before rerunning it if you want to preserve the included checkpoints.

```bash
bash scripts/run_three_sector_suite.sh
```

The separate `three_sector_rss` baseline can be run with:

```bash
python run_experiment.py train --config configs/three_sector_rss.yaml \
  --gpu 0 --set experiment.name=three_sector_rss
```

Recorded metrics and best checkpoints are under `outputs/three_sector_dataset/`; see [`RESULTS.md`](outputs/three_sector_dataset/RESULTS.md). To plot predictions from a checkpoint:

```bash
python scripts/plot_three_sector_predictions.py \
  --checkpoint outputs/three_sector_dataset/baseline/three_sector_baseline/best.pt \
  --mode zero --count 4
```

## Compare 3D interpolation baselines

The comparison evaluates 3D-RBF and 3D-Kriging with the same sparse observations and held-out voxels. Its code is included; no separate result file was saved in this archive.

```bash
python -m pip install -r compare_3d_interpolation/requirements.txt
python compare_3d_interpolation/compare.py \
  --data-root "$THREE_SECTOR_DATA" --max-samples 12 \
  --observations 512 --evaluation-points 10000 \
  --output compare_3d_interpolation/results
```

## Compare site-planning methods

The planning comparison covers Amsterdam West, Barcelona Northwest, and Berlin East with two to seven new sites. It compares RT-based greedy planning, direct-RT Beam search with one-site swap and frequency refinement, and the same search using Radio Map candidate predictions with a final RT audit. The existing site's map always comes from RT.

```bash
python -m site_planning.run_rt_baseline \
  --manifest site_planning/outputs/site_planning/v4_radiomap_regions.json \
  --data-root "$THREE_SECTOR_DATA" \
  --dataset-code three_sector_dataset --gpu 0 \
  --budgets 2 3 4 5 6 7 \
  --output reproduced/rt_baseline.json

python -m site_planning.compare_radiomap_beam_rt \
  --manifest site_planning/outputs/site_planning/v4_radiomap_regions.json \
  --data-root "$THREE_SECTOR_DATA" \
  --radiomap-checkpoint site_planning/outputs/three_sector_planning_finetune/best.pt \
  --config site_planning/evaluation.json \
  --device cuda:0 --parallel \
  --k-min 2 --k-max 7 --top-m 16 --beam-width 3 \
  --output reproduced/radiomap_beam_rt.json
```

The saved comparison and the greedy → Beam → swap/refinement stage results are summarized in [`site_planning_experiment_summary.md`](site_planning/outputs/site_planning/site_planning_experiment_summary.md). Stage metrics are in `v4_radiomap_random_p0.json`; the separate swap and refinement coverage gains were not recorded.

## Benchmark planning time

This command times Radio Map generation, greedy search, and Beam search with swap and refinement for Amsterdam West, seven new sites. Use `--map-source rt --skip-rt` to time only the two searches on existing RT maps. Add `--rt-all-candidates` when timing fresh RT generation for every site.

```bash
python -m site_planning.benchmark_pipeline \
  --region amsterdam_west --k 7 --map-source radiomap \
  --data-root "$THREE_SECTOR_DATA" --device cuda:0 \
  --repeats 20 \
  --output-dir reproduced/pipeline_benchmark
```

Recorded benchmark files are under `site_planning/outputs/site_planning/pipeline_benchmark/` and `pipeline_benchmark_rt_k7/`.

## Evaluate Radio Map prediction error and RT audit

```bash
python -m site_planning.measure_radiomap_region_rmse \
  --checkpoint site_planning/outputs/three_sector_planning_finetune/best.pt \
  --data-root "$THREE_SECTOR_DATA" \
  --split site_planning/outputs/site_planning/v4_radiomap_split.json \
  --output reproduced/radiomap_three_region_rmse.json
```

The site-selection and coverage audit is also recorded in `radiomap_beam_rt.json`.

## Diagnose coverage gains and interference

The diagnostic evaluates how newly placed sites increase coverage and invalidate previously covered voxels under different SINR thresholds. Additional dense-candidate and greedy/Beam headroom JSON files are stored beside its output.

```bash
python -m site_planning.diagnose_greedy_competition \
  --manifest site_planning/outputs/site_planning/v4_radiomap_regions.json \
  --data-root "$THREE_SECTOR_DATA" --budget 7 \
  --sinr-thresholds 0 10 20 \
  --output reproduced/greedy_competition_diagnostic.json
```

The saved site-planning comparison uses Radio Map validation regions; it is not an independent test-set result. Some checkpoint configurations record the original training data path, so reproducing the exact Radio Map comparison may require placing data at that path or training a new checkpoint with the new path.
