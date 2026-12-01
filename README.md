# Geometry-Calibrated Earthquake Displacements

Reproducible research on three-component earthquake displacement estimation from two radar viewing directions and sparse GNSS measurements. The implementation separates the radar-observable plane from its unresolved null direction, calibrates geometric uncertainty regions, and evaluates point estimates, simultaneous coverage, coordinate bounds, and sign decisions.

The package includes observations from the 2016 Meinong earthquake and the 2019 Ridgecrest sequence, elastic half-space simulations, published Gentoo comparison code, controlled LOS perturbations, tests, and recorded experiment results. The comparisons characterize accuracy, calibration, geometric sensitivity, and computational cost under their stated configurations.

## Environment

The recorded environment uses Python 3.12.1 and the versions pinned in `requirements.txt`. Install a C compiler and a Fortran compiler, such as `gfortran`, for the `okada-wrapper` extension. The numerical experiments use CPU processes; no accelerator is required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python verify_sources.py
```

`verify_sources.py` checks SHA256 hashes of the original data and included upstream implementation against `manifests/source_sha256.json`. Third-party licenses and source provenance are documented in [DATA_LICENSES.md](DATA_LICENSES.md).

## Reproduce the complete experiment suite

Run commands from this directory. The orchestrator executes stages sequentially, stops on an unsuccessful command, and records its configuration and timings. Defaults use eight workers for the smaller experiments, two Gentoo workers, and one worker for each larger published-setting fit, using four numerical threads for Meinong and two for Ridgecrest.

```bash
python run_all.py --dry-run
python run_all.py --force-gentoo
```

`--force-gentoo` recomputes the included Gentoo prediction caches. Without this flag, those caches are reused when present. Use `--force-gentoo` whenever the observations or fitting configuration have changed. Other stages regenerate their recorded results. Configuration values are centralized in `configs/reproduction.json`; `--workers 4` lowers the process count for the primary experiments. To run selected stages:

```bash
python run_all.py --stages verify prepare tests primary simulation levels sensitivity directions
python run_all.py --stages gentoo gentoo_balanced published perturbation matched_datum summaries uncertainty --force-gentoo
```

The larger published-setting fits are the most expensive stage. They use an active-set ceiling of 8,000 observations and the source demonstration's stopping tolerances; the realized active set can be smaller. These two fits use seed 1000 and are separate from the repeated comparisons at 400 and 1,200 active-observation ceilings.

## Individual experiments

Rebuild the station products from the included source observations, then create separate sensitivity subsets:

```bash
python prepare_data.py --event meinong --radius-km 2
python prepare_data.py --event ridgecrest --radius-km 2
python prepare_data.py --event meinong_radius1
python prepare_data.py --event ridgecrest_geometry_domain
```

Run 200 repeated splits for each event and each random/spatial partition scheme; 100 simulations for each of nine source/noise scenarios; and 200 random splits across nominal coverage levels:

```bash
python run_experiments.py --datasets meinong ridgecrest --repeats 200 --workers 8 --tag primary
python simulate.py --repeats 100 --workers 8
python evaluate_levels.py --repeats 200 --workers 8
python run_experiments.py --datasets ridgecrest_geometry_domain meinong_radius1 --repeats 200 --workers 4 --tag sampling_sensitivity
```

Point-estimation comparisons also include Zero-North, a three-component reference GP, its null projection, and the North-constrained GP. The simulation combines strike-slip, dip-slip, and oblique rectangular dislocations with independent noise, coherent atmospheric noise, and localized cycle slips. Each generated population has 120 sites, divided into 48 training, 48 calibration, and 24 test sites. Nominal-level experiments use miscoverage values 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, and 0.50.

For the primary Gentoo comparison, the following commands reproduce 20 seeds at each 400/1,200 observation ceiling using original combined InSAR tags, published stopping tolerances, and a maximum of 200 optimizer iterations. Add `--force` to recompute existing predictions.

```bash
python src/run_gentoo_baselines.py --event meinong --active-size 400 --start-seed 1000 --count 20 --workers 2 --maxiter 200 --published-stopping --force
python src/run_gentoo_baselines.py --event meinong --active-size 1200 --start-seed 1000 --count 20 --workers 2 --maxiter 200 --published-stopping --force
python src/run_gentoo_baselines.py --event ridgecrest --active-size 400 --start-seed 1000 --count 20 --workers 2 --maxiter 200 --published-stopping --force
python src/run_gentoo_baselines.py --event ridgecrest --active-size 1200 --start-seed 1000 --count 20 --workers 2 --maxiter 200 --published-stopping --force
python run_all.py --stages gentoo_balanced --force-gentoo
python run_all.py --stages published --force-gentoo
python src/summarize_gentoo.py --event meinong
python src/summarize_gentoo.py --event ridgecrest
```

The Gentoo wrapper retains the upstream source, isolates training GNSS, calculates full posterior cross-component covariance, and checks its diagonal against the source implementation. Primary comparisons retain the source combined InSAR tags and stopping conventions (minimum 800 InSAR selections, gain tolerance 5e-4, variance tolerance 1.2e-3, subject to the active-set ceiling). The `gentoo_balanced` stage repeats the earlier sensitivity configuration with separate track tags, forced 400/1,200 budgets, and 100 optimizer iterations. The single 8,000-ceiling audits use the published stopping settings and 200 optimizer iterations. Dedicated `gentoo_<event>_published_runs.csv`/`_published_summary.csv` and `_balanced_runs.csv`/`_balanced_summary.csv` preserve the configuration distinction; rows also distinguish the active-set ceilings. The smooth-kernel Ridgecrest comparison is a stated configuration; results do not rank every fault-aware or variational configuration of the upstream method.

The controlled perturbation experiment retains the balanced configuration to test that estimator separately from the primary published-setting comparison. It uses six seeds per event and nominal peak amplitudes of 0, 10, and 30 mm, with the same coherent field sampled consistently into both map and station observations:

```bash
python los_perturbation.py --datasets meinong ridgecrest --start-seed 1000 --count 6 --amplitudes-mm 0 10 30 --workers 2
```

It compares null, observable, and ENU responses for OAC, the explicitly balanced Gentoo sensitivity configuration with 400 active observations and 100 optimizer iterations, a GNSS-only control, and a North-constrained GP control. The latter fixes geographic North to its GNSS-only estimate while solving East and Up from corrected LOS. GNSS and viewing geometry remain fixed. [LOS_PERTURBATION.txt](LOS_PERTURBATION.txt) specifies the field, projection metrics, complete-refitting convention, and interpretation.

## Directional, preprocessing, and randomization analyses

```bash
python evaluate_directions.py --datasets meinong ridgecrest --repeats 200 --workers 8
python matched_datum.py --datasets meinong ridgecrest --start-seed 1000 --count 20 --active-size 400 --maxiter 200 --workers 2
python summarize_randomization.py
```

`evaluate_directions.py` projects the existing joint prediction regions onto the ascending LOS, descending LOS, and local null directions, all determined by viewing geometry. It writes `directional_runs.csv` and `directional_summary.csv`. Projected-reference coverage is a larger event than full joint-set coverage. `src/directional_evaluation.py` implements exact support bounds, including zero-vector and infinite-radius conventions.

`matched_datum.py` fits the same training-only datum plane used by OAC and applies it at every Gentoo SAR coordinate. It repeats 20 original-setting splits per event with 400 active observations, records distinct prediction caches in `results/matched_datum/`, and writes `_runs.csv`, `_summary.csv`, `_paired.csv`, and an execution record. The original observations and prior caches remain unchanged. Its tests verify plane agreement, held-out-label isolation, and input hashes. Different SAR and station coordinates receive the same affine function evaluated at their own coordinates.

`summarize_randomization.py` writes `randomization_intervals.csv` and `.json`: paired approximate 95% t intervals for mean contrasts across random role assignments. The split is the unit. These intervals describe Monte Carlo precision for the fixed eligible networks, not independent-station or across-earthquake uncertainty. Point-error contrasts use squared errors. Geographic-cluster runs and single 8,000-observation checks do not receive these intervals. These analyses were introduced during a second methodological assessment and are exploratory.

The scalar GPs permit 400 optimizer iterations with two starts. `*_optimizer_diagnostics.json` files record selected and alternative starts, objective values, termination messages, and bound contacts. The selected fits converge in the primary, simulation, and sampling-sensitivity suites; bounded nuisance scales remain working statistical scales.

## Tests

```bash
python tests/test_geometry.py
python tests/test_norm_family.py
python tests/test_gentoo_isolation.py
python tests/test_guarantee_scope.py
python tests/test_directional_support.py
```

Tests check right-inverse/null geometry, exact support attainability for the geometric regions, finite calibration ranks (including ties and infinite thresholds), latent-target and orientation scope, arbitrary-direction boundary witnesses, and isolation of held-out GNSS values from fitted predictions and covariance.

## Data layout

| Path | Contents |
|---|---|
| `data/meinong/raw/` | Original Gentoo ascending, descending, and GNSS CSV files, plus source license |
| `data/ridgecrest/raw/` | Original Sentinel-1 displacement grids, geometry tables, foreshock/mainshock GNSS offsets, and source attribution |
| `data/<event>/stations.npz` | Primary paired stations: 52 Meinong and 39 Ridgecrest |
| `data/<event>/stations_all.npz` | Every source GNSS row and its dual-track eligibility mask |
| `data/<event>/sar_a.csv`, `sar_d.csv` | Canonical ascending and descending SAR observations |
| `data/<event>/provenance.json` | Source identifiers, transformations, acquisition windows, coverage and geometry checks |
| `data/meinong_radius1/` | 50 stations resampled with a 1-km radius |
| `data/ridgecrest_geometry_domain/` | 27 stations within both source geometry bounding boxes |
| `src/geometry_calibration.py` | Estimation, geometric calibration, and evaluation metrics |
| `src/aggregation.py` | Repeated-experiment summaries, retaining infinite bounds |
| `vendor/gentoo/` | Original comparison implementation and its license |
| `results/` | Per-run metrics, summaries, prediction caches, configurations and timings |

Canonical displacements and standard errors use meters; `xy_km` uses kilometers and `lonlat` uses decimal degrees. ENU components are ordered east, north, up; radar tracks are ascending, descending. Station arrays include `station_id`, `xy_km`, `lonlat`, `gnss`, `gnss_sigma`, `los`, `look`, `los_sigma`, `distance_km`, and `neighbor_count`. Stable IDs identify source rows because station names are absent from the archived tables.

Station LOS is sampled from up to three nearby observations within the declared radius using inverse-squared-distance weights. Meinong SAR observations are archived quadtree means. Ridgecrest uses original raster pixels; full-map comparison files contain 14,022 ascending and 14,173 descending samples. Its look vectors are approximated from the source geometry tables, with diagnostics recorded in provenance. Missing Ridgecrest source LOS uncertainty remains explicit; the model derives its discrepancy scale from training data. SAR and GNSS also have different temporal support, including unequal early postseismic intervals.

## Results and interpretation

Files ending in `_runs.csv` contain split-level measurements; `_summary.csv` files aggregate them. NPZ caches retain split indices and fitted quantities. JSON execution records store arguments and timing. Repeated splits reuse the same finite station networks. Their pooled test counts represent repeated evaluations, not additional independent stations. Spatial partitions test extrapolation and do not satisfy an automatic exchangeability guarantee.

Infinite bounds can occur when the calibration sample is too small for the requested finite-sample rank. They are retained as valid outcomes. Controlled perturbation results measure sensitivity under complete refitting; a change in an unresolved component can improve or worsen its measured error. Floating-point differences between numerical-library builds can affect optimizer paths and the last reported digits.

## Citation and license

[CITATION.cff](CITATION.cff) provides software citation metadata. Original study code is distributed under the [MIT License](LICENSE). The included Gentoo source and observation products retain their own notices; Ridgecrest datasets retain CC BY 4.0 attribution as detailed in [DATA_LICENSES.md](DATA_LICENSES.md).
