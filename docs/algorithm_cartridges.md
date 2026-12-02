# Algorithm cartridges

`configs/config.yml` contains shared training settings. `configs/algorithms/*.yml`
contains each algorithm's fixed parameters, grid, Optuna space and budget.
`src/models/algorithms/` contains the corresponding plugins. `tests/algorithms/`
contains automatically parametrized contract tests and family-specific tests.
Legacy grouped regression tests remain available to preserve existing coverage.

## Adding an algorithm

1. Add `<family>.py` under `src/models/algorithms/`. Provide one concrete
   `BaseAlgorithm` subclass, with `name` matching the module filename. Implement
   the required build/logging contract and declare its model dependencies via
   `required_packages` where applicable. Discovery imports trusted repository
   Python modules; do not place unreviewed code in this directory.
2. Add `<family>.yml` under `configs/algorithms/`, with `fixed`, `grid` and
   optional `optuna` sections. Optional YAML `order` and plugin
   `registration_order` must agree if specified (default 1000; ties sorted by
   identifier). Existing algorithms retain their original order.
3. Add `tests/algorithms/test_<family>.py` for unique behavior. The shared
   tests automatically discover the new cartridge. Update pinned dependencies
   only if required. No changes to the training loop or registry list are needed.

## Experiment profiles

An optional `--experiment-config configs/experiments/<profile>.yml` merges
known settings into the loaded configuration. Mappings merge recursively,
lists replace, and complete Optuna distributions replace atomically. Unknown
keys are rejected. When changing distributions, ensure existing queued starts
remain valid or override `enqueue` with a compatible list (possibly empty).
The CLI's explicit scope and budget take precedence. `--experiment` remains
reserved for the MLflow experiment name.

```bash
python -m src.models.train --mode validation --evaluation cv --search optuna --models xgboost --experiment-config configs/experiments/xgboost_budget_example.yml
```

Use that example when you deliberately want a new or expanded XGBoost study.

## Experiment identities

Each run saves `resolved_config.yml` (all resolved defaults and profile
changes) and `configuration_fingerprints.json` (semantic hashes and actual CLI
scope, CV settings, storage paths and budgets). SHA-256 covers semantic settings
and significant candidate ordering, not YAML formatting. Model-specific study
identity also includes the selected variants, data and fold fingerprints,
preprocessing, relevant installed dependency versions, source hashes, tracking
identity and threshold policy. Trial budget changes do not reset a compatible
study. Changes to shared code or evaluation settings can reset multiple studies.
Changes to unrelated cartridges do not reset a compatible study when shared
code, dependency versions and evaluation settings are unchanged.

The `cartridge_study_v2` identity does not adopt older study keys automatically. Existing compatible study results may be retained and compared; legacy inline YAML configs remain supported.

Use explicit execution IDs to compare a compatible cohort and exclude older incompatible experiments.

```bash
python -m scripts.compare_experiments --mode validation --evaluation cv --execution-ids RUN_ID_1 RUN_ID_2
```
 The comparison checks data, fold, representation,
threshold and preprocessing identity rather than requiring identical model
configuration hashes. The independent validation and held-out evaluation lifecycle
is unchanged; test labels must not be used in this optimization phase.

## Verification

```bash
python -m pytest tests/algorithms/ -v
python -m pytest tests/ -q
```

## Training lifecycle

From the repository root, install the development dependencies and restore the data and reference as described in the [README](../README.md). Run preprocessing before standalone training.

```bash
python -m scripts.run_preprocessing
python -m src.models.train --mode validation --evaluation cv --search first
python -m src.models.train --mode validation --evaluation cv --search grid
python -m src.models.train --mode validation --evaluation cv --search optuna --models xgboost --trials 50
```

Search depth (`first`, `grid`, `optuna`) is independent of lifecycle. The `--quick` alias selects validation mode, but does not by itself select CV; specify `--evaluation cv` for new standalone experiments. The trainer's default evaluation is historical holdout. The standalone full lifecycle is not the same as the orchestrator's `--full`, which uses training-only CV. Use CV and training-derived threshold calibration for new experiments. Optuna is supported with CV. Legacy `mode=quick` tracking labels and summary filenames are retained for compatibility.

The shared engine supports binary classification; new task types require additional task, preprocessing and inference contracts. Training never automatically replaces the approved reference. See [reference release lifecycle](reference_releases.md) for candidate approval and publication.
