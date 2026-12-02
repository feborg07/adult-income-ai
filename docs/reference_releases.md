# Reference model release lifecycle

## Retention policy

- Maintain one active reference directory in the working tree. The DVC pointer is tracked in Git.
- Treat `models/reference_history/` as temporary rollback storage, not the release registry.
- Publish every approved reference and its evidence to the existing S3 DVC remote. Anonymous read access is configured; publication requires authorized write access. Never commit credentials or `.dvc/config.local`. Keep the Git release tags and the corresponding historical DVC objects. Do not run remote garbage collection or configure S3 expiration rules that delete retained releases.
- Do not publish experimental CV fold models or MLflow/Optuna databases to this release directory.
- The legacy HistGradientBoosting release has only the original model and metadata. Its Phase 4 comparison is preserved in the XGBoost release evidence; do not invent a retrospective evidence bundle for the historical release.

## Reference layout

```text
models/
  reference.dvc
  reference/
    best_model_pipeline.joblib
    best_model_metadata.json
    evaluation/
      validation.json
      frozen_plan.json
      partition_identity.json
      heldout.json
      fairness.json
      robustness.json
      drift.json
      previous_reference.json
      manifest.json
```

The eight evidence JSON files are semantic copies of the approved embedded evidence, not byte-identical copies of the original report files. The manifest binds the files to the exact model SHA-256 and approval digest, and records each file SHA-256. Existing model and metadata bytes are preserved during migration. This bundle contains the frozen shortlist, configuration parameters and evaluation results; it does not contain every optimization trial or non-promoted model binary. Preserve the relevant experimental evidence separately before experimental cleanup if exact replay or broader audit is needed.

## Active and historical releases

| Git tag | Reference | Representation |
|---|---|---|
| `model-v1.0.0` | HistGradientBoosting (historical) | `control` |
| `model-v2.0.0` | XGBoost (active) | `no_fnlwgt` |

Both use baseline preprocessing. The active threshold is `0.3635956048965454`, model SHA-256 `e3d91ddbef536965481f3b614ee44c55f1f7960290849688e9d178a7f35a2711`, and approval SHA-256 `d42e6235c013e84b0184dd0516872ea714059bcaf2aa0541d27bf6600b41aac7`. The current DVC pointer restores the approved bundle.

```bash
dvc pull models/reference.dvc
python -m scripts.manage_reference verify --current-tag model-v2.0.0
```

Use the verification command against the current published tag when no rollback transactions are pending. It clones published tags with a fresh DVC cache, compares recovered pointer and file contents against expected local artifacts, and fails on integrity or recovery errors. The old one-time evidence migration is already complete; do not rerun it for normal installation.

## Future releases

1. Complete the candidate evaluation and approval procedure separately from orchestration. Confirm promotion using the approved evidence digest.
2. Promotion stages the approved model, metadata and evidence bundle; it preserves the previous reference and DVC pointer in a transaction directory. A pending rollback transaction prevents another promotion until it is finalized. Do not manually remove its lock after an interrupted or failed rollback.
3. Run `dvc add models/reference`, `dvc push models/reference.dvc`, and `dvc status -c models/reference.dvc`. Commit and push the new pointer with the relevant code/configuration.
4. Create a new annotated `model-vMAJOR.MINOR.PATCH` tag at that commit and push the tag. Do not change previous release tags.
5. Run `python -m scripts.manage_reference verify --current-tag NEW_TAG --backup-tag TRANSACTION_ID=PREVIOUS_TAG`. Inspect the result; then repeat with `--remove-backups` to finalize. The previous tag must match the saved pointer and every backup file.

### Candidate evaluation before a future release

This workflow is separate from ordinary `--quick` and `--full` orchestration. It is not necessary to rerun it for the already promoted XGBoost release. The evaluator supports new candidate IDs and algorithm families within the existing `no_fnlwgt` representation and original Adult Income split. A new dataset or representation requires a newly reviewed evaluation protocol, not an override of these checks.

1. Run training-only CV or Optuna. Review the CV results and prepare a new frozen candidate YAML using `configs/candidate_validation.yml` as an example, without overwriting the historical plan. Use `cv_training_summary.json` for the training hash, fold hash and settings, and the CV leaderboard for successful candidates' run IDs, family, variant, F1 and effective preprocessing hash. Include the full effective hyperparameters (not just Optuna's sampled parameters). Use a single representation, common fold identity and consistent settings. If the number of CV folds differs from three, include `n_splits` in the plan and match the active CV configuration.
2. Fit and validate the reviewed shortlist with `python -m scripts.validate_candidates --plan PATH_TO_REVIEWED_PLAN.yml`. Record the new validation execution ID. Threshold calibration remains training-only; the validation winner must be unique and have F1 of at least 0.65. No test labels are accessed.
3. Run development preflight and review the candidate, active reference, threshold, validation F1 and approval digest. The digest is a content binding, not a signature or an independent certification. Load only trusted local serialized models.

```bash
python -m scripts.evaluate_candidates --run-id VALIDATION_RUN_ID
```

4. Only after explicit review, if use of the already-exposed historical test partition is justified, run:

```bash
python -m scripts.evaluate_candidates --run-id VALIDATION_RUN_ID \
  --evaluate --approval-sha256 REVIEWED_PREFLIGHT_DIGEST
```

Only the frozen validation winner and active reference are scored. No alternative is selected by test results. Both full and unseen F1 must be within 0.01 of the active reference or better. The approval becomes invalid if the frozen metadata, validation run or current reference changes. A successful check is a regression comparison, not independent external validation. Do not repeatedly evaluate candidates on the historical partition to optimize them.

5. Generate deterministic drift data and run the paired audit using the newly generated held-out report. This step requires a passing held-out gate and verifies that test identities and predictions reproduce the report before auditing. Paired robustness uses the same drift scenarios and frozen thresholds for the candidate and reference.

```bash
python -m src.data.drift_generator
python -m scripts.evaluate_fairness \
  --heldout-summary reports/heldout/HELDOUT_ID/heldout_summary.json \
  --robustness
```

Fairness reports are written under `reports/fairness/FAIRNESS_ID/`. Paired robustness reports are written under `reports/robustness/HELDOUT_ID/` (not a shared `phase4` directory). Review both before any promotion; no quantitative fairness or robustness pass threshold has been established. The historical evidence remains available in the tagged release bundle; it is not a new approval input.

6. Use the normal explicit promotion dry run, review the complete evidence, and confirm the separate promotion digest:

```bash
python -m src.models.promote --run-id VALIDATION_RUN_ID \
  --heldout-id HELDOUT_ID --fairness-id FAIRNESS_ID
python -m src.models.promote --run-id VALIDATION_RUN_ID \
  --heldout-id HELDOUT_ID --fairness-id FAIRNESS_ID \
  --approval-sha256 REVIEWED_PROMOTION_DIGEST --confirm
```

The promotion dry run verifies matching held-out, fairness, drift and robustness evidence, plus current reference identity and scenario file checksums. It never fits or scores a model. Follow the DVC publication, release tagging and recovery process above. Preserve the experimental records before cleaning. If the saved partition fingerprints differ after regeneration, stop and investigate instead of bypassing integrity checks.

## Fresh clone and historical recovery

A fresh clone of the default branch followed by `dvc pull` retrieves the data and active reference pointed to by that branch. It does not pull all historical releases. To inspect an old release without changing a working project, use a separate clone:

```bash
git clone --branch model-v1.0.0 --single-branch https://github.com/feborg07/adult-income-ai.git adult-income-ai-v1
cd adult-income-ai-v1
# Install the requirements from this release in its own environment.
dvc pull
```

Historical recovery depends on Git tags, DVC pointers, compatible dependencies and retained S3 objects. Reproducing all original tuning trials also depends on preserved experiment records and the original execution environment.

The deployed application pins the current approved identity; publishing a new reference also requires a deliberate update of runtime integrity pins and deployment verification before serving it.
