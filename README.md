# Adult Income AI

A local conversational AI application for exploring historical income classifications, backed by a reproducible machine learning and MLOps pipeline. The application uses a local large language model to collect information through natural language and an approved XGBoost pipeline to classify income as `<=50K` or `>50K`.

**Educational use only.** This is a historical census-data demonstration, not a salary estimator or a system for employment, lending, eligibility or other consequential decisions. Use fictional profiles when testing.

## Quick start — run the application

### Option A: Docker (recommended for reviewers)

Requirements: Git, Docker with Compose v2, a running Linux-container Docker engine, internet access for initial downloads, and sufficient RAM and disk space for the local LLM. An NVIDIA GPU is optional; CPU inference is supported but slower. On Windows, use Docker Desktop with its Linux/WSL2 engine.

```bash
git clone https://github.com/feborg07/adult-income-ai.git
cd adult-income-ai
docker compose up --build -d
```

Open **[http://localhost:8501](http://localhost:8501)** once the application is healthy.

Docker automatically downloads the approved DVC reference from public-read S3, verifies its integrity, downloads `qwen3.5:4b` through Ollama and starts Streamlit. No host Python environment, AWS credentials, paid LLM API key, raw dataset download or model retraining is required for this route. First startup requires the model weights (approximately 3.3 GB), container images and dependencies.

For NVIDIA GPU acceleration, use the GPU override instead of the base startup command:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up --build -d
```

GPU mode requires compatible NVIDIA drivers and container GPU support. The optional Python launcher probes GPU visibility and selects CPU if the probe fails:

```bash
python -m scripts.start_deployment --mode auto
# Explicit alternatives: --mode cpu or --mode gpu
```

The launcher requires Python on the host but no project dependencies. GPU visibility does not guarantee inference compatibility; use CPU mode if GPU execution fails.

Check startup and runtime status:

```bash
docker compose ps -a
docker compose logs --tail=100 app ollama provision
docker compose exec ollama ollama list
# After submitting a chat message:
docker compose exec ollama ollama ps
```

The `app` and `ollama` services should be healthy; `provision` should exit with code 0. The model status shows CPU/GPU allocation once a model is loaded. Stop the deployment with `docker compose down` (use the same Compose file options when running with the GPU override). The named volumes retain model weights and the verified reference. Do not use `down -v` unless intentionally deleting those cached assets.

### Option B: Native Python — download all DVC assets and run locally

Use this route for development, testing, training or running without Docker. Complete [Installation and setup](#3-installation-and-setup), including `dvc pull`, then install the standalone [Ollama runtime](https://ollama.com/download) and start its local server if it is not already running.

```bash
ollama pull qwen3.5:4b
python -m streamlit run src/app/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501). The application uses `http://127.0.0.1:11434` by default. Docker and native serving are alternatives; avoid occupying the same application port with both.

### Try a prediction

Enter a fictional introduction such as:

> I am 40 years old, have a bachelor's degree, work as a software engineer for a private company, and usually work 40 hours a week. I am married, was born in the United States, and have no capital gains or losses.

Answer the remaining questions, or switch to **Guided form** in the sidebar. For this fictional profile, example remaining values are married to a civilian spouse, husband in a married-couple household, White and Male (choose the appropriate explicit categories for the fictional example). Review all 12 fields, correct any extraction errors, check the confirmation box and click **Confirm profile and predict**. The application will display the actual model's classification, positive-class score, cutoff and provenance. No prediction should be produced before confirmation.

## Contents

- [1. Project overview](#1-project-overview)
- [2. Architecture and application](#2-architecture-and-application)
- [3. Installation and setup](#3-installation-and-setup)
- [4. Dataset and exploratory analysis](#4-dataset-and-exploratory-analysis)
- [5. Preprocessing and training](#5-preprocessing-and-training)
- [6. Pipeline orchestration and experiment tracking](#6-pipeline-orchestration-and-experiment-tracking)
- [7. Reference model and versioning](#7-reference-model-and-versioning)
- [8. Drift monitoring and robustness](#8-drift-monitoring-and-robustness)
- [9. Testing and CI](#9-testing-and-ci)
- [10. Developer tools](#10-developer-tools)
- [11. Scope and limitations](#11-scope-and-limitations)
- [12. Reflection and future improvements](#12-reflection-and-future-improvements)

## 1. Project overview

| Component | Technology / purpose |
|---|---|
| Dataset | [UCI Adult (Census Income)](https://archive.ics.uci.edu/dataset/2/adult), 48,842 records |
| Predictive task | Binary classification; income above $50,000 is class 1 |
| Approved reference | XGBoost, `baseline` preprocessing, `no_fnlwgt`, `model-v2.0.0` |
| Conversational model | Qwen 3.5 4B through local Ollama |
| Interface | Streamlit, chat-first with guided-form alternative |
| ML stack | Python 3.11, pandas, NumPy, scikit-learn, XGBoost, CatBoost, LightGBM |
| Optimization and tracking | Grid search, Optuna TPE, MLflow/SQLite |
| Versioning | Git/GitHub and DVC with public-read AWS S3 |
| Quality and deployment | pytest, Flake8, GitHub Actions, Evidently, Docker Compose |

## 2. Architecture and application

```mermaid
flowchart TD
    A[Raw data: DVC / S3] --> B[Preprocessing and training-only CV]
    B --> C[Grid / Optuna and MLflow]
    C --> D[Frozen shortlist validation]
    D --> E[Explicit evaluation and approval]
    E --> F[Versioned reference: DVC / S3]
    A --> G[Drift generation and monitoring]
    F --> H[Reference robustness evaluation]
    G --> H
    I[Streamlit chat] --> J[Local Ollama and deterministic extraction]
    J --> K[Validated conversation profile]
    K --> L[Editable profile review]
    M[Guided form] --> L
    L --> N[Explicit confirmation]
    N --> O[Inference service: fitted preprocessing and XGBoost]
    F --> O
    O --> P[Grounded prediction and limitations]
```

Offline training and online inference are independent. The application never trains, recalibrates or promotes models. It loads the verified reference once and uses its original fitted preprocessing and stored classification threshold. The LLM interprets language; it does not calculate the classification.

### Conversation and input validation

- The provider adapter calls local Ollama using an evidence-first JSON extraction prompt. Deterministic recovery rules supplement LLM extraction, while strict parsing, literal evidence checks, category/range validation and intent policy reject unsupported or unreliable outputs.
- Session state accumulates confirmed information across messages, identifies missing, conflicting or invalid values, and asks targeted questions. Natural questions come first; categorical options and explanations are available when needed. Employment type (`workclass`) is asked last when still missing.
- After three unsuccessful answers to the same pending question, the application offers a guided form without automatically switching modes. The form is also available manually and prefills usable conversational values; unresolved fields require input.
- Both input paths require an editable review and explicit confirmation before inference. A new or corrected profile invalidates the previous approval. The guided form bypasses LLM extraction and uses a deterministic explanation.
- A feature glossary explains historical categories and numerical limits. Reset, session closure, safe errors, response timing and optional in-memory diagnostic export are available. Use diagnostic exports only with fictional data; they may contain the entered profile.

The 12 independent fields are age, education, occupation, employment type, weekly hours, marital status, household relationship, capital gain, capital loss, country of origin, race and sex. Education's redundant numeric representation is derived deterministically. The census weight `fnlwgt` is not requested. Required sensitive information must be supplied voluntarily; the application must not infer it from proxies.

The numerical domains are age 17–90, weekly hours 1–99, capital gain $0–$99,999 and capital loss $0–$4,356 (whole historical dataset dollars). Categorical options come from the fitted schema. For an unsupported country, the application can offer an explicit `Unknown` selection where supported; it does not silently substitute another country. Unknown financial information is not equivalent to zero.

### Docker service responsibilities

| Service | Responsibility |
|---|---|
| `provision` | One-shot DVC restore and verification of the approved reference; exits successfully before app startup |
| `ollama` | Local LLM runtime, persistent weights, model readiness check; optional NVIDIA GPU |
| `app` | Non-root Streamlit runtime and embedded inference service; read-only reference volume and startup preflight |

Only the app's port is published to host loopback (`127.0.0.1:8501`). Ollama is not published to the host by Compose; cloud features are disabled. Downloads require network access; this is not a fully air-gapped environment.

## 3. Installation and setup

The native environment is needed for training and developer tools, not Docker-only application use. Install Git and Python 3.11. From a fresh clone (skip cloning if already done):

```bash
git clone https://github.com/feborg07/adult-income-ai.git
cd adult-income-ai
python -m venv .venv
```

Activate the environment for your shell:

```bash
# Windows Git Bash
source .venv/Scripts/activate
# macOS / Linux
source .venv/bin/activate
```

Windows PowerShell: `.\.venv\Scripts\Activate.ps1`.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install "dvc[s3]==3.67.1" "flake8==7.3.0"
dvc pull
dvc status
```

`dvc pull` restores all DVC assets referenced by the current checkout: `data/raw/` (both original Adult files) and `models/reference/` (approved fitted pipeline, metadata and evaluation evidence). The explicit equivalent is `dvc pull data/raw.dvc models/reference.dvc`. No AWS account or credentials are needed for downloads; writing to S3 requires authorization. Historical releases are retrieved through their own Git tags and pointers, not by pulling the current branch.

For native chat, install Ollama separately, set `OLLAMA_NO_CLOUD=1` in its server environment and restart the server with that setting. If necessary, run `ollama serve` in a separate terminal. Do not configure an Ollama API key for this local adapter. Pull the model and start Streamlit as in the quick start. `configs/llm.yml` controls the default model, local endpoint, timeout, retry settings, temperature (0), context (8192), output limit (1024) and thinking (disabled). `ADULT_INCOME_LLM_MODEL` and `ADULT_INCOME_OLLAMA_HOST` are optional process-environment overrides; Python does not automatically load `.env.example`. Alternative models are not guaranteed to meet the extraction contract.

**EDA context:** The following section preserves the original exploratory analysis verbatim. Its concluding description of validation-based threshold optimization reflects the original pipeline. The current training-only CV and frozen shortlist protocol uses a separate training-derived calibration subset, as explained in Section 5.

## 4. Dataset and exploratory analysis

The project includes a comprehensive Exploratory Data Analysis (EDA) covering data quality, feature distributions, statistical associations, predictor relationships, feature redundancy, and potential feature interactions.

**Complete analysis:** [Exploratory Data Analysis Notebook](notebooks/01_eda.ipynb)

The notebook contains the Python code, statistical tests, visualizations, interpretations, and preprocessing recommendations supporting the findings summarized below.

### 4.1 Dataset Source and Structure

The project uses the [UCI Adult (Census Income) dataset](https://archive.ics.uci.edu/dataset/2/adult), combining:

| Source | Observations |
|---|---:|
| `adult.data` | 32,561 |
| `adult.test` | 16,281 |
| **Combined dataset** | **48,842** |

The dataset contains **14 predictors** (6 numerical and 8 categorical) and one binary target, `income`.

The first line of `adult.test` is skipped, trailing periods are removed from its income labels, and `?` values are interpreted as missing.

The original UCI train/test division is not reused. The project creates its own train, validation, and held-out test partitions.

The classification target is:

- `<=50K`: Annual income of $50,000 or less.
- `>50K`: Annual income exceeding $50,000 (positive class).

### 4.2 Data Quality Assessment

#### Duplicate records

The EDA identified:

- **52 duplicate occurrences** (0.11% of the dataset).
- **101 observations** belonging to 49 distinct duplicate groups.
- Most duplicate groups contain two observations; three groups contain three.

Because the dataset does not provide unique individual identifiers, identical records cannot automatically be classified as erroneous duplicates.

**Decision:** Retain all observations. The implemented preprocessing pipeline uses duplicate-aware partitioning logic to reduce the risk of identical observations appearing across different partitions.

#### Missing values

| Feature | Missing count | Missing percentage |
|---|---:|---:|
| `workclass` | 2,799 | 5.73% |
| `occupation` | 2,809 | 5.75% |
| `native-country` | 857 | 1.75% |

Overall, **3,620 observations (7.41%)** contain at least one missing value.

Further investigation identified two important patterns:

1. All 2,799 observations with missing `workclass` also have missing `occupation`.
2. Approximately 9.5% of observations with missing employment information belong to the high-income class, compared with approximately 24.8% among observations with recorded employment information.

These findings suggest that missing employment information may contain predictive information.

**Decision:** Preserve missing observations and represent missing categorical values using a dedicated `Unknown` category rather than deleting rows or replacing missing values with the most frequent category.

### 4.3 Feature Distributions and Class Imbalance

#### Numerical distributions

The six numerical predictors exhibit different distributional characteristics:

- `age`: Moderately right-skewed, with a mean of 38.64 years.
- `fnlwgt`: Right-skewed, reflecting substantial variation in census sampling weights.
- `education-num`: Ordinal educational attainment, with a median of 10.
- `hours-per-week`: Concentrated around 40 hours, with a maximum of 99.
- `capital-gain`: Extremely right-skewed and predominantly zero.
- `capital-loss`: Strongly right-skewed and predominantly zero.

The financial features require special treatment because conventional scaling alone does not address their extreme zero inflation and skewness.

#### Categorical distributions

Categorical predictors exhibit substantial frequency imbalances and varying cardinality.

`native-country` has the highest cardinality, with **41 categories**, heavily dominated by `United-States`.

Other features, including `occupation` and `workclass`, contain rare categories that may produce sparse or unstable encoded representations.

These findings support categorical encoding with appropriate handling of infrequent and previously unseen categories.

#### Target distribution

| Income class | Observations | Percentage |
|---|---:|---:|
| `<=50K` | 37,155 | 76.1% |
| `>50K` | 11,687 | 23.9% |

The majority-to-minority ratio is approximately **3.18:1**.

A classifier that always predicts `<=50K` would achieve approximately 76.1% accuracy while failing to identify any positive-class observations.

**Modeling implications:**

- Use stratified partitioning to preserve class proportions.
- Prioritize positive-class F1 for model selection.
- Report precision, recall, ROC-AUC, and PR-AUC as complementary evaluation metrics.
- Avoid relying on accuracy alone.

### 4.4 Statistical Associations with Income

The EDA used statistical tests and effect-size measures to quantify relationships between individual predictors and the binary income target.

These are observational associations, not causal effects or direct measures of model feature importance.

#### Numerical predictors

Point-biserial correlation and Mann–Whitney U tests were applied to the six numerical predictors.

| Feature | Point-biserial r | Rank-biserial |
|---|---:|---:|
| `education-num` | 0.3326 | 0.4325 |
| `age` | 0.2304 | 0.3645 |
| `hours-per-week` | 0.2277 | 0.3437 |
| `capital-gain` | 0.2230 | 0.1794 |
| `capital-loss` | 0.1476 | 0.0684 |
| `fnlwgt` | -0.0063 | -0.0080 |

Five numerical predictors showed statistically significant associations with income (p < 0.0001). `fnlwgt` showed negligible marginal association and was not statistically significant.

**Key interpretation:** Educational attainment exhibits the strongest numerical association with income, followed by age and working hours. Financial variables also contain useful statistical signals despite their highly skewed distributions.

A weak marginal association does not necessarily imply that a feature lacks multivariate predictive value.

#### Categorical predictors

Chi-square tests of independence and Cramér's V were used to evaluate categorical associations.

| Feature | Cramér's V |
|---|---:|
| `relationship` | 0.4545 |
| `marital-status` | 0.4483 |
| `education` | 0.3659 |
| `occupation` | 0.3500 |
| `sex` | 0.2146 |
| `workclass` | 0.1816 |
| `race` | 0.0999 |
| `native-country` | 0.0962 |

All eight categorical predictors showed statistically significant associations with income (p < 0.05), although their effect sizes varied.

Household relationships, marital status, education, and occupation exhibited the strongest categorical associations.

**Important distinction:** Statistical significance does not establish predictive usefulness, independence, or causality. Final feature and model decisions must be supported by validation performance.

### 4.5 Predictor Relationships, Redundancy, and Interactions

#### Numerical correlations

Pearson and Spearman correlation matrices showed weak pairwise correlations among numerical predictors.

- Maximum absolute Pearson correlation: **0.144**.
- Maximum absolute Spearman correlation: **0.164**.

The strongest numerical relationship was between `education-num` and `hours-per-week`, but its magnitude remained weak.

No numerical feature was excluded solely because of pairwise correlation.

#### Categorical relationships

Several categorical predictors exhibited moderate to strong associations with one another.

| Feature pair | Cramér's V |
|---|---:|
| `relationship` × `sex` | 0.65 |
| `marital-status` × `relationship` | 0.49 |
| `marital-status` × `sex` | 0.46 |
| `occupation` × `sex` | 0.42 |
| `occupation` × `workclass` | 0.40 |
| `race` × `native-country` | 0.40 |

These relationships indicate overlapping information, particularly among household and employment characteristics.

However, statistical association does not imply complete redundancy, and the features were retained for initial modeling.

#### Education redundancy

The notebook confirmed a **one-to-one mapping between all 16 `education` categories and their corresponding `education-num` values**.

Both variables therefore encode the same educational attainment information.

**Implemented decision:** Retain `education-num` and exclude the textual `education` representation from the preprocessing feature set.

#### Feature interaction investigation

Three combinations were explored:

| Interaction | Main observation | Small subgroups (n < 30) |
|---|---|---:|
| Education × Age | Higher education is associated with higher income rates, particularly at ages 31–60 | 4 / 64 |
| Occupation × Working Hours | Income rates vary across occupations and working-hour groups | 6 / 60 |
| Marital Status × Education | Income rates differ across combinations of marital status and educational attainment | 34 / 104 |

The subgroup differences motivated investigation of engineered interaction features.

However, these descriptive patterns do not establish statistically significant interactions or guarantee improved predictive performance.

**Implemented decision:** Evaluate interaction features through a separate `interactions` preprocessing variant and compare performance against the baseline using validation data.

### 4.6 Capital Gain and Loss Investigation

The financial variables received additional analysis because of their extreme skewness and unusually high proportions of zero values.

#### Zero inflation

| Statistic | `capital-gain` | `capital-loss` |
|---|---:|---:|
| Zero observations | 44,807 | 46,560 |
| Zero percentage | 91.74% | 95.33% |
| Positive observations | 4,035 | 2,282 |
| Unique positive values | 122 | 98 |

The zero values represent reported absence of capital gains or losses and should not be treated as missing data.

#### Association with income

| Financial condition | High-income rate |
|---|---:|
| Positive capital gain | 61.73% |
| Zero capital gain | 20.52% |
| Positive capital loss | 50.13% |
| Zero capital loss | 22.64% |

Positive capital gains and losses are associated with substantially higher proportions of high-income observations.

The notebook also established that **no observation contains both a positive capital gain and a positive capital loss**.

#### Maximum capital gain

The maximum recorded capital gain is **$99,999**, appearing in 244 observations (0.50% of the dataset).

All 244 observations belong to the `>50K` income class.

This concentration may reflect top-coding or a special reporting convention, but its cause was not independently verified. The value was not automatically classified as erroneous or removed.

**Implemented feature engineering:**

- Preserve the zero/nonzero distinction using binary indicators.
- Apply `log1p` transformations to reduce the scale of positive financial values.
- Retain the original capital variables alongside their transformations in the `robust` variant.
- Compare alternative representations through validation rather than selecting transformations solely from exploratory associations.

### 4.7 EDA Conclusions and Preprocessing Decisions

The exploratory analysis directly informed the project's preprocessing and evaluation design.

| EDA finding | Implemented decision |
|---|---|
| Missing employment information is associated with income | Preserve rows and impute missing categorical values as `Unknown` |
| Identical records may represent different individuals | Retain duplicates and use duplicate-aware partitioning |
| Target distribution is imbalanced (3.18:1) | Stratified partitions and positive-class F1 selection |
| Financial variables are highly zero-inflated | `log1p` transformations and binary positive-value indicators |
| Some categorical predictors have rare levels | One-hot encoding with infrequent/unseen category handling |
| `education` and `education-num` are redundant | Retain `education-num` and exclude textual `education` |
| Numerical predictors have weak pairwise correlations | Avoid correlation-based feature removal |
| Subgroup analysis suggests potential interactions | Evaluate a separate `interactions` variant |
| Numerical distributions contain skewness and extreme values | Compare standard and robust scaling strategies |

The original notebook proposed several alternative preprocessing and evaluation approaches. The final implementation uses three explicit preprocessing variants (`baseline`, `robust`, and `interactions`) and dedicated training, validation, and held-out test partitions.

All learned preprocessing parameters are fitted on training data only. Validation data is used for candidate selection and decision-threshold optimization, while held-out test data is reserved for evaluating selected configurations.

**Overall conclusion:** The EDA identified meaningful associations between income and education, age, employment characteristics, household relationships, and financial variables. It also revealed missing-data patterns, class imbalance, feature redundancy, rare categories, and opportunities for feature engineering.

These findings informed the implemented pipeline, but predictive performance and feature usefulness are ultimately determined through model validation rather than exploratory statistics alone.

The dataset contains sensitive demographic attributes and historical socioeconomic patterns. Statistical associations are not causal conclusions, and the model is not suitable for consequential individual decisions without additional fairness, validity, and governance assessments.

## 5. Preprocessing and training

### Data preparation

`src/data/preprocess.py` combines and validates the raw files, normalizes labels, preserves duplicates and creates the original group-aware external partitions (31,263 training, 7,815 validation and 9,764 historical test observations). Missing categorical values become `Unknown`; numerical missing values use median imputation. Education is represented numerically, rare categories are handled through one-hot encoding, and capital amounts use logarithmic transforms and positive-value indicators.

| Variant | Scaling | Financial features | Interactions |
|---|---|---|---|
| `baseline` | Standard | Logarithmic + positive indicators | None |
| `robust` | Robust | Original + logarithmic + indicators | None |
| `interactions` | Standard | Logarithmic + positive indicators | Age/education and occupation/hours |

```bash
python -m scripts.run_preprocessing
# Optional single variant:
python -m scripts.run_preprocessing --config baseline
```

Processed partitions and fitted transformers are generated under `data/processed/` and `models/preprocessors/`. Training-only CV uses the raw training partition and fits fresh preprocessing within each fold instead of reusing globally fitted transformations.

### Model training architecture

The shared training engine (`src/models/train.py`) delegates construction and logging to algorithm cartridges in `src/models/algorithms/`, and binary target validation, scoring, threshold selection and metrics to the binary-classification task module. Seven families are supported: Logistic Regression, Random Forest, Extra Trees, Histogram Gradient Boosting, XGBoost, CatBoost and LightGBM. `configs/config.yml` defines shared settings; `configs/algorithms/` defines per-family grids, fixed parameters and optimization spaces. The design allows additional classifiers without duplicating the training lifecycle.

Three search strategies are available: `first` (first configured combination), `grid` (Cartesian product), and `optuna` (adaptive TPE search with persistent SQLite studies and cumulative per-family trial budgets). The selected representation, `no_fnlwgt`, excludes the census sampling weight from model inputs. The shared CV grouping key additionally excludes race and sex **for grouping only**; those two fields remain actual model predictors.

### Evaluation and selection protocol

1. Run three stratified group-aware outer folds on the original training partition, using seed 42.
2. Within each outer development block, reserve approximately 20% for group-aware threshold calibration. Fit preprocessing and classifier on fit rows only, choose the F1-maximizing threshold on calibration rows, and score the outer fold using that fixed threshold.
3. Rank configurations by mean positive-class F1, with complementary precision, recall, PR-AUC and ROC-AUC. The original validation and historical test partitions do not participate in training-only CV optimization.
4. Fit the reviewed shortlist with a separate training-derived calibration split, freeze the fitted pipelines and cutoffs, and choose the candidate using external validation F1. Historical test evaluation is a separate, explicitly approved operation.

Example training commands (after native setup and preprocessing):

```bash
# Quick training-only CV smoke check
python -m src.models.train --mode validation --evaluation cv --search first

# Complete configured grid, using training-only CV
python -m src.models.train --mode validation --evaluation cv --search grid

# Targeted Optuna optimization (cumulative 50 trials for XGBoost)
python -m src.models.train --mode validation --evaluation cv --search optuna --models xgboost --trials 50

# Inspect supported model, variant and search options
python -m src.models.train --help
```

The training CLI also retains a historical holdout evaluation path; always specify `--evaluation cv --mode validation` for new development experiments. Do not confuse the standalone trainer's `--mode full` with the orchestrator's `--full` option.

## 6. Pipeline orchestration and experiment tracking

### Run the complete ML workflow locally

After [native installation](#3-installation-and-setup), run either command from the repository root. Docker and a running Ollama server are not required for deterministic training and regression tests.

```bash
# Quick smoke workflow, including DVC restoration
python -m scripts.run_pipeline --quick --pull-dvc

# Complete configured CV grid and downstream workflow
python -m scripts.run_pipeline --full --pull-dvc
```

Omit `--pull-dvc` when the required data and reference are already restored. The full run is more computationally expensive and does not automatically replay the historical Optuna optimization campaign.

```mermaid
flowchart TD
    A[Optional DVC pull] --> B[Complete pytest suite]
    B --> C[Generate preprocessing variants]
    C --> D[Training-only CV]
    D --> E{Full mode?}
    E -->|Yes| F[Current execution MLflow comparison]
    E -->|No| G[Generate synthetic drift scenarios]
    F --> G
    G --> H[Evidently monitoring]
    H --> I[Fixed reference robustness]
```

`--quick` uses the first configured parameter combination for each family/variant. `--full` searches the complete configured grid and exports a leaderboard scoped to that execution. Both run the same preprocessing, tests, drift generation, monitoring and reference robustness stages. Both use validation-only CV for candidate training and **neither promotes a model or scores newly trained candidates on the historical test partition**. Robustness separately scores the existing approved reference on the labeled historical control/drift scenarios. A synthetic CRITICAL drift alert is intentionally accepted as a monitoring outcome, not a failed pipeline.

### GitHub Actions

In the repository's **Actions** tab, select **MLOps Pipeline Orchestration → Run workflow**, choose `quick` or `full`, and launch it on the desired branch (requires repository workflow permissions). The workflow installs the dependencies, restores DVC assets, invokes the same `scripts/run_pipeline.py`, and uploads generated artifacts. It does not duplicate the full-mode comparison or promote a reference. Reviewers without workflow permissions can inspect existing runs or execute the same workflow locally.

Automatic CI is separate: see Section 9. DVC provides artifact versioning, not pipeline orchestration; GitHub Actions and the shared Python orchestrator control execution order.

### MLflow and generated outputs

MLflow records parameters, metrics, model artifacts and execution identities in a local SQLite database. Optuna stores reusable studies separately. To inspect experiments:

```bash
python -m src.models.train --show-mlflow-command
# Execute the MLflow launch command printed by the trainer.
python -m scripts.compare_experiments --mode validation --evaluation cv --top 10
```

Use `--execution-id EXECUTION_ID` to filter comparisons to a particular run. Local MLflow/Optuna history is not included in a fresh clone. New executions generate their own records.

| Path | Generated content |
|---|---|
| `models/runs/<execution_id>/` | Training summaries, leaderboards and applicable candidate artifacts |
| `mlflow.db`, `mlartifacts/` | Local MLflow tracking and artifacts |
| `models/optimization/optuna.db` | Persistent Optuna studies |
| `reports/mlflow_comparison.csv` | Full orchestration comparison of the current execution |
| `reports/drift/`, `reports/robustness/` | Drift and fixed-reference evaluation outputs |

## 7. Reference model and versioning

The application uses the approved XGBoost `model-v2.0.0` release, with baseline preprocessing, `no_fnlwgt`, and a fixed cutoff of `0.3635956048965454`. Its historical test F1 was 0.7142 and ROC-AUC 0.9260. These characterize the frozen reference, not a changing latest-run leaderboard. XGBoost was selected on external validation before historical test comparison; it met the predefined F1 margins against the preceding HistGradientBoosting reference and removed an impractical user input. The score is not established as a calibrated probability.

Git versions source, configurations, tests and DVC pointers. DVC/S3 stores the raw data and reference bundle, including the complete Joblib pipeline, metadata and approved evaluation evidence. Inference validates identity, integrity and schema before using the trusted fitted model. The 12 user inputs map to 13 required raw columns and 53 transformed features. Do not deserialize untrusted Joblib files.

### Approved reference performance

The following metrics describe the fixed approved XGBoost release on the full historical test partition of 9,764 observations.

| Metric | Value |
|---|---:|
| Accuracy | 0.853339 |
| Precision | 0.669035 |
| Recall | 0.765839 |
| F1 | 0.714172 |
| PR-AUC (average precision) | 0.822563 |
| ROC-AUC | 0.926027 |

Positive-class F1 is the primary selection metric because of class imbalance. The reference achieved an F1 of 0.737243 on the common unseen-vector subset of 7,737 historical test observations. This subset excludes retained predictor vectors found in the original training or validation partitions; it is not an independent external dataset.

### Candidate evaluation and promotion

A successful training run does not alter the active reference. To create a future release, review the CV results and prepare a new frozen shortlist plan, fit and validate the shortlist, review the preflight digest, then explicitly authorize historical test evaluation. Review subgroup fairness and paired drift/robustness evidence before authorizing promotion. Promotion requires a separate confirmation digest, and publishing requires authorized DVC write access plus a new Git release tag.

The complete procedure, commands and historical recovery instructions are documented in [Reference model release lifecycle](docs/reference_releases.md). Reviewers do not need to run promotion to reproduce the pipeline or test the application. The current reference is already published; `model-v1.0.0` retains the previous HGB release and `model-v2.0.0` identifies the XGBoost release. Use a separate clone for historical recovery rather than replacing the active reference.

## 8. Drift monitoring and robustness

The project generates reproducible control, mild, moderate and severe synthetic scenarios by perturbing selected raw features, including age, education, weekly hours, workclass and occupation. Evidently compares raw predictor distributions and records the share and names of drifted features. Severity thresholds are NORMAL up to 20%, WARNING above 20% and below 35%, and CRITICAL at or above 35%.

Robustness evaluation applies the fixed approved reference pipeline and cutoff to the labeled control and drift datasets. It measures changes in classification performance without retraining or adjusting the threshold. Drift detection and performance degradation are separate concepts; a drift alert alone does not establish a decline in model quality. These are synthetic stress tests, not live population monitoring.

The stages are available individually after native setup and preprocessing:

```bash
python -m src.data.drift_generator
python -m src.data.monitoring
python -m src.models.robustness
```

Monitoring exit code 1 represents CRITICAL drift and is handled explicitly by the orchestrator. Fairness and paired candidate/reference evaluations belong to the separate release process in Section 7.

## 9. Testing and CI

Restore the DVC inputs before executing the complete native regression suite. It covers data quality, preprocessing, model plugins, training and evaluation, promotion, inference validation, LLM extraction and safety, conversational state, Streamlit integration and deployment contracts. Scripted providers isolate deterministic tests from live LLM variability; reference-dependent tests require the actual approved model.

```bash
python -m pytest tests/ -q
python -m flake8 src tests scripts docker --select=E9,F63,F7,F82 --count --statistics
```

`.github/workflows/ci.yml` runs on pushes and pull requests to `main`, and manual dispatch. It has two dependent jobs:

- **Python Regression Tests:** restore DVC data/reference, run the configured targeted lint checks and the complete suite, and upload JUnit XML results.
- **CV Training Smoke Check:** run preprocessing and a fresh first-configuration training-only CV experiment; require a minimum mean F1 of 0.65.

The lint policy is targeted correctness checking, not full PEP 8 compliance. The CI gate is an engineering smoke check, not independent validation of production suitability. Live Ollama quality and manual Docker interface acceptance are separate from CI.

## 10. Developer tools

With the native environment active, trusted DVC assets restored and Ollama running for live tests:

```bash
# Interactive conversational CLI (developer diagnostic path)
python -m scripts.chat_llm_live --model qwen3.5:4b

# Original live benchmark and separate held-out diagnostic suite
python -m scripts.verify_llm_live --model qwen3.5:4b --output reports/llm/live.json
python -m scripts.verify_llm_heldout --output reports/llm/heldout.json

# Guided backend parity and a ten-conversation live chat smoke batch
python -m scripts.verify_mvp_conversations --mode guided --output reports/llm/guided.json
python -m scripts.verify_mvp_conversations --mode chat --limit 10 --output reports/llm/chat.json

# Experimental prompt playground (separate from the production app)
python -m streamlit run scripts/llm_playground.py --server.address 127.0.0.1 --server.port 8502
```

The benchmark and CLI are developer diagnostics, not substitutes for the mandatory review in the application. Guided parity checks the backend against direct inference; chat smoke testing checks scripted conversational expectations, not browser rendering or autonomous generalization. Use fresh output filenames and fictional data. The playground supports individual and batch prompt experiments without changing the serving configuration.

### Repository map

```text
.github/workflows/     Automatic CI and manual ML orchestration
configs/               Training, algorithm, LLM, prompt and test-suite settings
notebooks/01_eda.ipynb  Exploratory analysis
src/data/              Preprocessing, drift generation, monitoring
src/models/            Training, algorithms, CV, search, promotion, robustness
src/inference/         Verified reference loading, schema and prediction
src/llm/               Provider, extraction, validation, conversation and safety
src/app/               Streamlit interface, review, guided form and session state
scripts/               Local orchestrator, evaluation and developer utilities
docker/                Reference provisioning, runtime preflight and Ollama startup
tests/                 Unit, regression and integration tests
docs/                  Technical component and reference lifecycle documentation
```

## 11. Scope and limitations

- The model reflects historical U.S. census patterns, not contemporary salaries, causality or individual future earnings. The target is imbalanced and includes sensitive demographic predictors. Subgroup disparities were evaluated but fairness is not certified.
- The original external partitions were retained for reproducibility. Validation and historical test data had prior experimental exposure; excluding census weight creates retained-predictor overlap across partitions. Group-aware CV and unseen-vector diagnostics reduce or characterize these risks but do not establish independent external generalization.
- The local LLM is imperfect: independent held-out conversational evaluation did not meet autonomous acceptance gates. This educational MVP deliberately uses explicit user review and a guided fallback rather than claiming reliable autonomous extraction. Not all free-text wording, occupations or country aliases can be normalized.
- Docker deployment is local, with no public authentication or production multi-tenant security guarantees. Native/container runtime settings and hardware affect latency. The application does not implement RAG, fine-tuning or a public prediction API.
- No automatic reference promotion, online retraining or live drift collection is performed. The user can decline required information and stop; use fictional data rather than inventing real attributes to satisfy the model.

## 12. Reflection and future improvements

Developing this project reinforced the importance of treating machine learning as a complete, reproducible lifecycle rather than an isolated model-training exercise. Separating preprocessing, experimentation, evaluation, promotion and inference made it possible to extend the system without replacing its existing foundation. The model experiments also demonstrated that more sophisticated algorithms and larger hyperparameter searches do not necessarily produce substantial improvements in generalization.

The most challenging part was translating unconstrained natural language into reliable model inputs. Prompt optimization and deterministic validation improved extraction, but independent conversational testing exposed remaining semantic errors. The decision to require explicit profile confirmation and offer a guided form illustrates a central engineering lesson: system reliability depends on validation and interaction design, not solely on the accuracy of the LLM.

With more time, I would prioritize independent conversational evaluation, better contextual extraction and clarification, and systematic latency benchmarking across hardware configurations. On the predictive side, I would investigate newer representative data, independent external validation, probability calibration and subgroup performance, including the impact of removing sensitive attributes. These improvements would require controlled experiments and a new approval process rather than changes to the existing reference without evidence.
