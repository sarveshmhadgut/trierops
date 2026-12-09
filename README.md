# TrierOps – Configurable End-to-End MLOps Classification Framework

TrierOps turns experimental classification notebooks into a reproducible, config-driven MLOps framework—demonstrated here on **Doxa**, an IMDb sentiment classification app. Out of the box, the 6-stage DVC pipeline is built for **binary English text classification**, combining MLflow/DagsHub Champion-Challenger governance, Dockerized FastAPI serving, and automated **AWS (S3, ECR, EKS)** / **GCP (GCS, Artifact Registry, GKE Autopilot)** deployment with Prometheus and Grafana monitoring.

---

## Table of Contents

- [What Makes It Interesting](#what-makes-it-interesting)
- [The Problem: Why MLOps Architecture Matters](#the-problem-why-mlops-architecture-matters)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Architecture Deep Dive](#architecture-deep-dive)
  - [High-Level System Architecture](#high-level-system-architecture)
  - [6-Stage DVC and Champion-Challenger Pipeline](#6-stage-dvc-and-champion-challenger-pipeline)
  - [Core Subsystems Deep Dive](#core-subsystems-deep-dive)
- [How It Works](#how-it-works)
- [Configuration Reference](#configuration-reference)
- [Directory Structure](#directory-structure)
- [Getting Started](#getting-started)
  - [1. Setup](#1-setup)
  - [2. Configure](#2-configure)
  - [3. Run](#3-run)
  - [4. Cloud and CI/CD Deployment](#4-cloud-and-cicd-deployment)
- [Troubleshooting and FAQ](#troubleshooting-and-faq)

---

## What Makes It Interesting

Under the hood, TrierOps is a full production MLOps framework rather than a standalone model script:

- **Config-Driven Classification**: Swap the dataset (`data_ingestion.s3_dataset` / `gcs_csv_filename`), feature/target columns (`data_preprocessing`), and model hyperparameters (`model_training`) in `config/params.yml` to adapt the pipeline to new classification tasks.
- **Reproducible 6-Stage Pipeline**: DVC versions every dataset split, TF-IDF vectorizer, model binary, and metric report end-to-end.
- **Champion-Challenger Governance**: Newly trained models register as `challenger` in MLflow/DagsHub and only promote to `champion` after passing automated `>= 80%` quality gates.
- **Negation-Safe NLP**: Preserves negation tokens (`not`, `no`, `nor`, `n't`) during stopword removal and fits TF-IDF strictly on training splits to prevent data leakage.
- **Production Serving & Telemetry**: Non-root FastAPI container with `HEALTHCHECK`, Prometheus `/metrics` instrumentation, and a 12-panel Grafana dashboard.

---

## The Problem: Why MLOps Architecture Matters

Ad-hoc ML pipelines fail in 5 major production areas:

| Production Failure Mode | Naive ML Script | TrierOps Architecture |
| :--- | :--- | :--- |
| **Untracked Data & Drift** | Overwrites CSVs locally; impossible to reproduce a run | **DVC + AWS S3 / GCS**: Deterministic 6-stage `dvc.yaml` DAG with versioned artifacts |
| **Experiment Chaos** | Hyperparameters lost in notebooks; no model lineage | **MLflow + DagsHub**: Logs params, 6 metrics, input/output signatures, and `run_id` |
| **Unchecked Model Deploys** | Copies `.pkl` files straight to prod without validation | **Champion-Challenger Gate**: `tests/model_tests.py` enforces `>= 80%` metrics before promotion |
| **Train-Serve Skew & Leakage** | Fits vectorizer on full dataset or loses preprocessing state | **Isolated TF-IDF + `dill`**: Fits on train split only; bundles `files/models/vectorizer.pkl` in Docker |
| **Black-Box Inference** | No visibility into latency, memory, or prediction drift | **Prometheus + Grafana**: Scrapes `/metrics` every 15s for latency, RSS memory, and class counts |

---

## Features

- **End-to-End 6-Stage DVC Pipeline**: Ingestion → preprocessing → feature engineering → training → evaluation → registration.
- **Experiment Tracking & Model Registry**: MLflow hosted on DagsHub with automated `challenger` → `champion` alias transitions.
- **Automated Quality Gates**: `unittest` suite validating model signatures and accuracy, precision, recall, and F1 `>= 0.80`.
- **FastAPI Web Serving**: FastAPI (`app/app.py`) for production Docker/EKS/GKE with bounded form validation, uniform JSON `ErrorResponse` envelopes, and Jinja2 UI.
- **Split CI/CD Workflows**: Fast `ruff`, `mypy`, `pip-audit`, `compileall`, and offline `pytest` checks on every push/PR (`ci.yml`), with gated DVC/model promotion, ECR / Artifact Registry image builds, and EKS / GKE rollouts (`cd.yml`).
- **Real-Time Observability**: Custom Prometheus counters/histograms/gauges on `/metrics` visualized in Grafana.

---

## Tech Stack

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Language & Tooling** | Python 3.11+, `uv`, `ruff` | Reproducible dependency locking, linting, and compile checks |
| **Pipeline & Storage** | DVC, AWS S3 / GCS | Data/artifact versioning and deterministic stage caching |
| **NLP & ML** | NLTK, Scikit-learn | Negation-preserving tokenization, TF-IDF (10k), L1 Logistic Regression |
| **Experiment Tracking** | MLflow, DagsHub | Metrics, signatures, and Champion-Challenger Model Registry |
| **Serving API** | FastAPI, Uvicorn | Preheated sentiment inference service + Jinja2 web UI |
| **Container & Cloud** | Docker, AWS ECR / Artifact Registry, EKS / GKE Autopilot | Hardened non-root image storage and Kubernetes rolling deploys |
| **Observability** | Prometheus, Grafana (EC2) | 15s `/metrics` scraping and 12-panel operational dashboards |

---

## Architecture Deep Dive

### High-Level System Architecture

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "edgeLabelBackground": "transparent",
    "lineColor": "#C7C6F5"
  }
}}%%
graph TB
    subgraph Data_And_Training ["1. Data & Model Pipeline (DVC & MLflow)"]
        S3[("AWS S3 / GCS Bucket<br/>(sample.csv / imbd_dataset.csv)")]
        DI["Stage 1: Ingestion<br/>(Stratified Split)"]
        DP["Stage 2: Preprocessing<br/>(NLTK, Negation Preservation)"]
        FE["Stage 3: Feature Engineering<br/>(TF-IDF 10k, vectorizer.pkl)"]
        MT["Stage 4: Model Training<br/>(Logistic Regression L1)"]
        ME["Stage 5: Evaluation<br/>(Metrics & Signature)"]
        MR["Stage 6: Registration<br/>(MLflow Alias: challenger)"]
        MLF[("MLflow & DagsHub<br/>(Tracking & Registry)")]
    end

    subgraph CI_And_CD ["2. CI/CD Gates (GitHub Actions)"]
        PUSH["Push / PR"]
        LINT["ci.yml: Ruff, Mypy, Audit & Pytest"]
        REL["workflow_dispatch / v* Tag"]
        DR["cd.yml: dvc repro + Tests"]
        MP["Promote Model<br/>(challenger -> champion)"]
        DB["Build Docker Image<br/>(Non-root FastAPI + Healthcheck)"]
        ECR[("AWS ECR / Artifact Registry<br/>(sha & latest tags)")]
        EKS["AWS EKS / GKE Autopilot<br/>(kubectl apply k8s/manifest.yml)"]
    end

    subgraph Serving_And_Ops ["3. Production Serving & Observability"]
        POD["K8s Pod: FastAPI (:8080)"]
        SVC["Kubernetes LoadBalancer"]
        CLIENT["End User"]
        PROM["Prometheus (EC2 :9090)"]
        GRAF["Grafana (EC2 :3000)"]
    end

    S3 --> DI
    DI --> DP
    DP --> FE
    FE --> MT
    MT --> ME
    ME --> MR
    ME -.-> MLF
    MR -.-> MLF

    PUSH --> LINT
    REL --> DR
    DR --> MP
    MP --> DB
    DB --> ECR
    ECR --> EKS

    EKS --> POD
    POD --> SVC
    CLIENT --> SVC
    PROM -->|"Scrapes /metrics"| SVC
    GRAF -->|"Dashboards"| PROM

    style Data_And_Training fill:#000,stroke:#B5A3FF,color:#B5A3FF
    style CI_And_CD fill:#000,stroke:#FDE6B0,color:#FDE6B0
    style Serving_And_Ops fill:#000,stroke:#7CD6FF,color:#7CD6FF

    classDef pipelineNode fill:#B5A3FF22,stroke:#B5A3FF,color:#FFFFFF;
    classDef storageNode fill:#80FFEA22,stroke:#80FFEA,color:#F0F0FF;
    classDef cicdNode fill:#FDE6B022,stroke:#FDE6B0,color:#FFFFFF;
    classDef clientNode fill:#7CD6FF22,stroke:#7CD6FF,color:#F0F0FF;
    classDef teleNode fill:#FEB2D922,stroke:#FEB2D9,color:#FFFFFF;

    class DI,DP,FE,MT,ME,MR pipelineNode;
    class S3,MLF,ECR storageNode;
    class PUSH,LINT,REL,DR,MP,DB,EKS cicdNode;
    class POD,SVC,CLIENT clientNode;
    class PROM,GRAF teleNode;

    linkStyle default stroke:#aaaaaa,stroke-width:1px;
```

---

### 6-Stage DVC and Champion-Challenger Pipeline

The training and release lifecycle is orchestrated via [`dvc.yaml`](dvc.yaml) and [`cd.yml`](.github/workflows/cd.yml):

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "edgeLabelBackground": "transparent",
    "lineColor": "#aaaaaa"
  }
}}%%
flowchart TD
    __start__([dvc repro]):::first

    subgraph DVC_Stages ["DVC Pipeline (dvc.yaml)"]
        S1["data_ingestion<br/><i>data/raw</i>"]
        S2["data_preprocessing<br/><i>data/interim</i>"]
        S3["feature_engineering<br/><i>data/processed + vectorizer.pkl</i>"]
        S4["model_training<br/><i>files/models/model.pkl</i>"]
        S5["model_evaluation<br/><i>files/reports/metrics.json + model_info.json</i>"]
        S6["model_registration<br/><i>MLflow alias: challenger</i>"]

        S1 --> S2 --> S3 --> S4 --> S5 --> S6
    end

    __start__ --> S1
    S6 --> GATE{"tests/model_tests.py<br/>All Metrics >= 80%?"}

    GATE -->|"Yes"| PROMOTE["model_promotion.py<br/><i>challenger -> champion</i>"]
    GATE -->|"No"| FAIL([Block Release]):::last

    PROMOTE --> BUILD["Docker Build + ECR/AR Push<br/><i>:sha & :latest</i>"]
    BUILD --> DEPLOY(["EKS / GKE Rolling Deploy"]):::last

    style DVC_Stages fill:#000,stroke:#B5A3FF,color:#C7C6F5

    classDef default fill:#B5A3FF,color:#1e1e2e;
    classDef first fill:#AF87FF,color:#1e1e2e;
    classDef last fill:#AF87FF,color:#1e1e2e;
    classDef decisionNode fill:#FCCEA1,color:#1e1e2e;
    classDef actionNode fill:#B5A3FF,color:#1e1e2e;

    class GATE decisionNode;
    class S1,S2,S3,S4,S5,S6,PROMOTE,BUILD actionNode;

    linkStyle default stroke:#aaaaaa,stroke-width:1px;
```

---

### Core Subsystems Deep Dive

#### 1. Data Ingestion and Negation-Safe Preprocessing ([`src/data/`](src/data/))

- **Stratified Split (`data_ingestion.py`)**: Streams dataset from AWS S3 (`CLOUD_PROVIDER=aws`) or GCS (`CLOUD_PROVIDER=gcp`), drops duplicates, filters valid sentiment labels, and performs stratified `train_test_split` (`test_size=0.2`, `random_state=42`).
- **Negation Preservation (`data_preprocessing.py`)**: Strips HTML/URLs/punctuation, lemmatizes tokens, and explicitly retains negation words before stopword filtering:

```python
self.stop_words: set = set(stopwords.words("english"))
for keep in ("not", "no", "nor", "n't"):
    self.stop_words.discard(keep)
```

#### 2. Leakage-Free Feature Engineering ([`src/features/feature_engineering.py`](src/features/feature_engineering.py))

- Fits `TfidfVectorizer(max_features=10000)` **only** on training text and transforms test text using the fitted vocabulary.
- Persists the fitted vectorizer to `files/models/vectorizer.pkl` via `dill` so live inference uses the exact training vocabulary.

#### 3. L1 Logistic Regression and Evaluation ([`src/model/`](src/model/))

- Trains `LogisticRegression(C=1, solver="liblinear", penalty="l1", max_iter=10000)` for sparse feature selection and sub-5ms CPU inference.
- Logs metrics, `infer_signature(...)` schema, and model artifacts to MLflow/DagsHub, writing `files/reports/metrics.json` and `files/reports/model_info.json`.

| Metric | Value | Purpose |
| :--- | :--- | :--- |
| **Accuracy** | `0.8904` (89.04%) | Overall classification correctness |
| **Precision** | `0.8832` (88.32%) | Positive prediction reliability |
| **Recall** | `0.9007` (90.07%) | True positive capture rate |
| **F1-Score** | `0.8919` (89.19%) | Precision/recall balance |
| **ROC-AUC** | `0.9580` (95.80%) | Class ranking separability |

#### 4. Champion-Challenger Promotion Gate ([`model_registration.py`](src/model/model_registration.py), [`model_promotion.py`](src/model/model_promotion.py))

- `model_registration.py` registers each evaluated run under `doxa_classifier` with alias `challenger` (demoting any prior `challenger` to `suspended`).
- `tests/model_tests.py` verifies the model signature and enforces `>= 0.80` on Accuracy, Precision, Recall, and F1 before `model_promotion.py` promotes `challenger` → `champion`.

#### 5. Production Serving and Observability ([`app/app.py`](app/app.py), [`Dockerfile`](Dockerfile))

- **API Contract**: `POST /predict` enforces `Form(..., min_length=1, max_length=10000)` and global exception handlers return a uniform `ErrorResponse` JSON envelope (`{"detail": ..., "code": ...}`).
- **Container Hardening**: Runs as non-root `appuser` with a `HEALTHCHECK` probing `http://127.0.0.1:8080/healthz`.
- **Telemetry**: Exposes Prometheus metrics (`app_request_count`, `app_request_latency_seconds`, `app_error_count`, `model_prediction_count`, `app_input_length_chars`, `app_memory_usage_bytes`) on `/metrics`.

---

## How It Works

Imagine you push a change or trigger a release:

1. **Code Push (`ci.yml`)**: GitHub Actions runs `ruff` (format + lint), `mypy`, `uvx pip-audit`, `compileall`, and offline `pytest` in seconds without triggering training or deployment.
2. **Release Trigger (`cd.yml`)**: On `workflow_dispatch` or a `v*` tag, `dvc repro` runs all 6 pipeline stages and logs the run to DagsHub.
3. **Quality Gate**: `tests/model_tests.py` and `tests/app/test_app.py` validate the `challenger` model (`>= 80%` metrics) and inference endpoint.
4. **Promotion & Registry**: `model_promotion.py` promotes the model to `champion`; Docker packages FastAPI (`HOME=/tmp`, `tini`, non-root `appuser`) + `files/models/vectorizer.pkl` and pushes `<sha>` and `latest` tags to **AWS ECR** (or **Artifact Registry**).
5. **EKS / GKE Rollout & Monitoring**: Kubernetes pulls the new image onto **AWS EKS** (or **GKE Autopilot**) with `readOnlyRootFilesystem: true` and `emptyDir` mounts (`/app/logs`, `/tmp`), and Prometheus/Grafana track live predictions and latency.

---

## Configuration Reference

Hyperparameters and pipeline settings are centralized in [`config/params.yml`](config/params.yml):

- **`data_ingestion`**: `s3_dataset` (`"sample.csv"`), `gcs_csv_filename` (`"imbd_dataset.csv"`), `test_size` (`0.2`), `random_state` (`42`).
- **`data_preprocessing`**: `features` (`["review"]`), `target` (`"sentiment"`).
- **`feature_engineering`**: `max_features` (`10000`), `feature` (`"review"`).
- **`model_training`**: `target` (`"label"`), `c` (`1`), `solver` (`"liblinear"`), `penalty` (`"l1"`), `max_iter` (`10000`).

---

## Adapting to a New Task

Swapping the S3/GCS dataset and updating [`config/params.yml`](config/params.yml) handles splits, column names, and hyperparameters. Moving to a different classification domain or label schema also requires updating:

- **Text preprocessing ([`src/data/data_preprocessing.py`](src/data/data_preprocessing.py)):** Configured for English text, HTML/URL stripping, and negation-preserving stopwords (`not`, `no`, `nor`, `n't`). Adjust for non-English, code, or domain-specific inputs.
- **Label mapping and UI ([`src/data/data_ingestion.py`](src/data/data_ingestion.py), [`app/templates/index.html`](app/templates/index.html)):** Assumes binary `positive`/`negative` (`1`/`0`) labels and renders Doxa-specific sentiment labels and GIFs. Update for multi-class or custom class names.
- **Features and model ([`src/features/feature_engineering.py`](src/features/feature_engineering.py), [`src/model/model_training.py`](src/model/model_training.py)):** Uses `TfidfVectorizer` and `LogisticRegression`. Swap these stages for embeddings, non-linear models, or tabular feature pipelines.
- **Promotion gate ([`tests/model_tests.py`](tests/model_tests.py)):** Enforces `>= 0.80` on Accuracy, Precision, Recall, and F1 for Doxa; tune thresholds to match your task's class balance.

---

## Directory Structure

```text
trierops/
├── .github/
│   └── workflows/
│       ├── cd.yml                  # DVC, promotion, ECR/AR build, EKS/GKE deploy on tag/manual
│       ├── ci.yml                  # Ruff, mypy, pip-audit, compileall & pytest on push/PR; manual DVC tests
│       └── codeql.yml              # Weekly and main-branch Python CodeQL SAST scan
├── app/
│   ├── static/                     # CSS & sentiment GIF assets
│   ├── templates/                  # Jinja2 HTML templates
│   └── app.py                      # Production FastAPI app, ErrorResponse & /metrics
├── data/                           # DVC-tracked raw, interim, and processed splits
├── config/
│   └── params.yml                  # Centralized pipeline hyperparameters
├── files/
│   ├── models/                     # DVC-tracked model.pkl and vectorizer.pkl
│   └── reports/                    # metrics.json and model_info.json
├── k8s/
│   └── manifest.yml                # Kubernetes Deployment & LoadBalancer Service
├── logs/                           # Rotating runtime logs
├── notebooks/                      # Exploratory experiments
├── observability/
│   ├── grafana_dashboard.json      # 12-panel Grafana dashboard export
│   └── postman_performance.json    # Postman load/performance test collection
├── src/
│   ├── configuration/              # AWS S3 client connection
│   ├── constants/                  # Project-wide constants and keys
│   ├── data/                       # Ingestion and negation-preserving preprocessing
│   ├── entity/                     # Typed config and artifact dataclasses
│   ├── exception/                  # Custom exception with file + line tracing
│   ├── features/                   # Leakage-free TF-IDF feature engineering
│   ├── logger/                     # Centralized src.logger configuration
│   ├── model/                      # Training, MLflow eval, registration, promotion
│   ├── pipeline/                   # Training and prediction orchestration
│   └── utils/                      # YAML, CSV, and dill serialization helpers
├── tests/
│   ├── app/                        # Offline FastAPI endpoint & contract tests
│   ├── src/                        # Offline unit tests for src/ modules
│   ├── conftest.py                 # Shared mock env & FastAPI fixtures
│   └── model_tests.py              # MLflow signature & >= 80% metric gate tests
├── .dockerignore
├── .env.example                    # Environment variable template
├── .markdownlint.json              # Markdownlint rule config
├── .python-version                 # Pinned Python version (3.11)
├── AGENTS.md                       # Project-local agent conventions and gates
├── Dockerfile                      # Non-root FastAPI container with HEALTHCHECK
├── Makefile                        # Developer task shortcuts (sync, test, lint, typecheck)
├── dvc.yaml                        # 6-stage DVC pipeline definition
├── main.py                         # Training pipeline entry point
├── pyproject.toml                  # Project metadata, dependencies, and Ruff rules
├── run_tests.sh                    # Curated MLOps test runner (--fix, --no-sync, --with-model)
└── uv.lock                         # Locked dependency graph
```

---

## Getting Started

### 1. Setup

Clone the repository and sync dependencies with `uv`:

```bash
git clone <your-repo-url>
cd trierops
uv python install 3.11
uv sync --frozen --all-extras --dev
```

### 2. Configure

Copy `.env.example` to `.env` and fill in your AWS/GCP and DagsHub credentials:

```bash
cp .env.example .env
```

Required variables in `.env`:

```env
CLOUD_PROVIDER="gcp"
GCP_PROJECT_ID="your-gcp-project-id"
GCP_REGION="asia-south1"
DATASET_BUCKET_NAME="your-dataset-bucket-name"
DAGSHUB_URI="https://dagshub.com"
DAGSHUB_USERNAME="your-dagshub-username"
DAGSHUB_TOKEN="your-dagshub-token"
DAGSHUB_REPO="your-dagshub-repo"
AR_REPOSITORY="doxa"
```

### 3. Run

Run the 6-stage DVC pipeline (or `uv run python main.py`):

```bash
uv run dvc repro
```

Start the FastAPI server locally:

```bash
uv run uvicorn app.app:app --host 0.0.0.0 --port 8080
```

Or run via Docker:

```bash
docker build -t doxa:latest .
docker run -p 8080:8080 --env-file .env doxa:latest
```

Open `http://localhost:8080/` in your browser.

### 4. Cloud and CI/CD Deployment

- **GCP Artifact Registry & GKE**: Create Artifact Registry repo (`gcloud artifacts repositories create doxa --repository-format=docker --location=asia-south1`) and GKE Autopilot cluster (`gcloud container clusters create-auto doxa-cluster --region=asia-south1`).
- **GitHub Secrets**: Configure `GCP_SA_KEY`, `GCP_PROJECT_ID`, `GCP_REGION`, `AR_REPOSITORY`, `DATASET_BUCKET_NAME`, `DAGSHUB_URI`, `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`, and `DAGSHUB_REPO`.
- **Monitoring (EC2)**: Run Prometheus (`:9090`) scraping `/metrics` every 15s and import `observability/grafana_dashboard.json` into Grafana (`:3000`).

---

## Troubleshooting and FAQ

- **`tests/model_tests.py` fails locally with missing DagsHub credentials:** Ensure `.env` is populated from `.env.example` (`DAGSHUB_URI`, `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`, `DAGSHUB_REPO`) and `dvc repro` has produced `files/models/vectorizer.pkl`.
- **Docker container fails `HEALTHCHECK` on startup:** Check that `files/models/vectorizer.pkl` was copied into the image and DagsHub environment variables are passed via `--env-file .env`.
- **GitHub push only triggers lint checks:** By design, `.github/workflows/ci.yml` runs `ruff`, `mypy`, `pip-audit`, `compileall`, and offline `pytest` on every push/PR; trigger `.github/workflows/cd.yml` via `workflow_dispatch` or a `v*` tag to run full training, Artifact Registry push, and GKE rollout.
