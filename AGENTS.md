# TrierOps Project Guidelines

## Overview

End-to-end, config-driven MLOps classification pipeline/framework (`TrierOps`), demonstrated on the `Doxa` IMDb sentiment classification app using Python 3.11+, DVC, MLflow/DagsHub, FastAPI, Docker, and GCP (GCS, Artifact Registry, GKE).

## Repository Layout

- `app/` — `Doxa` FastAPI inference server (`app/app.py`)
- `src/` — `TrierOps` pipeline modules (`constants/`, `configuration/`, `data/`, `entity/`, `exception/`, `features/`, `logger/`, `model/`, `pipeline/`, `utils/`)
- `tests/` — `tests/app/` & `tests/src/` (`pytest`) and `tests/model_tests.py` (MLflow/DagsHub model validation)
- `.github/workflows/ci.yml` — Runs `ruff` (format + lint), `mypy`, `pip-audit`, `compileall`, and offline `pytest` on push/PR; DVC pipeline tests run on `workflow_dispatch`
- `.github/workflows/cd.yml` — Runs full pipeline, Docker Artifact Registry build, and GKE deploy on `workflow_dispatch` or `v*` tags

## Development & Quality Gates

- **Package manager:** `uv` (`uv python install 3.11`, `uv sync --frozen --all-extras --dev`)
- **Lint & type check:** `uvx ruff format --check .`, `uvx ruff check .`, `uvx mypy src app --explicit-package-bases --ignore-missing-imports`, and `uv run python -m compileall -q src app tests main.py`
- **Tests:** `./run_tests.sh --no-sync` or `uv run pytest tests/app tests/src` (offline), and `./run_tests.sh --with-model` / `uv run python tests/model_tests.py` (requires DagsHub/DVC artifacts)

## Conventions & Guardrails

- Use `src.logger` for logging instead of direct `import logging`.
- Use `.get(...)` on config dictionaries (`config/params.yml`) rather than raw subscripting.
- Keep `__all__` at the bottom of `app/` and `src/` modules and use Python 3.11+ native typing (`X | None`, `list[...]`, `dict[...]`).
- Never read or commit `.env`; reference `.env.example` only.
