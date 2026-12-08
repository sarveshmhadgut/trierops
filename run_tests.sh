#!/usr/bin/env bash
set -eo pipefail

# ANSI Color Codes
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[0;33m'
RED='\033[0;31m'
BOLD='\033[1m'
NC='\033[0m' # No Color

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

AUTO_FIX=false
SKIP_SYNC=false
WITH_MODEL=false

print_usage() {
    cat << EOF
Usage: ./run_tests.sh [OPTIONS]

Options:
  --fix          Auto-fix code formatting, import sorting, and linting with ruff
  --no-sync      Skip dependency sync (uv sync) for faster offline checks
  --with-model   Also run live DagsHub/DVC model gate (tests/model_tests.py)
  -h, --help     Show this help message

Examples:
  ./run_tests.sh               # Run full offline validation and unit tests
  ./run_tests.sh --fix         # Auto-fix formatting/lint issues, then run tests
  ./run_tests.sh --no-sync     # Run offline checks using existing virtual env
  ./run_tests.sh --with-model  # Include live DagsHub model validation gate
EOF
}

for arg in "$@"; do
    case "$arg" in
        --fix)
            AUTO_FIX=true
            ;;
        --no-sync|--fast)
            SKIP_SYNC=true
            ;;
        --with-model)
            WITH_MODEL=true
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $arg${NC}"
            print_usage
            exit 1
            ;;
    esac
done

# Resolve tools (prefer local .venv, then system PATH, then uvx/uv run; safe for paths with spaces)
if [ -x "$SCRIPT_DIR/.venv/bin/ruff" ]; then RUFF_CMD=("$SCRIPT_DIR/.venv/bin/ruff")
elif command -v ruff &> /dev/null; then RUFF_CMD=("ruff")
else RUFF_CMD=("uvx" "ruff"); fi

if [ -x "$SCRIPT_DIR/.venv/bin/mypy" ]; then MYPY_CMD=("$SCRIPT_DIR/.venv/bin/mypy")
elif command -v mypy &> /dev/null; then MYPY_CMD=("mypy")
else MYPY_CMD=("uvx" "mypy"); fi

if [ -x "$SCRIPT_DIR/.venv/bin/pytest" ]; then PYTEST_CMD=("$SCRIPT_DIR/.venv/bin/pytest")
elif command -v pytest &> /dev/null; then PYTEST_CMD=("pytest")
else PYTEST_CMD=("uv" "run" "pytest"); fi

if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then PYTHON_CMD=("$SCRIPT_DIR/.venv/bin/python")
elif command -v python3 &> /dev/null; then PYTHON_CMD=("python3")
else PYTHON_CMD=("uv" "run" "python"); fi

TARGETS="src app tests main.py"
MYPY_TARGETS="src app"

echo -e "\n${BOLD}${BLUE}====================================================${NC}"
echo -e "${BOLD}${BLUE}             TRIEROPS TEST & VALIDATION SUITE          ${NC}"
echo -e "${BOLD}${BLUE}====================================================${NC}"

if [ "$AUTO_FIX" = true ]; then
    echo -e "${YELLOW}==> [Auto-Fix] Resolving import sorting, linting, and formatting...${NC}"
    "${RUFF_CMD[@]}" check --select I --fix . || true
    "${RUFF_CMD[@]}" check --fix . || true
    "${RUFF_CMD[@]}" format . || true
    echo
fi

if [ "$SKIP_SYNC" = false ]; then
    echo -e "${BLUE}==> [1/7] Installing/syncing dependencies (uv sync --frozen)...${NC}"
    uv sync --frozen --all-extras --dev
else
    echo -e "${YELLOW}==> [1/7] Skipping dependency sync (--no-sync)...${NC}"
fi

echo -e "${BLUE}==> [2/7] Checking code formatting (ruff format)...${NC}"
"${RUFF_CMD[@]}" format --check .

echo -e "${BLUE}==> [3/7] Checking import sorting (ruff isort)...${NC}"
"${RUFF_CMD[@]}" check --select I .

echo -e "${BLUE}==> [4/7] Linting code (ruff check)...${NC}"
"${RUFF_CMD[@]}" check .

echo -e "${BLUE}==> [5/7] Type checking (mypy)...${NC}"
"${MYPY_CMD[@]}" $MYPY_TARGETS --explicit-package-bases --ignore-missing-imports

echo -e "${BLUE}==> [6/7] Bytecode compilation & DVC/YAML syntax verification...${NC}"
"${PYTHON_CMD[@]}" -m compileall -q $TARGETS
"${PYTHON_CMD[@]}" -c "import yaml; yaml.safe_load(open('dvc.yaml')); yaml.safe_load(open('config/params.yml'))"

if command -v markdownlint-cli2 &> /dev/null; then
    echo -e "${BLUE}==> [7/7] Linting documentation (markdownlint-cli2)...${NC}"
    markdownlint-cli2 README.md AGENTS.md
elif [ -f ".markdownlint.json" ] && command -v markdownlint &> /dev/null; then
    echo -e "${BLUE}==> [7/7] Linting documentation (markdownlint)...${NC}"
    markdownlint README.md AGENTS.md --config .markdownlint.json
fi

echo -e "${BLUE}==> [Pytest] Running offline unit tests (tests/app tests/src)...${NC}"
AWS_ACCESS_KEY_ID="${AWS_ACCESS_KEY_ID:-goofy-ahh-aws-key}" \
AWS_SECRET_ACCESS_KEY="${AWS_SECRET_ACCESS_KEY:-goofy-ahh-aws-secret}" \
AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}" \
DATASET_BUCKET_NAME="${DATASET_BUCKET_NAME:-mock-trierops-bucket}" \
DAGSHUB_URI="${DAGSHUB_URI:-https://example.com}" \
DAGSHUB_USERNAME="${DAGSHUB_USERNAME:-test-user}" \
DAGSHUB_TOKEN="${DAGSHUB_TOKEN:-goofy-ahh-dagshub-key}" \
DAGSHUB_REPO="${DAGSHUB_REPO:-test-repo}" \
GOOGLE_API_KEY="${GOOGLE_API_KEY:-goofy-ahh-google-key}" \
LANGCHAIN_API_KEY="${LANGCHAIN_API_KEY:-goofy-ahh-langchain-key}" \
LANGCHAIN_TRACING_V2="false" \
LANGSMITH_TRACING="false" \
"${PYTEST_CMD[@]}" tests/app tests/src

if [ "$WITH_MODEL" = true ]; then
    echo -e "${BLUE}==> [Model Gate] Running live DagsHub model tests (tests/model_tests.py)...${NC}"
    PYTHONPATH=. "${PYTHON_CMD[@]}" tests/model_tests.py
fi

echo -e "\n${BOLD}${GREEN}====================================================${NC}"
echo -e "${BOLD}${GREEN}    ✔ All TRIEROPS checks passed!                       ${NC}"
echo -e "${BOLD}${GREEN}====================================================${NC}\n"
