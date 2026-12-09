"""
TrierOps project constants and environment variable key contracts.
"""

from pathlib import Path

from yaml import safe_load

_PARAMS_PATH = Path("config/params.yml")
_PARAMS: dict = {}
if _PARAMS_PATH.exists():
    with _PARAMS_PATH.open("r", encoding="utf-8") as _f:
        _PARAMS = safe_load(_f) or {}

PIPELINE_NAME: str = ""
DATA_DIRNAME: str = "data"
MODELS_DIRNAME: str = "files/models"
REPORTS_DIRNAME: str = "files/reports"

# aws setup
DVC_BUCKET_NAME: str = "DVC_BUCKET_NAME"
DATASET_BUCKET_NAME: str = "DATASET_BUCKET_NAME"
CLOUD_PROVIDER: str = "CLOUD_PROVIDER"
AWS_ACCESS_KEY_ID: str = "AWS_ACCESS_KEY_ID"
AWS_SECRET_ACCESS_KEY: str = "AWS_SECRET_ACCESS_KEY"
AWS_REGION: str = "AWS_DEFAULT_REGION"
AWS_CSV_FILENAME: str = str(_PARAMS.get("data_ingestion", {}).get("s3_csv_filename", "imdb.csv"))

# gcp setup
GCP_PROJECT_ID: str = "GCP_PROJECT_ID"
GCP_REGION: str = "GCP_REGION"
GCS_CSV_FILENAME: str = str(
    _PARAMS.get("data_ingestion", {}).get(
        "gcs_csv_filename",
        _PARAMS.get("data_ingestion", {}).get("s3_csv_filename", "imdb.csv"),
    )
)

# dagshub setup
DAGSHUB_URI: str = "DAGSHUB_URI"
DAGSHUB_REPO: str = "DAGSHUB_REPO"
DAGSHUB_USERNAME: str = "DAGSHUB_USERNAME"
DAGSHUB_TOKEN: str = "DAGSHUB_TOKEN"

# data ingestion
DATA_INGESTION_DIRNAME: str = "raw"
RAW_TRAIN_FILENAME: str = "raw_train.csv"
RAW_TEST_FILENAME: str = "raw_test.csv"

# data preprocessing
INTERIM_DATA_DIRNAME: str = "interim"
INTERIM_TRAIN_FILENAME: str = "interim_train.csv"
INTERIM_TEST_FILENAME: str = "interim_test.csv"

# feature engineering
PROCESSED_DATA_DIRNAME: str = "processed"
PROCESSED_TRAIN_FILENAME: str = "processed_train.csv"
PROCESSED_TEST_FILENAME: str = "processed_test.csv"
VECTORIZER_FILENAME: str = "vectorizer.pkl"

# model training
MODEL_FILENAME: str = "model.pkl"

# model evaluation
METRICS_FILENAME: str = "metrics.json"
MODEL_INFO_FILENAME: str = "model_info.json"

# model registration
REGISTRATION_MODEL_NAME: str = str(
    _PARAMS.get("model_registration", {}).get("registered_model_name", "trierops_classifier")
)

__all__: list[str] = [
    "AWS_ACCESS_KEY_ID",
    "AWS_CSV_FILENAME",
    "AWS_REGION",
    "AWS_SECRET_ACCESS_KEY",
    "CLOUD_PROVIDER",
    "DAGSHUB_REPO",
    "DAGSHUB_TOKEN",
    "DAGSHUB_URI",
    "DAGSHUB_USERNAME",
    "DATASET_BUCKET_NAME",
    "DATA_DIRNAME",
    "DATA_INGESTION_DIRNAME",
    "DVC_BUCKET_NAME",
    "GCP_PROJECT_ID",
    "GCP_REGION",
    "GCS_CSV_FILENAME",
    "INTERIM_DATA_DIRNAME",
    "INTERIM_TEST_FILENAME",
    "INTERIM_TRAIN_FILENAME",
    "METRICS_FILENAME",
    "MODELS_DIRNAME",
    "MODEL_FILENAME",
    "MODEL_INFO_FILENAME",
    "PIPELINE_NAME",
    "PROCESSED_DATA_DIRNAME",
    "PROCESSED_TEST_FILENAME",
    "PROCESSED_TRAIN_FILENAME",
    "RAW_TEST_FILENAME",
    "RAW_TRAIN_FILENAME",
    "REGISTRATION_MODEL_NAME",
    "REPORTS_DIRNAME",
    "VECTORIZER_FILENAME",
]
