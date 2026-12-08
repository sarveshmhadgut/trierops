import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def mock_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide safe mock credentials for offline unit tests."""
    monkeypatch.setenv("DAGSHUB_URI", "https://example.com")
    monkeypatch.setenv("DAGSHUB_USERNAME", "test-user")
    monkeypatch.setenv("DAGSHUB_TOKEN", "goofy-ahh-dagshub-key")
    monkeypatch.setenv("DAGSHUB_REPO", "test-repo")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "goofy-ahh-aws-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "goofy-ahh-aws-secret")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")


@pytest.fixture(autouse=True)
def mock_nltk_if_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fallback NLTK mocks when corpora are absent in offline environments."""
    from nltk.corpus import stopwords

    try:
        stopwords.words("english")
    except LookupError:
        import src.data.data_preprocessing as dp

        monkeypatch.setattr(
            dp,
            "stopwords",
            SimpleNamespace(
                words=lambda _lang="english": [
                    "this",
                    "the",
                    "is",
                    "in",
                    "and",
                    "not",
                    "no",
                    "nor",
                    "n't",
                ]
            ),
        )
        monkeypatch.setattr(dp, "word_tokenize", lambda text: text.split())
        monkeypatch.setattr(dp.WordNetLemmatizer, "lemmatize", lambda _self, word: word)


@pytest.fixture()
def fastapi_client(monkeypatch: pytest.MonkeyPatch):
    """Return a FastAPI TestClient with PredictionPipeline mocked offline."""
    from fastapi.testclient import TestClient

    mock_pipeline = MagicMock()
    mock_pipeline.preheat.return_value = None
    mock_pipeline.run_prediction_pipeline.return_value = 1

    monkeypatch.setattr(
        "src.pipeline.prediction_pipeline.PredictionPipeline",
        lambda *args, **kwargs: mock_pipeline,
    )

    if "app.app" in sys.modules:
        del sys.modules["app.app"]

    import app.app as app_module

    client = TestClient(app_module.app, raise_server_exceptions=False)
    return client, mock_pipeline
