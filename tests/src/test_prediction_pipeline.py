from unittest.mock import MagicMock

from src.entity.config_entity import PredictionPipelineConfig
from src.pipeline.prediction_pipeline import PredictionPipeline


def test_prediction_pipeline_initial_state() -> None:
    config = PredictionPipelineConfig()
    pipeline = PredictionPipeline(prediction_pipeline_config=config)
    assert pipeline._dagshub_connected is False
    assert pipeline._vectorizer is None
    assert pipeline._model is None


def test_get_latest_model_version_prefers_champion_alias(monkeypatch) -> None:
    config = PredictionPipelineConfig()
    pipeline = PredictionPipeline(prediction_pipeline_config=config)

    expected = MagicMock()
    expected.version = "7"
    mock_client = MagicMock()
    mock_client.get_model_version_by_alias.return_value = expected
    monkeypatch.setattr("mlflow.MlflowClient", lambda: mock_client)

    result = pipeline._get_latest_model_version("trierops_classifier")
    assert result is expected
    mock_client.get_model_version_by_alias.assert_called_once_with(
        "trierops_classifier", "champion"
    )
