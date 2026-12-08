from unittest.mock import MagicMock

from src.pipeline.training_pipeline import TrainPipeline


def test_train_pipeline_runs_all_stages(monkeypatch) -> None:
    pipeline = TrainPipeline()

    mock_di = MagicMock()
    mock_dp = MagicMock()
    mock_fe = MagicMock()
    mock_mt = MagicMock()
    mock_me = MagicMock()
    mock_mr = MagicMock()

    monkeypatch.setattr("src.pipeline.training_pipeline.DataIngestion", lambda *_a, **_kw: mock_di)
    monkeypatch.setattr(
        "src.pipeline.training_pipeline.DataPreprocessing", lambda *_a, **_kw: mock_dp
    )
    monkeypatch.setattr(
        "src.pipeline.training_pipeline.FeatureEngineering", lambda *_a, **_kw: mock_fe
    )
    monkeypatch.setattr("src.pipeline.training_pipeline.ModelTraining", lambda *_a, **_kw: mock_mt)
    monkeypatch.setattr(
        "src.pipeline.training_pipeline.ModelEvaluation", lambda *_a, **_kw: mock_me
    )
    monkeypatch.setattr(
        "src.pipeline.training_pipeline.ModelRegistration", lambda *_a, **_kw: mock_mr
    )

    pipeline.run_pipeline()

    mock_di.initiate_data_ingestion.assert_called_once()
    mock_dp.initiate_data_preprocessing.assert_called_once()
    mock_fe.initiate_feature_engineering.assert_called_once()
    mock_mt.initiate_model_training.assert_called_once()
    mock_me.initiate_model_evaluation.assert_called_once()
    mock_mr.initiate_model_registration.assert_called_once()
