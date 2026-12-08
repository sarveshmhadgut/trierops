from src.entity.config_entity import PredictionPipelineConfig, TrainingPipelineConfig


def test_training_pipeline_config_defaults() -> None:
    cfg = TrainingPipelineConfig()
    assert isinstance(cfg.pipeline_name, str)
    assert cfg.data_dirpath == "data"
    assert cfg.models_dirpath == "files/models"


def test_prediction_pipeline_config_paths() -> None:
    cfg = PredictionPipelineConfig()
    assert cfg.vectorizer_filepath.endswith("vectorizer.pkl")
    assert cfg.model_name
