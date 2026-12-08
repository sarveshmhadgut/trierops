from src.entity.artifact_entity import (
    DataIngestionArtifacts,
    DataPreprocessingArtifacts,
    FeatureEngineeringArtifacts,
    ModelEvaluationArtifacts,
    ModelTrainingArtifacts,
)


def test_artifact_dataclasses_store_filepaths() -> None:
    di = DataIngestionArtifacts(raw_train_filepath="train.csv", raw_test_filepath="test.csv")
    dp = DataPreprocessingArtifacts(
        interim_train_filepath="itrain.csv", interim_test_filepath="itest.csv"
    )
    fe = FeatureEngineeringArtifacts(
        processed_train_filepath="ptrain.csv",
        processed_test_filepath="ptest.csv",
        vectorizer_filepath="vec.pkl",
    )
    mt = ModelTrainingArtifacts(model_filepath="model.pkl")
    me = ModelEvaluationArtifacts(metrics_filepath="metrics.json", model_info_filepath="info.json")

    assert di.raw_train_filepath == "train.csv"
    assert dp.interim_test_filepath == "itest.csv"
    assert fe.vectorizer_filepath == "vec.pkl"
    assert mt.model_filepath == "model.pkl"
    assert me.metrics_filepath == "metrics.json"
