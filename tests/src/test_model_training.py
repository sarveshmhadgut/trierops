import pandas as pd

from src.entity.config_entity import ModelTrainingConfig
from src.model.model_training import ModelTraining


def test_model_training_fits_logistic_regression() -> None:
    config = ModelTrainingConfig(
        target="sentiment",
        c=1.0,
        solver="liblinear",
        penalty="l2",
        max_iter=100,
    )
    trainer = ModelTraining(model_training_config=config)

    train_df = pd.DataFrame(
        {
            "feature_0": [0.1, 0.2, 0.9, 0.8],
            "feature_1": [0.9, 0.8, 0.1, 0.2],
            "sentiment": [0, 0, 1, 1],
        }
    )
    model = trainer._train_model(
        train_df=train_df,
        target="sentiment",
        c=1.0,
        solver="liblinear",
        penalty="l2",
        max_iter=100,
    )

    preds = model.predict(train_df[["feature_0", "feature_1"]])
    assert len(preds) == 4
