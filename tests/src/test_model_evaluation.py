import numpy as np
from sklearn.dummy import DummyClassifier

from src.entity.config_entity import ModelEvaluationConfig
from src.model.model_evaluation import ModelEvaluation


def test_model_evaluation_computes_metrics() -> None:
    config = ModelEvaluationConfig(target="sentiment")
    evaluator = ModelEvaluation(model_evaluation_config=config)

    x_test = np.array([[0.0], [1.0], [0.0], [1.0]])
    y_test = np.array([0, 1, 0, 1])
    clf = DummyClassifier(strategy="most_frequent").fit(x_test, y_test)

    metrics = evaluator._evaluate_model(clf, x_test, y_test)
    assert set(metrics.keys()) == {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "log_loss",
    }
    assert 0.0 <= metrics["accuracy"] <= 1.0
