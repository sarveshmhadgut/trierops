import pandas as pd

from src.entity.config_entity import FeatureEngineeringConfig
from src.features.feature_engineering import FeatureEngineering


def test_apply_tfidf_fits_only_on_train_split() -> None:
    config = FeatureEngineeringConfig(max_features=10, feature="review", target="sentiment")
    fe = FeatureEngineering(feature_engineering_config=config)

    train_df = pd.DataFrame({"review": ["great movie", "bad film"], "sentiment": [1, 0]})
    test_df = pd.DataFrame({"review": ["unseenword movie"], "sentiment": [1]})

    processed_train, processed_test, vectorizer = fe._apply_tfidf(
        train_df=train_df,
        test_df=test_df,
        feature="review",
        target="sentiment",
        max_features=10,
    )

    assert "unseenword" not in vectorizer.vocabulary_
    assert "movie" in vectorizer.vocabulary_
    assert list(processed_train["label"]) == [1, 0]
    assert list(processed_test["label"]) == [1]
    assert processed_train.shape[1] == processed_test.shape[1]
