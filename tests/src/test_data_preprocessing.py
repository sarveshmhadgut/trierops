from src.data.data_preprocessing import DataPreprocessing
from src.entity.config_entity import DataPreprocessingConfig


def _build_preprocessor() -> DataPreprocessing:
    config = DataPreprocessingConfig(features=["review"], target="sentiment")
    return DataPreprocessing(data_preprocessing_config=config)


def test_negation_words_retained_during_stopword_removal() -> None:
    dp = _build_preprocessor()
    tokens = ["this", "movie", "is", "not", "good", "and", "no", "fun", "nor", "bad"]
    filtered = dp._remove_stopwords(tokens)

    assert "not" in filtered
    assert "no" in filtered
    assert "nor" in filtered
    assert "this" not in filtered
    assert "and" not in filtered


def test_preprocess_text_strips_html_urls_and_preserves_negation() -> None:
    dp = _build_preprocessor()
    raw = "<p>Not a bad film! See https://example.com for more.</p>"
    cleaned = dp._preprocess_text(raw)

    assert "not" in cleaned.split()
    assert "http" not in cleaned
    assert "<p>" not in cleaned
