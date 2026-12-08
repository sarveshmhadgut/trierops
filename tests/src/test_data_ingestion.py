import pandas as pd

from src.data.data_ingestion import DataIngestion
from src.entity.config_entity import DataIngestionConfig


def test_data_ingestion_preprocess_maps_sentiment_and_deduplicates() -> None:
    config = DataIngestionConfig(test_size=0.2, random_state=42)
    ingestion = DataIngestion(data_ingestion_config=config)

    raw_df = pd.DataFrame(
        {
            "review": ["great movie", "great movie", "bad movie"],
            "sentiment": ["positive", "positive", "negative"],
        }
    )
    processed = ingestion._preprocess_data(raw_df)

    assert len(processed) == 2
    assert list(processed["sentiment"]) == ["positive", "negative"]
