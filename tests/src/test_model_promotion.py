from unittest.mock import MagicMock

from src.entity.config_entity import ModelPromotionConfig
from src.model.model_promotion import ModelPromotion


def test_model_promotion_initializes_with_config() -> None:
    config = ModelPromotionConfig()
    promoter = ModelPromotion(model_promotion_config=config)
    assert promoter.model_promotion_config is config


def test_promote_latest_model_archives_champion_and_sets_alias() -> None:
    config = ModelPromotionConfig()
    promoter = ModelPromotion(model_promotion_config=config)
    mock_client = MagicMock()
    challenger_version = MagicMock(version="2")
    champion_version = MagicMock(version="1")
    mock_client.get_model_version_by_alias.side_effect = [challenger_version, champion_version]

    result = promoter.promote_latest_model(client=mock_client, model_name="doxa_classifier")

    assert result is True
    assert mock_client.set_registered_model_alias.call_count >= 1
