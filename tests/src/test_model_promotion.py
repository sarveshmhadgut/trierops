from src.entity.config_entity import ModelPromotionConfig
from src.model.model_promotion import ModelPromotion


def test_model_promotion_initializes_with_config() -> None:
    config = ModelPromotionConfig()
    promoter = ModelPromotion(model_promotion_config=config)
    assert promoter.model_promotion_config is config
