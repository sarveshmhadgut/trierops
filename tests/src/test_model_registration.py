from src.entity.config_entity import ModelRegistrationConfig
from src.model.model_registration import ModelRegistration


def test_model_registration_init() -> None:
    config = ModelRegistrationConfig()
    registration = ModelRegistration(model_registration_config=config)
    assert registration.model_registration_config is config
