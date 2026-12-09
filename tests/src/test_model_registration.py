import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.entity.config_entity import ModelRegistrationConfig
from src.model.model_registration import ModelRegistration


def test_model_registration_init() -> None:
    config = ModelRegistrationConfig()
    registration = ModelRegistration(model_registration_config=config)
    assert registration.model_registration_config is config


def test_read_model_info_and_register_model(tmp_path: Path) -> None:
    info_path = tmp_path / "model_info.json"
    info_path.write_text(json.dumps({"run_id": "run123", "model_path": "model"}), encoding="utf-8")

    config = ModelRegistrationConfig()
    registration = ModelRegistration(model_registration_config=config)
    info = registration._read_model_info(str(info_path))
    assert info["run_id"] == "run123"

    mock_client = MagicMock()
    mock_mv = MagicMock(version="3")
    with (
        patch("src.model.model_registration.mlflow.register_model", return_value=mock_mv),
        patch(
            "src.model.model_registration.mlflow.tracking.MlflowClient", return_value=mock_client
        ),
    ):
        registration._register_model(model_name="doxa_classifier", model_info=info)

    mock_client.set_registered_model_alias.assert_called_with(
        name="doxa_classifier", alias="challenger", version="3"
    )
