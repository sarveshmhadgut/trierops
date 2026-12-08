from unittest.mock import MagicMock

import pytest

import main as entrypoint
from src.exception import MyException


def test_main_defaults_to_train(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_pipeline = MagicMock()
    monkeypatch.setattr(
        "src.pipeline.training_pipeline.TrainPipeline",
        lambda: mock_pipeline,
    )

    exit_code = entrypoint.main([])
    assert exit_code == 0
    mock_pipeline.run_pipeline.assert_called_once_with()


def test_main_serve_invokes_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_run = MagicMock()
    monkeypatch.setattr("uvicorn.run", mock_run)

    exit_code = entrypoint.main(["serve", "--host", "127.0.0.1", "--port", "9000"])
    assert exit_code == 0
    mock_run.assert_called_once_with("app.app:app", host="127.0.0.1", port=9000, reload=False)


def test_main_clean_invokes_remove_pycache(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_clean = MagicMock()
    monkeypatch.setattr(entrypoint, "remove_pycache", mock_clean)

    exit_code = entrypoint.main(["clean", "--path", "src"])
    assert exit_code == 0
    mock_clean.assert_called_once_with("src")


def test_main_keyboard_interrupt_returns_130(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_interrupt() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("src.pipeline.training_pipeline.TrainPipeline", _raise_interrupt)
    assert entrypoint.main(["train"]) == 130


def test_main_wraps_errors_in_my_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_boom() -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr("src.pipeline.training_pipeline.TrainPipeline", _raise_boom)
    with pytest.raises(MyException):
        entrypoint.main(["train"])
