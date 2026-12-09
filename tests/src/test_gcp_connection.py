from unittest.mock import MagicMock

from src.configuration.gcp_connection import GCSOperations


def test_gcs_operations_fetch_csv_from_gcs(monkeypatch) -> None:
    mock_blob = MagicMock()
    mock_blob.download_as_text.return_value = "review,sentiment\nGreat film,positive\n"

    mock_bucket = MagicMock()
    mock_bucket.blob.return_value = mock_blob

    mock_client = MagicMock()
    mock_client.bucket.return_value = mock_bucket

    monkeypatch.setattr("google.cloud.storage.Client", lambda **_kwargs: mock_client)

    gcs = GCSOperations(bucket_name="test-bucket", project_id="trierops")
    df = gcs.fetch_csv_from_gcs("imdb.csv")

    assert list(df.columns) == ["review", "sentiment"]
    assert len(df) == 1
    mock_client.bucket.assert_called_once_with("test-bucket")
    mock_bucket.blob.assert_called_once_with("imdb.csv")
    mock_blob.download_as_text.assert_called_once_with(encoding="utf-8")
