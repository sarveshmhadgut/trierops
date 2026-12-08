from io import BytesIO
from unittest.mock import MagicMock

from src.configuration.aws_connection import S3Operations


def test_s3_operations_fetch_csv_from_s3(monkeypatch) -> None:
    mock_client = MagicMock()
    mock_client.get_object.return_value = {
        "Body": BytesIO(b"review,sentiment\nGreat film,positive\n")
    }
    monkeypatch.setattr("boto3.client", lambda *_args, **_kwargs: mock_client)

    s3 = S3Operations(
        bucket_name="test-bucket",
        aws_access_key="goofy-ahh-aws-key",
        aws_secret_key="goofy-ahh-aws-secret",
    )
    df = s3.fetch_csv_from_s3("imdb.csv")

    assert list(df.columns) == ["review", "sentiment"]
    assert len(df) == 1
    mock_client.get_object.assert_called_once_with(Bucket="test-bucket", Key="imdb.csv")
