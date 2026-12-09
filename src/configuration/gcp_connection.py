import sys
from io import StringIO

import pandas as pd
from google.cloud import storage

from src.exception import MyException


class GCSOperations:
    """
    Wrapper around basic Google Cloud Storage operations required by the pipeline.

    Responsibilities:
        - Fetching a CSV file from GCS into a pandas DataFrame.
    """

    def __init__(
        self,
        bucket_name: str,
        project_id: str | None = None,
    ) -> None:
        """
        Initialize the GCS client with provided bucket and optional project ID.

        Args:
            bucket_name (str): Name of the GCS bucket.
            project_id (str | None): Optional GCP project ID. Uses ADC default if omitted.
        """
        try:
            self.bucket_name: str = bucket_name
            self.storage_client = (
                storage.Client(project=project_id) if project_id else storage.Client()
            )

        except Exception as e:
            raise MyException(e, sys) from e

    def fetch_csv_from_gcs(self, blob_name: str) -> pd.DataFrame:
        """
        Fetch a CSV file from GCS and load it into a pandas DataFrame.

        Args:
            blob_name (str): Object path of the CSV file in the GCS bucket.

        Returns:
            pd.DataFrame: DataFrame containing the loaded CSV data.

        Raises:
            MyException: If the GCS read or CSV parsing fails.
        """
        try:
            bucket = self.storage_client.bucket(self.bucket_name)
            blob = bucket.blob(blob_name)
            csv_text: str = blob.download_as_text(encoding="utf-8")

            df: pd.DataFrame = pd.read_csv(StringIO(csv_text))
            return df

        except Exception as e:
            raise MyException(e, sys) from e


__all__ = ["GCSOperations"]
