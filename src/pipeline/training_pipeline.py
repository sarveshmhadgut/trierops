import os
import sys

from src.data.data_ingestion import DataIngestion
from src.data.data_preprocessing import DataPreprocessing
from src.entity.artifact_entity import (
    DataIngestionArtifacts,
    DataPreprocessingArtifacts,
    FeatureEngineeringArtifacts,
    ModelEvaluationArtifacts,
    ModelTrainingArtifacts,
)
from src.entity.config_entity import (
    DataIngestionConfig,
    DataPreprocessingConfig,
    FeatureEngineeringConfig,
    ModelEvaluationConfig,
    ModelRegistrationConfig,
    ModelTrainingConfig,
)
from src.exception import MyException
from src.features.feature_engineering import FeatureEngineering
from src.logger import logging
from src.model.model_evaluation import ModelEvaluation
from src.model.model_registration import ModelRegistration
from src.model.model_training import ModelTraining
from src.utils.main_utils import read_yaml_file

terminal_width: int = os.get_terminal_size().columns if os.isatty(1) else 80


class TrainPipeline:
    """
    Orchestrates execution of the end-to-end training pipeline.

    Responsibilities:
        - Configure and initialize all pipeline stages.
        - Execute stages sequentially from Ingestion through Registration.
        - Pass artifacts between stages.

    Stages:
        1. Data Ingestion
        2. Data Preprocessing
        3. Feature Engineering
        4. Model Training
        5. Model Evaluation
        6. Model Registration
    """

    def __init__(self) -> None:
        """
        Initialize the TrainPipeline by constructing stage configurations
        from config/params.yml.

        Raises:
            MyException: If initialization fails.
        """
        try:
            params = read_yaml_file(filepath="config/params.yml")
            di_params = params.get("data_ingestion", {})
            dp_params = params.get("data_preprocessing", {})
            fe_params = params.get("feature_engineering", {})
            mt_params = params.get("model_training", {})

            self.data_ingestion_config: DataIngestionConfig = DataIngestionConfig(
                test_size=float(di_params.get("test_size", 0.2)),
                random_state=int(di_params.get("random_state", 42)),
            )

            self.data_preprocessing_config: DataPreprocessingConfig = DataPreprocessingConfig(
                features=list(dp_params.get("features", [])),
                target=str(dp_params.get("target", "")),
            )

            self.feature_engineering_config: FeatureEngineeringConfig = FeatureEngineeringConfig(
                max_features=int(fe_params.get("max_features", 5000)),
                feature=str(fe_params.get("feature", "")),
                target=str(dp_params.get("target", "")),
            )

            self.model_training_config: ModelTrainingConfig = ModelTrainingConfig(
                target=str(mt_params.get("target", "")),
                c=float(mt_params.get("c", 1.0)),
                solver=str(mt_params.get("solver", "liblinear")),
                penalty=str(mt_params.get("penalty", "l2")),
                max_iter=int(mt_params.get("max_iter", 100)),
            )

            self.model_evaluation_config: ModelEvaluationConfig = ModelEvaluationConfig(
                target=str(mt_params.get("target", "")),
            )

            self.model_registration_config: ModelRegistrationConfig = ModelRegistrationConfig()

        except Exception as e:
            raise MyException(e, sys) from e

    def start_data_ingestion(self) -> DataIngestionArtifacts:
        """
        Run the data ingestion stage of the pipeline.

        Returns:
            DataIngestionArtifacts: Paths to the ingested training and testing datasets.

        Raises:
            MyException: If data ingestion fails.
        """
        try:
            data_ingestor: DataIngestion = DataIngestion(
                data_ingestion_config=self.data_ingestion_config
            )

            data_ingestion_artifacts: DataIngestionArtifacts = (
                data_ingestor.initiate_data_ingestion()
            )
            return data_ingestion_artifacts

        except Exception as e:
            raise MyException(e, sys) from e

    def start_data_preprocessing(self) -> DataPreprocessingArtifacts:
        """
        Run the data preprocessing stage of the pipeline.

        Returns:
            DataPreprocessingArtifacts: Paths to the interim (preprocessed) train/test CSVs.

        Raises:
            MyException: If data preprocessing fails.
        """
        try:
            data_preprocessor: DataPreprocessing = DataPreprocessing(
                data_preprocessing_config=self.data_preprocessing_config
            )

            data_preprocessing_artifacts: DataPreprocessingArtifacts = (
                data_preprocessor.initiate_data_preprocessing()
            )

            return data_preprocessing_artifacts

        except Exception as e:
            raise MyException(e, sys) from e

    def start_feature_engineering(self) -> FeatureEngineeringArtifacts:
        """
        Run the feature engineering stage of the pipeline.

        Returns:
            FeatureEngineeringArtifacts: Paths to processed train/test data and vectorizer.

        Raises:
            MyException: If feature engineering fails.
        """
        try:
            feature_engineer: FeatureEngineering = FeatureEngineering(
                feature_engineering_config=self.feature_engineering_config
            )

            feature_engineering_artifacts: FeatureEngineeringArtifacts = (
                feature_engineer.initiate_feature_engineering()
            )

            return feature_engineering_artifacts

        except Exception as e:
            raise MyException(e, sys) from e

    def start_model_training(self) -> ModelTrainingArtifacts:
        """
        Run the model training stage of the pipeline.

        Returns:
            ModelTrainingArtifacts: Path to the persisted trained model.

        Raises:
            MyException: If model training fails.
        """
        try:
            model_trainer: ModelTraining = ModelTraining(
                model_training_config=self.model_training_config
            )

            model_training_artifacts: ModelTrainingArtifacts = (
                model_trainer.initiate_model_training()
            )

            return model_training_artifacts

        except Exception as e:
            raise MyException(e, sys) from e

    def start_model_evaluation(self) -> ModelEvaluationArtifacts:
        """
        Run the model evaluation stage of the pipeline.

        Returns:
            ModelEvaluationArtifacts: Paths to the metrics and model info reports.

        Raises:
            MyException: If model evaluation fails.
        """
        try:
            model_evaluator: ModelEvaluation = ModelEvaluation(
                model_evaluation_config=self.model_evaluation_config
            )

            model_evaluation_artifacts: ModelEvaluationArtifacts = (
                model_evaluator.initiate_model_evaluation()
            )
            return model_evaluation_artifacts

        except Exception as e:
            raise MyException(e, sys) from e

    def start_model_registration(self) -> None:
        """
        Run the model registration stage of the pipeline.

        Returns:
            None

        Raises:
            MyException: If model registration fails.
        """
        try:
            model_register: ModelRegistration = ModelRegistration(
                model_registration_config=self.model_registration_config
            )

            model_register.initiate_model_registration()

        except Exception as e:
            raise MyException(e, sys) from e

    def run_pipeline(self) -> None:
        """
        Execute the full training pipeline in sequence.

        Raises:
            MyException: If the pipeline fails.
        """
        try:
            logging.info("=" * terminal_width)
            logging.info("Training Pipeline")
            logging.info("-" * terminal_width)

            # Stage 1: Data Ingestion
            logging.info("Stage 1: Data Ingestion")
            self.start_data_ingestion()
            logging.info("-" * terminal_width)

            # Stage 2: Data Preprocessing
            logging.info("Stage 2: Data Preprocessing")
            self.start_data_preprocessing()
            logging.info("-" * terminal_width)

            # Stage 3: Feature Engineering
            logging.info("Stage 3: Feature Engineering")
            self.start_feature_engineering()
            logging.info("-" * terminal_width)

            # Stage 4: Model Training
            logging.info("Stage 4: Model Training")
            self.start_model_training()
            logging.info("-" * terminal_width)

            # Stage 5: Model Evaluation
            logging.info("Stage 5: Model Evaluation")
            self.start_model_evaluation()
            logging.info("-" * terminal_width)

            # Stage 6: Model Registration
            logging.info("Stage 6: Model Registration")
            self.start_model_registration()
            logging.info("-" * terminal_width)

            logging.info("Training pipeline completed.")
            logging.info("=" * terminal_width)

        except Exception as e:
            logging.info("=" * terminal_width)
            logging.info("Training pipeline failed!")
            logging.info("=" * terminal_width)
            raise MyException(e, sys) from e


__all__ = ["TrainPipeline"]
