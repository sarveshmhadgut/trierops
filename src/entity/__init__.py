"""
TrierOps entity dataclasses for configs and artifacts.
"""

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
    ModelPromotionConfig,
    ModelRegistrationConfig,
    ModelTrainingConfig,
    PredictionPipelineConfig,
)

__all__: list[str] = [
    "DataIngestionArtifacts",
    "DataIngestionConfig",
    "DataPreprocessingArtifacts",
    "DataPreprocessingConfig",
    "FeatureEngineeringArtifacts",
    "FeatureEngineeringConfig",
    "ModelEvaluationArtifacts",
    "ModelEvaluationConfig",
    "ModelPromotionConfig",
    "ModelRegistrationConfig",
    "ModelTrainingArtifacts",
    "ModelTrainingConfig",
    "PredictionPipelineConfig",
]
