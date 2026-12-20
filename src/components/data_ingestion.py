"""Data ingestion step: the entry point of the training pipeline.

Running this module as a script executes the whole pipeline:
ingestion -> transformation -> model training.

Usage:
    python -m src.components.data_ingestion
"""

import os
import sys
from src.exception import CustomException
from src.logger import logging
import pandas as pd
from dataclasses import dataclass

from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.components.model_trainer import ModelTrainer


@dataclass
class DataIngestionConfig:
    """Output locations for the ingested data.

    Attributes:
        train_data_path: Where the copy of the training CSV is saved.
        test_data_path: Where the copy of the test CSV is saved.
    """

    train_data_path: str=os.path.join('artifacts', "train.csv")
    test_data_path: str=os.path.join('artifacts', "test.csv")


class DataIngestion:
    """Loads the raw dataset and saves it into the `artifacts/` folder."""

    def __init__(self):
        """Create the ingestion component with its default configuration."""
        self.ingestion_config=DataIngestionConfig()

    def initiate_data_ingestion(self):
        """Read the raw train and test CSV files and copy them to `artifacts/`.

        The input files are expected in `notebook/data/` (`train.csv` and
        `test.csv`). The `artifacts/` folder is created if it does not exist.

        Returns:
            A tuple `(train_data_path, test_data_path)` with the paths of the
            saved CSV files.

        Raises:
            CustomException: If a file is missing or cannot be read or written.
        """
        logging.info("Entered the data ingestion method or component")
        try:
            test=pd.read_csv(os.path.join('notebook', 'data', 'test.csv'))
            train=pd.read_csv(os.path.join('notebook', 'data', 'train.csv'))
            logging.info('Read the dataset as dataframe')

            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True)
            os.makedirs(os.path.dirname(self.ingestion_config.test_data_path), exist_ok=True)

            test.to_csv(self.ingestion_config.test_data_path, index=False, header=True)
            train.to_csv(self.ingestion_config.train_data_path, index=False, header=True)

            logging.info("Ingestion of the data is completed")

            return(
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    # Run the full pipeline: ingest data, transform it, then train and predict.
    obj=DataIngestion()
    train_data, test_data = obj.initiate_data_ingestion()

    data_transformation = DataTransformation()
    train_arr, test_arr,_= data_transformation.initiate_data_transformation(train_data, test_data)

    modeltrainer=ModelTrainer()
    # Prints the validation RMSE; predictions are saved to artifacts/.
    print(modeltrainer.initiate_model_trainer(train_arr, test_arr))
