"""Data transformation step: clean the data and build the features.

The preprocessing is done by `CustomImputer` (missing values, outliers,
encoding and new features), wrapped in a scikit-learn `Pipeline`.
"""

import sys
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.exception import CustomException
from src.logger import logging

from src.utils import save_object
from src.components.custom_imputer import CustomImputer


@dataclass
class DataTransformationConfig:
    """Output location for the transformation step.

    Attributes:
        preprocessor_obj_file_path: Where the fitted preprocessing pipeline
            is saved, so it can be reused later.
    """

    preprocessor_obj_file_path = os.path.join('artifacts', "preprocessor.pkl")


class DataTransformation:
    """Prepares the train and test data for model training."""

    def __init__(self):
        """Create the component with its default configuration."""
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_obj(self):
        """Build the preprocessing pipeline.

        Returns:
            A scikit-learn `Pipeline` with one step, `CustomImputer`.
            The pipeline is new and not fitted yet.

        Raises:
            CustomException: If the pipeline cannot be created.
        """
        #This function is responsible for data transformation
        try:
            data_pipeline = Pipeline([
                ('custom_imputer', CustomImputer()),
            ])

            return data_pipeline
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):
        """Fit the preprocessing on the train data and apply it to train and test.

        The pipeline learns its values (medians, outlier limits, category
        codes) from the training data only. The same values are then used
        to transform the test data. The fitted pipeline is saved to disk.

        Args:
            train_path: Path to the training CSV file.
            test_path: Path to the test CSV file.

        Returns:
            A tuple of three items:
                - the processed training data (DataFrame),
                - the processed test data (DataFrame),
                - the path of the saved preprocessing file.

        Raises:
            CustomException: If a file cannot be read or a step fails.
        """
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Read train and test data completed")

            logging.info("Obtaining preprocessing object")

            preprocessing_obj = self.get_data_transformer_obj()

            target_column_name = "Listening_Time_minutes"


            logging.info(f"Applying preprocessing object on train and test dataframe")

            input_feature_train = preprocessing_obj.fit_transform(train_df)
            input_feature_test = preprocessing_obj.transform(test_df)

            logging.info(f"Saved preprocessing object")

            save_object(
                file_path = self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            return (
                input_feature_train,
                input_feature_test,
                self.data_transformation_config.preprocessor_obj_file_path
            )
        except Exception as e:
            raise CustomException(e, sys)
