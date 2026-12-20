"""Model training step: tune a Random Forest, build an ensemble, make predictions.

The final prediction is the average of 30 Random Forests. They share the same
settings (found by `evaluate_best`) and differ only in their random seed.
"""

import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib
import gc

from src.exception import CustomException
from src.logger import logging

from src.utils import evaluate_best
from sklearn.model_selection import train_test_split


@dataclass
class PredictionsConfig:
    """Output locations for the training step.

    Attributes:
        sample_submission_path: Where the test predictions are saved (CSV).
        config_dir: Folder for the saved model settings (`.joblib` files).
    """

    sample_submission_path: str=os.path.join('artifacts', "sample_submission.csv")
    config_dir: str = 'artifacts/configs'


class ModelTrainer:
    """Trains the Random Forest ensemble and saves the test predictions."""

    def __init__(self):
        """Create the trainer with its default configuration."""
        self.prediction_config=PredictionsConfig()

    def initiate_model_trainer(self, train, test):
        """Tune the model, measure the validation error and predict the test set.

        Steps:
            1. Find the best Random Forest settings with `evaluate_best`.
            2. Save these settings and 30 random seeds to `config_dir`.
            3. Check quality: train the ensemble on 80% of the training data
               and compute RMSE on the other 20%.
            4. Train the ensemble on all training data, predict the test set
               and save the predictions to a CSV file.

        Args:
            train: Processed training data (DataFrame). It must contain the
                columns `id` and `Listening_Time_minutes` (the target).
            test: Processed test data (DataFrame). It must contain the
                column `id`.

        Returns:
            The RMSE on the validation split (lower is better).

        Raises:
            CustomException: If any step fails.
        """
        try:
            logging.info("Splitting training and test input data")
            X_train = train.drop(['id', 'Listening_Time_minutes'], axis=1)
            y_train = train['Listening_Time_minutes']
            test_ids = test['id'].to_numpy()
            X_test = test.drop('id', axis=1)
            best_params = evaluate_best(X_train, y_train)
            # Creating one base config
            base_config = {
                'model_type': 'RandomForestRegressor',
                'base_params': best_params
            }
            
            # Saving config
            models_dir = self.prediction_config.config_dir
            n_models = 30
            os.makedirs(models_dir, exist_ok=True)
            joblib.dump(base_config, f'{models_dir}/base_config.joblib')
            
            # Saving only random_state for each model
            for i in range(n_models):
                model_info = {
                    'random_state': i,
                    'n_jobs': 3
                }
                
                filename = f'{models_dir}/model_{i}.joblib'
                joblib.dump(model_info, filename)
                
                logging.info(f"Model config {i+1} saved")
            
            logging.info(f"All {n_models} model configurations saved")
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42
            )
            final_prediction_val = self.model_prediction(X_tr, y_tr, X_val, models_dir)
            rmse = np.sqrt(mean_squared_error(y_val, final_prediction_val))
            
            prediction = self.model_prediction(X_train, y_train, X_test, models_dir)
            results = pd.DataFrame({
                    'id': test_ids,
                    'Listening_Time_minutes': prediction
            })

            results.to_csv(self.prediction_config.sample_submission_path, index=False, float_format='%.3f')
            logging.info(f"Predictions were saved in {self.prediction_config.sample_submission_path}")
            return rmse
        except Exception as e:
            raise CustomException(e, sys)
        
    def model_prediction(self, X_train, y_train, X_test, models_dir):
        """Train every forest of the ensemble and average their predictions.

        The settings are read from `models_dir`: `base_config.joblib` has the
        shared parameters and `model_<i>.joblib` has the seed of each forest.
        The forests are trained one by one and deleted right after predicting
        to save memory.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_test: Features to predict.
            models_dir: Folder with the saved model settings.

        Returns:
            A NumPy array with the mean prediction of all forests, one value
            per row of `X_test`.
        """
        predictions = []
        model_files = []
        logging.info("Reading model configs")
        for file in os.listdir(models_dir):
            if file.startswith('model_') and file.endswith('.joblib'):
                model_files.append(file)
            
        model_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
        base_config = joblib.load(f'{models_dir}/base_config.joblib')    

        for i, file in enumerate(model_files):
            model_info = joblib.load(f'{models_dir}/model_{i}.joblib')
                
            params = {**base_config['base_params'], 
                    'random_state': model_info['random_state'],
                    'n_jobs': model_info.get('n_jobs', 3)}
            forest = RandomForestRegressor(**params)
            forest.fit(X_train, y_train)
            pred = forest.predict(X_test)
            predictions.append(pred)
                
            logging.info(f"Model {i+1} trained and predicted")
                
            del forest, params
            gc.collect()
            
        final_prediction = np.mean(predictions, axis=0)
        return final_prediction
