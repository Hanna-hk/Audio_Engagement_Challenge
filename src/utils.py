"""Helper functions: save and load objects, and tune the Random Forest."""

import os
import sys
import dill

from src.exception import CustomException
from sklearn.ensemble import RandomForestRegressor

from src.exception import CustomException
from src.logger import logging

from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint

def save_object(file_path, obj):
    """Save a Python object to a file.

    The folder is created if it does not exist. The object is written with
    `dill`, which can store more kinds of objects than the standard `pickle`
    (for example a fitted scikit-learn pipeline with custom classes).

    Args:
        file_path: Where to save the file, for example `artifacts/preprocessor.pkl`.
        obj: The object to save.

    Raises:
        CustomException: If the file cannot be written.
    """
    try:
        dir_path=os.path.dirname(file_path)

        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e, sys)


def evaluate_best(X_tr, y_tr):
    """Find good settings for a Random Forest with a random search.

    It tries 8 random combinations of `n_estimators` (50-199), `max_depth`
    (10, 15 or no limit), `min_samples_split` (2-9) and `max_features`
    ("sqrt" or "log2"). Each combination is checked with 3-fold
    cross-validation and scored with the default regression score (R squared).

    Args:
        X_tr: Training features.
        y_tr: Training target.

    Returns:
        A dictionary with the best settings, ready to pass to
        `RandomForestRegressor(**params)`.
    """
    logging.info("Starting evaluation of the best parameters")
    param_dist = {
        'n_estimators': randint(50, 200),
        'max_depth': [10, 15, None],
        'min_samples_split': randint(2, 10),
        'max_features': ['sqrt', 'log2']
    }

    rf = RandomForestRegressor(random_state=42)
    random_search = RandomizedSearchCV(
        rf, param_dist, n_iter=8, cv=3,
        n_jobs=3, verbose=1, random_state=42,
        return_train_score=True
    )
    random_search.fit(X_tr, y_tr)
    best_rf_params = random_search.best_params_
    logging.info("Evaluated best params for model")
    return best_rf_params


def load_object(file_path):
    """Load a Python object that was saved with `save_object`.

    Only load files that you created yourself. Files made with `dill` (like
    `pickle`) can run code when they are loaded, so a file from an unknown
    source is not safe.

    Args:
        file_path: Path to the saved file.

    Returns:
        The loaded object.

    Raises:
        CustomException: If the file is missing or cannot be read.
    """
    try:
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)
        
    except Exception as e:
        raise CustomException(e, sys)
