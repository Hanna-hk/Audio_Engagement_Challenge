"""Custom scikit-learn transformer that prepares the podcast data for modeling.

It fills missing values, limits outliers, extracts the episode number,
encodes text columns and adds three new features.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from src.logger import logging


class CustomImputer(BaseEstimator, TransformerMixin):
    """Clean the data and build the features.

    Call `fit` on the training data first. It learns the values that are
    needed later (medians, outlier limits, category codes). Then `transform`
    applies them to any data, so train and test are processed in the same way.

    Attributes:
        imputer: `SimpleImputer` (median) fitted on the numeric columns.
        label_encoders: Fitted `LabelEncoder` for each text column.
        outlier_bounds_: Allowed (lower, upper) range for the columns
            `Episode_Length_minutes` and `Number_of_Ads`.
    """

    def __init__(self):
        """Create an empty transformer. The values are learned later in `fit`."""
        self.imputer = None
        self.label_encoders = {}
        self.outlier_bounds_ = {}
        
    def fit(self, X, y=None):        
        """Learn the values needed for the transformation from the training data.

        It learns three things:
            1. The median of each numeric column (for missing values).
            2. A numeric code for each category of the text columns.
            3. The outlier limits for `Episode_Length_minutes` and
               `Number_of_Ads`: mean minus 3 standard deviations and
               mean plus 3 standard deviations.

        Args:
            X: Training data (DataFrame).
            y: Not used. It is here only to follow the scikit-learn interface.

        Returns:
            The fitted transformer (`self`).
        """
        num_columns = ['Episode_Length_minutes', 'Host_Popularity_percentage', 
                      'Guest_Popularity_percentage', 'Number_of_Ads']
        self.imputer = SimpleImputer(strategy='median')
        self.imputer.fit(X[num_columns])
        
        ordinal_columns = ['Episode_Sentiment', 'Publication_Day', 'Publication_Time', 
                          'Podcast_Name', 'Genre']
        
        for col in ordinal_columns:
            if col in X.columns:
                le = LabelEncoder()
                le.fit(X[col])
                self.label_encoders[col] = le
                logging.info(f"Fitted LabelEncoder for {col}")
        
        outlier_cols = ['Episode_Length_minutes', 'Number_of_Ads']
        for col in outlier_cols:
            if col in X.columns:
                data_std = np.std(X[col])
                data_mean = np.mean(X[col])
                anomaly_cut_off = data_std * 3
                lower_limit = round(data_mean - anomaly_cut_off, 2)
                upper_limit = round(data_mean + anomaly_cut_off, 2)
                self.outlier_bounds_[col] = (lower_limit, upper_limit)
        
        logging.info("CustomImputer fitting completed")
        return self
    
    def transform(self, X):
        """Apply all preprocessing steps and return a new DataFrame.

        The steps run in this order: fill missing values, clip percentages
        to 0-100, clip numeric outliers, extract the episode number, encode
        the text columns, create new features. The input is not changed.

        Args:
            X: Data to process (DataFrame).

        Returns:
            The processed DataFrame.
        """
        logging.info("Transforming data...")
        X_copy = X.copy()
        
        X_copy = self._handle_missing_values(X_copy)
        
        X_copy = self._handle_percentage_outliers(X_copy)
        
        X_copy = self._handle_numeric_outliers(X_copy)
        
        X_copy = self._extract_episode_number(X_copy)
        
        X_copy = self._encode_categorical(X_copy)
        
        X_copy = self._create_features(X_copy)
        
        logging.info(f"Transformation completed. New shape: {X_copy.shape}")
        return X_copy
    
    def fit_transform(self, X, y=None):
        """Run `fit` and then `transform` on the same data.

        Args:
            X: Training data (DataFrame).
            y: Not used.

        Returns:
            The processed DataFrame.
        """
        return self.fit(X, y).transform(X)
    
    def _handle_missing_values(self, X):
        """Fill the missing values in the numeric columns.

        - `Guest_Popularity_percentage`: filled with 0 (an episode without a guest).
        - Any value that is still missing in the four numeric columns
          (including `Number_of_Ads`) is filled with the median learned in
          `fit`, so train and test use the same values.
        """
        X_copy = X.copy()
        
        if 'Guest_Popularity_percentage' in X_copy.columns:
            X_copy['Guest_Popularity_percentage'] = X_copy['Guest_Popularity_percentage'].fillna(0)
        
        num_columns = ['Episode_Length_minutes', 'Host_Popularity_percentage', 
                      'Guest_Popularity_percentage', 'Number_of_Ads']
        
        if self.imputer is not None:
            existing_num_cols = [col for col in num_columns if col in X_copy.columns]
            if existing_num_cols:
                X_copy[existing_num_cols] = self.imputer.transform(X_copy[existing_num_cols])
        
        return X_copy
    
    def _handle_percentage_outliers(self, X):
        """Limit the popularity columns to the range 0 to 100."""
        X_copy = X.copy()
        percentage_cols = ['Guest_Popularity_percentage', 'Host_Popularity_percentage']
        
        for col in percentage_cols:
            if col in X_copy.columns:
                X_copy[col] = np.clip(X_copy[col], 0, 100)
        
        return X_copy
    
    def _handle_numeric_outliers(self, X):
        """Clip `Episode_Length_minutes` and `Number_of_Ads` to the limits learned in `fit`.

        `Number_of_Ads` is also rounded to a whole number.
        """
        X_copy = X.copy()
        
        for col, (lower_limit, upper_limit) in self.outlier_bounds_.items():
            if col in X_copy.columns:
                X_copy[col] = np.clip(X_copy[col], lower_limit, upper_limit)
                
                if col == 'Number_of_Ads':
                    X_copy[col] = X_copy[col].round(0)
        
        return X_copy
    
    def _extract_episode_number(self, X):
        """Replace `Episode_Title` with the number inside it ("Episode 98" becomes 98).

        If the title has no number (or is missing), the value becomes 0.
        """
        X_copy = X.copy()
        
        if 'Episode_Title' in X_copy.columns:
            X_copy['Episode_Title'] = (X_copy['Episode_Title'].str.extract(r'(\d+)', expand=False)
                                       .astype(float).fillna(0).astype(int))
        
        return X_copy
    
    def _encode_categorical(self, X):
        """Turn the text columns into numbers and remove the original columns.

        Each text column is replaced by a new column with the suffix
        `_Encoded`. A category that was not seen in `fit` gets the code -1
        (other rows keep their normal codes) and a warning is logged.
        """
        X_copy = X.copy()
        ordinal_columns = ['Episode_Sentiment', 'Publication_Day', 'Publication_Time', 
                          'Podcast_Name', 'Genre']
        
        for col in ordinal_columns:
            if col in X_copy.columns and col in self.label_encoders:
                classes = self.label_encoders[col].classes_
                mapping = {category: code for code, category in enumerate(classes)}
                encoded = X_copy[col].map(mapping)
                n_unseen = int(encoded.isna().sum())
                if n_unseen:
                    logging.warning(f"{n_unseen} unseen values in {col} were set to -1")
                X_copy[f'{col}_Encoded'] = encoded.fillna(-1).astype(int)
        
        columns_to_drop = [col for col in ordinal_columns if col in X_copy.columns]
        X_copy = X_copy.drop(columns=columns_to_drop, errors='ignore')
        
        return X_copy
    
    def _create_features(self, X):
        """Add three new features.

        - `Ads_per_Popularity`: ads divided by host popularity.
        - `Length_Ads_Ratio`: episode length divided by (ads + 1).
        - `Length_Popularity_Interaction`: episode length multiplied by the
          sum of host and guest popularity.
        """
        X_copy = X.copy()
        
        # Ads_per_Popularity
        if all(col in X_copy.columns for col in ['Number_of_Ads', 'Host_Popularity_percentage']):
            X_copy['Ads_per_Popularity'] = (X_copy['Number_of_Ads'] / 
                                          (X_copy['Host_Popularity_percentage'] + 0.1))
        
        # Length_Ads_Ratio
        if all(col in X_copy.columns for col in ['Episode_Length_minutes', 'Number_of_Ads']):
            X_copy['Length_Ads_Ratio'] = (X_copy['Episode_Length_minutes'] / 
                                        (X_copy['Number_of_Ads'] + 1))
        
        # Length_Popularity_Interaction
        if all(col in X_copy.columns for col in ['Episode_Length_minutes', 
                                               'Host_Popularity_percentage', 
                                               'Guest_Popularity_percentage']):
            X_copy['Length_Popularity_Interaction'] = (
                X_copy['Episode_Length_minutes'] * 
                (X_copy['Host_Popularity_percentage'] + X_copy['Guest_Popularity_percentage'])
            )
        
        return X_copy
