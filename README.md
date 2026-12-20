# Audio Engagement Challenge

Predict how many minutes a listener will stay with an audio episode (`Listening_Time_minutes`). The model uses episode details, popularity scores, ad load and release time.

This is a regression project with a full, reusable machine learning pipeline: data loading, cleaning, feature engineering, tuning, an ensemble of models, and saved predictions.

| | RMSE (lower is better) |
|---|---:|
| Validation set (20% of the training data) | **12.62** |
| Test set | **12.58** |

The test error is close to the validation error, so the model is not overfitted.

**Authors:** [Hanna-hk](https://github.com/Hanna-hk) and [KKuubaaaC](https://github.com/KKuubaaaC)

## Contents

- [Dataset](#dataset)
- [What the pipeline does](#what-the-pipeline-does)
- [Model and results](#model-and-results)
- [Project structure](#project-structure)
- [How to run](#how-to-run)
- [Output files](#output-files)
- [Limitations and next steps](#limitations-and-next-steps)

## Dataset

The data comes from the Audio Engagement Challenge (a Kaggle-style competition).

| File | Rows | Content |
|---|---:|---|
| `train.csv` | 750,000 | Episodes with the target `Listening_Time_minutes` |
| `test.csv` | 250,000 | Episodes to predict |

Columns: `Podcast_Name`, `Episode_Title`, `Episode_Length_minutes`, `Genre`, `Host_Popularity_percentage`, `Publication_Day`, `Publication_Time`, `Guest_Popularity_percentage`, `Number_of_Ads`, `Episode_Sentiment`.

The data files are not stored in this repository because they are large. Download them and put `train.csv` and `test.csv` into `notebook/data/`.

## What the pipeline does

```text
notebook/data/{train,test}.csv
            │
            ▼
1. Data ingestion        data_ingestion.py
            │  reads the CSV files and copies them to artifacts/
            ▼
2. Data transformation   data_transformation.py + custom_imputer.py
            │  fills missing values, clips outliers, encodes text, adds new features
            │  saves the fitted pipeline to artifacts/preprocessor.pkl
            ▼
3. Model training        model_trainer.py + utils.py
            │  tunes a Random Forest (RandomizedSearchCV, 8 trials, 3-fold CV)
            │  checks the error on a validation split (80/20)
            ▼
4. Prediction
               trains 30 Random Forests on all training data (different seeds),
               averages their predictions and saves them to artifacts/sample_submission.csv
```

### Data cleaning and features

The custom scikit-learn transformer `CustomImputer` does the following:

- **Missing values.** `Number_of_Ads` uses the median. `Guest_Popularity_percentage` is filled with `0` (no guest). Other numeric columns use the median.
- **Outliers.** Popularity values are clipped to the range 0 to 100. `Episode_Length_minutes` and `Number_of_Ads` are capped at mean ± 3 standard deviations. `Number_of_Ads` is rounded.
- **Episode number.** A regular expression extracts the number from `Episode_Title` (for example, "Episode 98" becomes 98).
- **Encoding.** `LabelEncoder` converts `Episode_Sentiment`, `Publication_Day`, `Publication_Time`, `Podcast_Name` and `Genre` to numbers. Values not seen during training become `-1`.
- **New features.** `Ads_per_Popularity`, `Length_Ads_Ratio` and `Length_Popularity_Interaction`.

## Model and results

In `notebook/Model.ipynb` we compared four models. Each one was tuned with randomized search.

| Model | RMSE (notebook comparison) |
|---|---:|
| **Random Forest** | **12.67** |
| XGBoost | 12.94 |
| LightGBM | 13.03 |
| CatBoost | 13.03 |

Random Forest won, so the final pipeline uses it. Its best settings were found by `RandomizedSearchCV` and are then reused for all models of the ensemble.

**Ensemble.** The final prediction is the average of 30 Random Forests that share the same settings but use different random seeds (0 to 29). Averaging reduces the variance of a single forest. The final pipeline reaches a validation RMSE of **12.62** and a test RMSE of **12.58**.

The numbers in the notebook table come from the notebook's own split and tuning run, so they differ slightly from the final pipeline numbers.

The notebook `notebook/EDA.ipynb` has the exploratory analysis: statistics, missing values, outliers, correlations and charts.

## Project structure

```text
Audio_Engagement_Challenge/
├── notebook/
│   ├── data/                      # train.csv and test.csv go here (not in git)
│   ├── EDA.ipynb                  # Exploratory data analysis
│   └── Model.ipynb                # Comparison and tuning of four models
├── src/
│   ├── components/
│   │   ├── custom_imputer.py      # Custom scikit-learn transformer
│   │   ├── data_ingestion.py      # Entry point of the pipeline
│   │   ├── data_transformation.py # Builds and saves the preprocessing pipeline
│   │   └── model_trainer.py       # Tuning, ensemble training, predictions
│   ├── exception.py               # CustomException with file and line details
│   ├── logger.py                  # Timestamped log files in logs/
│   └── utils.py                   # Helper functions (tuning, saving and loading)
├── requirements.txt
└── setup.py
```

## How to run

### 1. Get the code

```bash
git clone https://github.com/Hanna-hk/Audio_Engagement_Challenge.git
cd Audio_Engagement_Challenge
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
pip install dill
```

For the notebook `Model.ipynb` you also need:

```bash
pip install lightgbm xgboost catboost
```

### 4. Add the data

Put `train.csv` and `test.csv` into `notebook/data/`.

### 5. Run the pipeline

```bash
python -m src.components.data_ingestion
```

This runs all four steps, prints the validation RMSE, and saves the predictions. Training 30 forests on 750,000 rows takes a while.

> **Windows paths.** The ingestion code currently reads files with Windows-style paths (`notebook\data\train.csv`). On Linux or macOS, change them to `notebook/data/train.csv` in `data_ingestion.py`, or use `os.path.join`.

## Output files

After a run, the folder `artifacts/` contains:

| File | Content |
|---|---|
| `train.csv`, `test.csv` | Copies of the input data |
| `preprocessor.pkl` | The fitted preprocessing pipeline |
| `configs/base_config.joblib` | The best Random Forest settings |
| `configs/model_0..29.joblib` | The seed and settings of each ensemble member |
| `sample_submission.csv` | Predictions for the test set |

Logs with time stamps are written to `logs/`.

## Limitations and next steps

- Only Random Forest is used in the final pipeline. A blend of Random Forest and gradient boosting models could lower the error.
- Label encoding is simple. Target encoding or native categorical support (CatBoost, LightGBM) may work better for `Podcast_Name`.
- There are no automated tests yet. Unit tests for `CustomImputer` and the data checks would be a good addition.
- The ensemble saves only seeds and settings, not trained models, so the forests are trained again on every run. Saving trained models would make prediction faster, at the cost of large files.
