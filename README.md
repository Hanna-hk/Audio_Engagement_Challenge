# Audio Engagement Challenge

Predict how long a listener stays engaged with an audio episode (`Listening_Time_minutes`) based on episode metadata, popularity scores, ad load, and release timing.

**Authors:** [@Hanna-hk](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FHanna-hk) · [@KKuubaaaC](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FKKuubaaaC)

---

## Features

- **Data Ingestion** — Loads raw training and test datasets from `notebook/data/` into `artifacts/`.
- **Custom Preprocessing Pipeline** — Scikit-learn `Pipeline` built with `CustomImputer` that handles:
  - Missing value imputation (`Number_of_Ads` via median, `Guest_Popularity_percentage` filled with `0`, median imputation for remaining numeric columns).
  - Outlier handling (clips popularity percentages to `[0, 100]`, caps `Episode_Length_minutes` and `Number_of_Ads` to `mean ± 3σ`, rounds `Number_of_Ads`).
  - Regex extraction of episode numbers from `Episode_Title`.
  - `LabelEncoder` encoding for `Episode_Sentiment`, `Publication_Day`, `Publication_Time`, `Podcast_Name`, and `Genre` (unseen labels mapped to `-1`).
  - Engineered interaction features: `Ads_per_Popularity`, `Length_Ads_Ratio`, and `Length_Popularity_Interaction`.
- **Hyperparameter Tuning & Ensembling** — Tunes a `RandomForestRegressor` with `RandomizedSearchCV`, trains a 30-model ensemble (`random_state` `0`–`29`), and evaluates validation RMSE.
- **Artifact Persistence** — Saves the preprocessor (`artifacts/preprocessor.pkl`), 30 model configs (`artifacts/configs/`), and final predictions (`artifacts/sample_submission.csv`).
- **Experimentation Notebooks** — Includes `EDA.ipynb` (statistics, outliers, correlation, visual analysis) and `Model.ipynb` (benchmarks across `RandomForestRegressor`, `LGBMRegressor`, `XGBRegressor`, and `CatBoostRegressor`).
- **Logging & Error Handling** — Timestamped `INFO` logs written to `logs/` and structured errors via `CustomException`.

---

## Process

```text
notebook/data/{train,test}.csv
            │
            ▼
   1. Data Ingestion (data_ingestion.py)
            │  copies CSVs → artifacts/
            ▼
   2. Data Transformation (data_transformation.py + custom_imputer.py)
            │  imputes, clips, encodes, engineers features
            │  saves pipeline → artifacts/preprocessor.pkl
            ▼
   3. Model Tuning & Training (model_trainer.py + utils.py)
            │  RandomizedSearchCV (n_iter=8, cv=3) on RandomForestRegressor
            │  saves base + 30 seed configs → artifacts/configs/
            │  evaluates 80/20 split ensemble RMSE
            ▼
   4. Inference & Output
               retrains 30-model ensemble on full training data
               writes predictions → artifacts/sample_submission.csv
```

---

## Project Structure

```text
Audio_Engagement_Challenge/
├── artifacts/
│   ├── configs/                  # base_config.joblib + model_0..29.joblib
│   ├── preprocessor.pkl          # Saved preprocessing pipeline
│   ├── sample_submission.csv     # Generated test predictions
│   └── {train,test}.csv
├── notebook/
│   ├── data/                     # Raw dataset & zip archive
│   ├── saved_models/             # Notebook-saved model configs
│   ├── EDA.ipynb                 # Exploratory data analysis
│   └── Model.ipynb               # Model comparison & tuning
├── src/
│   ├── components/
│   │   ├── custom_imputer.py     # Custom sklearn transformer
│   │   ├── data_ingestion.py     # Entry point
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
├── requirements.txt
└── setup.py
```

---

## Limitations

- **Windows-specific paths:** `src/components/data_ingestion.py` uses backslash paths (`notebook\data\train.csv`, `notebook\data\test.csv`), which will fail on Linux/macOS unless updated to `os.path.join` or forward slashes.
- **Missing dependencies in `requirements.txt`:** `dill` (used in `src/utils.py`) and `lightgbm`, `xgboost`, `catboost` (used in `notebook/Model.ipynb`) are not listed in `requirements.txt` and must be installed separately.
- **Production model scope:** While `Model.ipynb` benchmarks gradient boosting models (`LightGBM`, `XGBoost`, `CatBoost`), the automated `src/` pipeline only tunes and ensembles `RandomForestRegressor`.
- **Single-model tuning budget:** `RandomizedSearchCV` runs with `n_iter=8` and `cv=3` for speed, which may leave further RMSE improvements unexplored.
- **Hardcoded submission indexing:** Test prediction IDs start at `750000` and overwrite `artifacts/sample_submission.csv` directly rather than reading IDs from `test.csv` or writing to a separate output file.
- **Label encoding on nominal features:** `LabelEncoder` imposes an arbitrary numeric order on unordered categories like `Podcast_Name` and `Genre`.
- **No license file:** No `LICENSE` is currently defined in the repository.

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/Hanna-hk/Audio_Engagement_Challenge.git
cd Audio_Engagement_Challenge
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install dill
```

*(Optional, for running `notebook/Model.ipynb`)*:

```bash
pip install lightgbm xgboost catboost
```

### 4. Run the pipeline

```bash
python -m src.components.data_ingestion
```

This runs ingestion, transformation, hyperparameter tuning, and 30-model ensemble training, prints the validation RMSE, and writes predictions to `artifacts/sample_submission.csv`.
