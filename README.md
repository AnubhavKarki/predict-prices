# Bulldozer Price Prediction

Predicting bulldozer sale prices using machine learning on the Kaggle Blue Book for Bulldozers dataset.

## Overview

This project implements a complete machine learning pipeline to predict bulldozer auction prices using Random Forest regression. The solution follows a structured approach:

1. **Data preprocessing** - Handle dates, missing values, and categorical encoding
2. **Feature engineering** - Extract datetime features and track missing data
3. **Model training** - Time-based train/validation split with hyperparameter tuning
4. **Evaluation** - RMSLE metric matching the Kaggle competition
5. **Prediction** - Generate submission file for test data

## Dataset

[Kaggle Blue Book for Bulldozers](https://www.kaggle.com/competitions/bluebook-for-bulldozers/data) competition dataset:

```
data/
├── bluebook-for-bulldozers/
│   ├── TrainAndValid.csv    # Training + validation data (956,691 rows)
│   ├── Test.csv             # Test data for predictions (12,665 rows)
│   ├── bulldozer_processed.csv  # Preprocessed training data
│   └── test_results.csv     # Model predictions for submission
```

## Project Structure

```
predict-prices/
├── data/                    # Raw and processed datasets
├── model/                   # Saved models (not implemented in notebooks)
├── venv310/                 # Python 3.10 virtual environment
├── 1.processData.ipynb      # Data loading, datetime parsing, initial preprocessing
├── 2.pricePrediction.ipynb  # Missing value imputation, first model baseline
└── 3.dataLeakageFix.ipynb   # Production pipeline with data leakage prevention
```

## Notebooks Workflow

### 1. Data Processing (`1.processData.ipynb`)

- Load `TrainAndValid.csv`
- Parse `saledate` column to datetime
- Sort data chronologically by sale date
- Extract datetime features: `saleYear`, `saleMonth`, `saleDay`, `saleDayOfWeek`, `saleDayOfYear`
- Convert string columns to ordered categories
- Export preprocessed data as `bulldozer_processed.csv`

### 2. Baseline Model (`2.pricePrediction.ipynb`)

- Load preprocessed data
- Impute missing numeric values with median
- Convert categorical columns to numeric codes
- Time-based split: train (<=2011), validation (>2011)
- Train baseline `RandomForestRegressor`

### 3. Production Pipeline (`3.dataLeakageFix.ipynb`)

**Key improvements to prevent data leakage:**

- Split data **before** any preprocessing
- Fill missing values using **training set statistics only**
- Map test/validation categories using **training set categories only**
- Implement `preprocess_data()` function for consistent transformations
- Hyperparameter tuning with `RandomizedSearchCV`
- Feature importance visualization
- Generate Kaggle submission file

**Final model RMSLE scores:**
```
Training RMSLE: 0.145
Validation RMSLE: 0.141
```

## Key Techniques

### Time-Based Splitting
```
Training: saleYear <= 2011
Validation: saleYear > 2011
```
Prevents future data from leaking into training.

### Missing Value Handling
```python
# Numeric: Fill with training set median, track with _is_missing
# Categorical: Map to training categories, unseen get code 0
```

### Evaluation Metric
RMSLE (Root Mean Squared Log Error) - matches Kaggle competition:
```python
def rmsle(y_true, y_preds):
    return np.sqrt(mean_squared_log_error(y_true, y_preds))
```

## Setup Instructions

1. **Activate virtual environment:**
   ```bash
   source venv310/bin/activate  # Linux/Mac
   # or
   venv310\Scripts\activate     # Windows
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download dataset:**
   Place `TrainAndValid.csv` and `Test.csv` in `data/bluebook-for-bulldozers/`

4. **Run notebooks sequentially:**
   ```bash
   jupyter notebook 1.processData.ipynb
   jupyter notebook 2.pricePrediction.ipynb  
   jupyter notebook 3.dataLeakageFix.ipynb
   ```

## Results

- **Submission file:** `data/bluebook-for-bulldozers/test_results.csv`
- **Format:** `SalesID`, `SalePrice` columns
- Ready for direct Kaggle submission

## Model Performance

| Split | RMSLE Score |
|-------|-------------|
| Training | 0.145 |
| Validation | 0.141 |

## Next Steps

1. Train on full dataset (remove validation split)
2. Experiment with XGBoost/LightGBM
3. Add feature selection based on importance plot
4. Implement cross-validation with time series splits
5. Save trained model to `model/` directory

## Dependencies

```
pandas
numpy
scikit-learn
matplotlib
seaborn
jupyter
```

## License

MIT License - see [LICENSE](LICENSE) file.