# Ford Car Price Prediction — Improved Version

A clean, end-to-end machine learning project that predicts the price of a Ford car from its characteristics (model, year, transmission, mileage, fuel type, tax, mpg, and engine size).

This README documents the notebook `Ford_Car_Price_Prediction_Improved.ipynb`. The notebook is a separate, improved version of an earlier workflow; the original notebook is left unchanged.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Original Baseline Results](#original-baseline-results)
4. [What Was Improved](#what-was-improved)
5. [Project Structure](#project-structure)
6. [Requirements](#requirements)
7. [How to Run](#how-to-run)
8. [Notebook Walkthrough](#notebook-walkthrough)
9. [Modeling Approach](#modeling-approach)
10. [Evaluation Metrics](#evaluation-metrics)
11. [Saving and Reusing the Model](#saving-and-reusing-the-model)
12. [Predicting a New Car Price](#predicting-a-new-car-price)
13. [Important Notes and Limitations](#important-notes-and-limitations)
14. [Suggested Next Steps](#suggested-next-steps)

---

## Project Overview

**Goal:** Estimate a Ford car's price from its characteristics using supervised regression.

**Type:** Supervised regression (target = `price`).

**Approach:**
- Load and inspect the real dataset.
- Check data quality without making unsupported assumptions.
- Explore relationships with visualizations.
- Split training and test data **before** fitting preprocessing steps.
- Build a preprocessing + model pipeline (scikit-learn `Pipeline`).
- Evaluate with R², MAE, MSE, and RMSE.
- Compare several regression algorithms.
- Cross-validate and optionally tune a model.
- Save the complete trained pipeline and predict a new car price.

---

## Dataset

The project uses the Ford car price dataset with the following columns:

| Column | Description |
|---|---|
| `model` | Car model (categorical) |
| `year` | Model year |
| `price` | **Target** — car price |
| `transmission` | Transmission type (categorical) |
| `mileage` | Mileage |
| `fuelType` | Fuel type (categorical) |
| `tax` | Road tax |
| `mpg` | Miles per gallon |
| `engineSize` | Engine size in litres |

**Columns used as features (X):** `model`, `year`, `transmission`, `mileage`, `fuelType`, `tax`, `mpg`, `engineSize`.

**Target (y):** `price`.

The original notebook loaded the file from the Kaggle path:

```
/kaggle/input/ford-car-price-prediction/ford.csv
```

If you run the notebook outside Kaggle, change `DATA_PATH` in the "Load the Ford dataset" cell to point to your local `ford.csv`.

---

## Original Baseline Results

The original notebook reported these results (preserved for comparison):

| Original approach | R² score | Adjusted R² |
|---|---:|---:|
| One-Hot Encoding + Linear Regression | 0.83966 (83.97%) | 0.83874 (83.87%) |
| Label Encoding + Linear Regression | 0.73102 (73.10%) | Not calculated |

The original test set contained **5,929 rows**.

These values are **historical baseline results**, not the final performance of the improved notebook. The improved workflow produces new results when run on the dataset, and they may differ — the aim is a more reliable evaluation process, not a forced higher score.

### Why the original results should be treated with caution

- `X_one_encode.astype(int)` cast **every** column to integers, which can truncate decimals such as `mpg = 57.7` → `57` and `engineSize = 1.5` → `1`.
- `StandardScaler` was fitted **before** the train/test split, letting test-set information influence preprocessing (data leakage).
- Label Encoding assigns numbers to unordered categories (model, transmission, fuel type); Linear Regression may interpret those numbers as meaningful order.
- The original workflow reported R² but did not calculate MAE or MSE, even though they were imported.
- Values such as year `2060` and engine size `0` deserve investigation, but should not be changed or deleted automatically without understanding their meaning.

---

## What Was Improved

| Area | Original notebook | Improved notebook |
|---|---|---|
| Data inspection | Basic inspection | Inspection plus duplicate and suspicious-value checks |
| Category text | Leading/trailing spaces not normalized | Strips category whitespace |
| One-Hot conversion | Cast entire feature table to `int` | Encoder preserves numeric decimal values |
| Data split | Scaling before split | Split before preprocessing |
| Preprocessing | Separate manual steps | Reusable scikit-learn Pipelines |
| Missing values | Checked, not handled | Median/mode imputers included |
| Unknown categories | Not handled | `handle_unknown="ignore"` |
| Evaluation | Mainly R² | R², MAE, MSE, RMSE |
| Model selection | Linear Regression only | Several regression models compared |
| Validation | One holdout split | 5-fold cross-validation on training data |
| Tuning | Not included | Optional GridSearchCV |
| Deployment readiness | No saved model | Saves full preprocessing + model pipeline |

---

## Project Structure

```
.
├── Ford_Car_Price_Prediction_Improved.ipynb   # Main notebook
├── ford.csv                                   # Dataset (not included; download separately)
├── ford_car_price_model.joblib                # Saved pipeline (created when you run Section 15)
└── README.md                                  # This file
```

The saved model file `ford_car_price_model.joblib` is produced when you run the "Save the complete model pipeline" cell.

---

## Requirements

- Python 3
- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `joblib`

Install the dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib
```

The notebook was developed for a Python 3 Jupyter kernel (e.g., Kaggle or a local Jupyter environment).

---

## How to Run

### Option 1 — Kaggle

1. Upload `Ford_Car_Price_Prediction_Improved.ipynb` to Kaggle.
2. Attach the Ford car price dataset so the file is available at `/kaggle/input/ford-car-price-prediction/ford.csv`.
3. Run all cells in order.

### Option 2 — Local machine

1. Download `ford.csv` and place it in the same folder as the notebook.
2. In the "Load the Ford dataset" cell, change:

```python
DATA_PATH = "/kaggle/input/ford-car-price-prediction/ford.csv"
```

to:

```python
DATA_PATH = "ford.csv"
```

3. Launch Jupyter and run all cells in order:

```bash
jupyter notebook Ford_Car_Price_Prediction_Improved.ipynb
```

The notebook raises a clear `FileNotFoundError` with instructions if the dataset path is not found.

---

## Notebook Walkthrough

The notebook is organized into numbered sections:

| Section | Contents |
|---|---|
| 0 | Original notebook results preserved for comparison |
| 1 | Import libraries |
| 2 | Load the Ford dataset |
| 3 | Understand the dataset (shape, types, summary statistics, missing values, duplicates) |
| 4 | Basic data-quality investigation (suspicious values, category whitespace cleaning) |
| 5 | Exploratory Data Analysis (price distribution, correlation heatmap, price vs. year / mileage / engine size / transmission / fuel type / model) |
| 6 | Separate input features (X) and target (y) |
| 7 | Split the data **before** preprocessing (33% test, `random_state=42`) |
| 8 | Build preprocessing pipelines (numeric: median impute + standardize; categorical: mode impute + One-Hot) |
| 9 | Train the improved Linear Regression pipeline |
| 10 | Evaluate Linear Regression (R², MAE, MSE, RMSE; actual vs. predicted; residual analysis) |
| 11 | Compare different regression algorithms |
| 12 | Cross-validation on the training data (5-fold) |
| 13 | Optional: tune Random Forest hyperparameters with GridSearchCV |
| 14 | Final evaluation of the tuned model on the held-out test set |
| 15 | Save the complete model pipeline |
| 16 | Predict the price of a new car |
| 17 | Summary of improvements |
| 18 | Important project notes |
| 19 | Suggested next project extension |

---

## Modeling Approach

### Preprocessing

**Numeric columns:** `year`, `mileage`, `tax`, `mpg`, `engineSize`
- Fill missing values with the median (learned from training data).
- Standardize to comparable scales (for Linear Regression).

**Categorical columns:** `model`, `transmission`, `fuelType`
- Fill missing values with the most frequent category.
- One-Hot Encoding with `handle_unknown="ignore"` so prediction still works if a new category appears later.

All preprocessing is wrapped in scikit-learn `Pipeline` and `ColumnTransformer` objects, so steps are fitted **only on training data** and reused consistently for test data and future predictions.

### Algorithms compared

- **Linear Regression** — baseline
- **Decision Tree Regressor**
- **Random Forest Regressor** (`n_estimators=200`)
- **Gradient Boosting Regressor**

Tree models do not require numeric standardization, so they use a lighter numeric pipeline (imputation only), while still One-Hot Encoding categorical variables.

### Validation and tuning

- **5-fold cross-validation** on the training set (`KFold(n_splits=5, shuffle=True, random_state=42)`), reporting the five R² scores, their mean, and standard deviation.
- **Optional GridSearchCV** for Random Forest, tuning `n_estimators`, `max_depth`, and `min_samples_split`, scored by negative RMSE on the training set only.
- The final tuned model is evaluated **once** on the held-out test set.

---

## Evaluation Metrics

| Metric | Meaning |
|---|---|
| **R²** | How much variation in the target is explained by the model. Can be negative. Not classification accuracy. |
| **MAE** | Average absolute prediction error, in the same units as the target. |
| **MSE** | Average squared error; large errors receive a stronger penalty. |
| **RMSE** | Square root of MSE, in the same units as the target. |

Lower MAE/RMSE is generally better; higher R² is generally better.

> **Terminology note:** R² should be described as an "R² score" or "variance explained," not as "accuracy."

The notebook also includes:
- A side-by-side table of **actual vs. predicted** prices with absolute errors.
- An **actual vs. predicted scatter plot** with an ideal diagonal reference line.
- A **residual plot** (actual − predicted vs. predicted) to check for patterns.

---

## Saving and Reusing the Model

Section 15 saves the **entire pipeline** (preprocessing + estimator), not just the estimator, so future records receive the exact same imputation, encoding, and scaling steps as the training data:

```python
MODEL_PATH = "ford_car_price_model.joblib"
joblib.dump(best_tuned_model, MODEL_PATH)
```

The saved file can be loaded in another Python program or connected to an API.

---

## Predicting a New Car Price

Section 16 loads the saved pipeline and predicts a price for a one-row DataFrame. The new input must use the same feature names as the original dataset, excluding `price`.

Example input used in the notebook (illustrative only):

```python
new_car = pd.DataFrame([{
    "model": "Fiesta",
    "year": 2018,
    "transmission": "Manual",
    "mileage": 25000,
    "fuelType": "Petrol",
    "tax": 145,
    "mpg": 55.0,
    "engineSize": 1.0
}])

loaded_model = joblib.load(MODEL_PATH)
predicted_price = loaded_model.predict(new_car)[0]
print(f"Estimated car price: {predicted_price:,.2f}")
```

> The sample is only an example input. It is not a claim about the car's actual market value. Replace `tax` and `mpg` (and other fields) with verified values for a real record.

---

## Important Notes and Limitations

1. **Do not automatically delete year 2060 or engine size 0.** Confirm their meaning from the dataset source before deciding how to handle them.
2. **Original scores are historical reference values.** The improved notebook produces new results when run on the dataset.
3. **Do not describe R² as "accuracy."** Say "R² score" or "variance explained."
4. **The example new-car prediction uses sample feature values.** Replace them with a real record to estimate its price.
5. **For real deployment:** validate inputs, define the supported categories and ranges, and monitor prediction errors over time.
6. **Test-set discipline:** avoid repeatedly tuning model choices against the test set. Use cross-validation on the training data for model selection and reserve the test set for final reporting.

---

## Suggested Next Steps

Once the notebook works end-to-end, you can:

- Expose the saved pipeline through a small **FastAPI** backend.
- Build a **form-based frontend** that collects car details.
- Have the API load `ford_car_price_model.joblib`, validate incoming car details, and return the predicted price.
- Add input validation for supported categories and value ranges.
- Monitor prediction errors over time in production.

---
