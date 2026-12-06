# California House Price Prediction

A machine learning project that predicts median house values in California districts using scikit-learn. It covers the full workflow: data exploration, cleaning, a baseline model, a stronger model, hyperparameter tuning, and honest evaluation.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/house-price-prediction/blob/main/house_price_prediction.ipynb)

## Problem

Given information about a California district (income, house age, rooms, location, and so on), predict the **median house value**. This is a supervised **regression** problem.

## Dataset

- **Source:** California Housing dataset, built into scikit-learn (`fetch_california_housing`), based on 1990 US census data.
- **Size:** 20,640 rows, 8 features, 1 target.
- **Target:** `MedHouseVal`, in units of $100,000.

| Feature | Description |
|---|---|
| MedInc | Median income in the district |
| HouseAge | Median age of houses |
| AveRooms | Average rooms per household |
| AveBedrms | Average bedrooms per household |
| Population | Population of the district |
| AveOccup | Average occupants per household |
| Latitude / Longitude | Location of the district |

## Approach

1. **Exploratory data analysis:** checked missing values (none), distributions, outliers, and correlations.
2. **Cleaning:** the dataset caps house values at $500,000, so the 992 capped rows were removed (20,640 → 19,648 rows). Results therefore apply to the under-$500k market.
3. **Split:** 80% train (15,718 rows) and 20% test (3,930 rows).
4. **Baseline:** Linear Regression.
5. **Improved model:** Random Forest.
6. **Tuning:** `RandomizedSearchCV` with 3-fold cross-validation on the training set only. The test set was used once, at the end.

## Results

| Model | RMSE | R² |
|---|---|---|
| Linear Regression (baseline) | 0.643 | 0.569 |
| Random Forest (default) | 0.465 | 0.774 |
| **Tuned Random Forest** | **0.457** | **0.782** |

RMSE is in units of $100,000, so the final model is typically off by about **$45,700**.

**Best hyperparameters:** `n_estimators=300`, `min_samples_leaf=2`, `max_features=0.5`, `max_depth=None`.

Most of the improvement came from switching to a non-linear model (Linear Regression → Random Forest). Tuning added a small gain. The cross-validation RMSE (0.457) matched the test RMSE (0.457), which suggests the model is not overfitting.

## Key Findings

Feature importances from the default Random Forest:

| Feature | Importance |
|---|---|
| MedInc | 0.459 |
| AveOccup | 0.137 |
| Longitude | 0.122 |
| Latitude | 0.109 |
| AveRooms | 0.056 |
| HouseAge | 0.052 |
| Population | 0.035 |
| AveBedrms | 0.031 |

- **Median income** is by far the strongest predictor.
- **Location** (latitude + longitude combined, about 0.23) is the second most important factor.
- Feature importance shows what the model *uses*, not what *causes* prices.

## Limitations

- The data is from the **1990 census**, so it does not reflect current prices.
- Houses capped at $500k+ were removed, so the model is not valid for the luxury market.
- Predictions are for **districts**, not individual houses.
- Only tree-based and linear models were tried. Gradient boosting (XGBoost, LightGBM) could likely improve results.

## How to Run

1. Click the **Open in Colab** badge above, or download `house_price_prediction.ipynb` and open it in Jupyter.
2. Run all cells from top to bottom. The tuning cell takes several minutes.

Or locally:

```bash
pip install -r requirements.txt
jupyter notebook house_price_prediction.ipynb
```

## Tools

Python, pandas, NumPy, Matplotlib, scikit-learn, Google Colab

## Future Improvements

- Try XGBoost / LightGBM and compare against the Random Forest
- Add feature engineering (for example, rooms per person, distance to the coast)
- Build a Streamlit or Gradio web app for live predictions

## Author

**Your Name** · [GitHub](https://github.com/Pradeep2945)
