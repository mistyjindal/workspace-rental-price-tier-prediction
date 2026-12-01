# Workspace Rental Price Tier Prediction

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.3.5-blue?logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.3.3-lightgrey?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-blue)
![CatBoost](https://img.shields.io/badge/CatBoost-1.x-yellow)
![License](https://img.shields.io/badge/License-MIT-brightgreen)

Multi-class classification of bookable workspace listings into 4 price tiers, built for the IIT Madras BS Data Science *Machine Learning Practice* project on Kaggle. Evaluation metric: **macro F1**.

**Result:** 0.705 macro F1 on the Kaggle test set (LightGBM + CatBoost probability blend).

## Problem
Each row is a listing on a workspace rental platform. Using only the listing's own attributes (operator profile, location, capacity, booking terms, availability, reviews and ratings), predict its price tier (1 to 4).

- Train: 279,746 rows, 60 columns | Test: ~114.5k rows
- Target: 4 fairly balanced classes (tier 2 largest at ~29%, tier 3 smallest at ~22%)

## Approach
1. **EDA**: missing values (borough ~77% missing; ~19% of listings have no reviews, and their tier mix differs), target balance, skewed numeric features, access type and seat count vs tier, correlations.
2. **Feature engineering**
   - Dates turned into day gaps (days since first/last review, snapshot length, snapshot month)
   - Years + months columns combined into total months (platform age, active time)
   - Facility code list parsed into a facility count plus 0/1 flags for the 20 most common facilities
   - Ratios and differences: seats per workstation, term range, review trend, average sub-score
   - Count encoding for high-cardinality columns (operator, zone, space class)
   - "No reviews" flag so missing review data is kept as a signal instead of dropped
3. **Preprocessing**: reusable scikit-learn `ColumnTransformer` pipelines (median imputation + scaling + one-hot for linear models; median imputation + ordinal encoding for trees); native categorical handling for CatBoost.
4. **Models (4 families)**: Logistic Regression, Random Forest, LightGBM, CatBoost, each tuned with `RandomizedSearchCV` (macro F1, 3-fold CV).
5. **Final model**: average of LightGBM and CatBoost predicted probabilities, refit on the full training data.
6. **Error analysis**: per-class report and confusion matrix. The outer tiers (1 and 4) are predicted best; tier 3 is hardest.

## Known limitation
About a third of test listings come from operators that never appear in train, but my validation split was a random 80/20, so validation scores (~0.74) were more optimistic than the Kaggle score (0.705). A grouped split by operator would give a more honest estimate and is the first thing I would change.

## Tech stack
Python, pandas, NumPy, scikit-learn, LightGBM, CatBoost, matplotlib, seaborn

## Repo contents
- `workspace_rental_price_tier.ipynb`: full EDA, feature engineering, modelling and submission code
- `requirements.txt`: Python dependencies
- `.gitignore`
- `README.md`

The competition data is private to the course, so the CSV files are not included. To rerun, place `train.csv` and `test.csv` from the Kaggle competition in the input path used in the first cells.
