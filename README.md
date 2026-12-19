# Predicting Samsung Order Returns

Introduction to Data Science team project: can we predict whether a delivered Samsung order in Egypt will be returned, using only the order data itself?

## Overview

- **Data:** Samsung Egypt sales, January-June 2024 (1,197 orders, 26 columns). Modeling uses the 799 orders with a final outcome (589 Delivered, 210 Returned = 26.3% return rate).
- **Pipeline:** problem framing, data understanding, cleaning, exploratory data analysis, and one KNN classifier.
- **Model:** `KNeighborsClassifier` inside a scikit-learn `Pipeline` with `StandardScaler` fitted inside each cross-validation fold. K was selected by cross-validation Recall/F1 for the Returned class (missing a real return costs more than a false alarm), giving **K=3**.

## Results

| Metric | Value |
|---|---|
| Test Accuracy | 0.681 |
| Baseline Accuracy (always predict Not Returned) | 0.737 |
| Balanced Accuracy | 0.539 |
| AUC (cross-validation / test) | 0.507 / 0.539 |
| Confusion Matrix | [[99, 19], [32, 10]] |
| Returned Recall | 0.238 (10 of 42 actual returns detected) |
| Returned Precision | 0.345 |

The model performs weakly and below the baseline on Accuracy, with an AUC close to 0.5 (random guessing). The honest conclusion is that the order-time features available in this dataset do not meaningfully explain returns, so the model should not be used operationally to target specific orders. Stronger order-time data (customer return history, packaging/product condition at delivery, purchase reason) would be needed first.

## How to Run

1. Place `Data_Science_Final_Merged_EN.ipynb` and `Data_Samsung_Raw.csv` in the same folder.
2. Install the dependencies: `python -m pip install pandas scikit-learn matplotlib ipykernel`
3. Open the folder in VS Code, select a Python kernel, and run the notebook from top to bottom (Restart & Run All).
4. The notebook regenerates `Data_Samsung_Cleaned.csv` during the cleaning stage.

## Files

- `Data_Science_Final_Merged_EN.ipynb` — full notebook: cleaning, EDA, KNN model, evaluation, interpretation, and limitations.
- `Data_Samsung_Raw.csv` — raw dataset.
- `Data_Samsung_Cleaned.csv` — cleaned dataset produced by the notebook.
- `requirements.txt` — Python dependencies.

## Tools

Python, Pandas, scikit-learn, Matplotlib, Jupyter Notebook (VS Code).
