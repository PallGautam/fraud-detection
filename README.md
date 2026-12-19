# Credit Card Fraud Detection

Machine learning models to detect fraudulent credit card transactions in a highly imbalanced dataset (0.17% fraud).

## Dataset
[Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 283,726 transactions after removing duplicates, of which 0.1667% are fraud. Features `V1`-`V28` are anonymised PCA components; `Time` and `Amount` are raw.

## Approach
- Stratified 60/20/20 train / validation / test split, so every split keeps the same fraud rate
- `Time` and `Amount` scaled with `RobustScaler` (Amount has heavy outliers)
- Models: Logistic Regression (baseline) and XGBoost, both with class-imbalance handling
- Metrics: PR-AUC, precision, recall, F1. Accuracy is misleading here, since predicting "legit" every time scores about 99.8%
- Decision threshold tuned on the validation set; model selected by validation PR-AUC, and the test set used only for final reporting

## Results (held-out test set, 56,746 transactions, 95 frauds)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.731 | 0.967 | 0.887 | 0.747 | 0.811 |
| **XGBoost** | **0.876** | **0.977** | **0.974** | **0.789** | **0.872** |

XGBoost on the test set: 75 of 95 frauds caught, 2 false alarms out of 56,651 legitimate transactions.

Note: with only 95 frauds in the test set, these figures can shift by a few points under a different split.

![Precision-Recall curves](models/pr_curves.png)

## Run it
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download creditcard.csv from Kaggle into data/
python src/train.py
```

## Project structure
```
data/       creditcard.csv (not committed)
src/        train.py
models/     metrics.json, pr_curves.png (model file not committed)
```

## Roadmap
- [x] Model comparison and threshold tuning
- [ ] FastAPI prediction endpoint
- [ ] React demo frontend
- [ ] SHAP explanations
