"""
Credit card fraud detection - training script.
Run from the fraud-detection/ folder:  python src/train.py
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
TARGET = "Class"


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download creditcard.csv from Kaggle "
            "('Credit Card Fraud Detection') and place it in the data/ folder."
        )
    df = pd.read_csv(path)
    return df.drop_duplicates().reset_index(drop=True)


def split_data(df: pd.DataFrame):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor() -> ColumnTransformer:
    # V1..V28 are already scaled PCA features; Time and Amount are not.
    return ColumnTransformer(
        [("scale", RobustScaler(), ["Time", "Amount"])],
        remainder="passthrough",
    )


def build_models(y_train: pd.Series) -> dict:
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    logreg = Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE
                ),
            ),
        ]
    )
    xgb = Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=5,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=pos_weight,
                    eval_metric="aucpr",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    return {"logistic_regression": logreg, "xgboost": xgb}


def best_threshold(y_true, scores) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def evaluate(y_true, scores, threshold: float) -> dict:
    preds = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_pr_curves(results: dict, y_test, out_path: Path) -> None:
    plt.figure(figsize=(7, 5))
    for name, r in results.items():
        p, rec, _ = precision_recall_curve(y_test, r["test_scores"])
        plt.plot(rec, p, label=f"{name} (PR-AUC={r['test_metrics']['pr_auc']:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curves (test set)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main(data_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    fraud_rate = df[TARGET].mean()
    print(f"Rows: {len(df):,} | Fraud rate: {fraud_rate:.4%}")

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    models = build_models(y_train)

    results = {}
    for name, model in models.items():
        print(f"\nTraining {name} ...")
        model.fit(X_train, y_train)
        val_scores = model.predict_proba(X_val)[:, 1]
        test_scores = model.predict_proba(X_test)[:, 1]
        thr = best_threshold(y_val, val_scores)
        results[name] = {
            "model": model,
            "threshold": thr,
            "val_metrics": evaluate(y_val, val_scores, thr),
            "test_scores": test_scores,
            "test_metrics": evaluate(y_test, test_scores, thr),
        }
        m = results[name]["test_metrics"]
        print(
            f"  test PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f} "
            f"P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
            f"(thr={m['threshold']:.3f})"
        )
        print(f"  confusion: TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}")

    # Pick the winner on validation PR-AUC so the test set stays untouched.
    best_name = max(results, key=lambda n: results[n]["val_metrics"]["pr_auc"])
    best = results[best_name]
    print(f"\nBest model (by validation PR-AUC): {best_name}")

    joblib.dump(
        {
            "model": best["model"],
            "threshold": best["threshold"],
            "feature_columns": list(X_train.columns),
            "model_name": best_name,
        },
        out_dir / "fraud_model.joblib",
    )

    summary = {
        "best_model": best_name,
        "n_rows": int(len(df)),
        "fraud_rate": float(fraud_rate),
        "results": {
            n: {"validation": r["val_metrics"], "test": r["test_metrics"]}
            for n, r in results.items()
        },
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_pr_curves(results, y_test, out_dir / "pr_curves.png")
    print(f"\nSaved model, metrics.json and pr_curves.png to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train fraud detection models")
    parser.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args()
    main(args.data, args.out)
