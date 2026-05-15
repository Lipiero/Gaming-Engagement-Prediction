"""
model.py
--------
Training, evaluation, hyperparameter tuning, and persistence for all
classification models used in the Gaming Engagement Level prediction project.
"""

import time
import numpy as np
import pandas as pd
import pickle
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from xgboost import XGBClassifier

RANDOM_STATE = 42
MODEL_SAVE_PATH = "saved_model.pkl"


# ── Model definitions ──────────────────────────────────────────────────────────
def get_models() -> dict:
    """Return a dictionary of classifier instances."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            eval_metric="mlogloss",
            verbosity=0,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "SVM": SVC(kernel="rbf", random_state=RANDOM_STATE, probability=True),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    }


# ── Training ───────────────────────────────────────────────────────────────────
def train_all_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict:
    """
    Train all classifiers and collect accuracy + timing results.

    Returns
    -------
    results : {model_name: {"model", "accuracy", "predictions", "training_time"}}
    """
    models = get_models()
    results = {}

    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        elapsed = time.time() - start

        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, y_pred),
            "predictions": y_pred,
            "training_time": elapsed,
        }

    return results


def get_best_model(results: dict) -> tuple[str, object, float]:
    """Return (name, model, accuracy) of the best-performing model."""
    best_name = max(results, key=lambda k: results[k]["accuracy"])
    return best_name, results[best_name]["model"], results[best_name]["accuracy"]


# ── Evaluation ─────────────────────────────────────────────────────────────────
def get_classification_report(
    y_true: pd.Series, y_pred: np.ndarray, target_names: list
) -> str:
    """Return a formatted classification report string."""
    return classification_report(y_true, y_pred, target_names=target_names)


def get_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray) -> np.ndarray:
    """Return the confusion matrix array."""
    return confusion_matrix(y_true, y_pred)


def get_feature_importance(
    model, feature_columns: list, top_n: int = 15
) -> pd.DataFrame:
    """
    Return a DataFrame of feature importances (tree-based models only).
    Returns empty DataFrame if model does not support feature_importances_.
    """
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame()

    fi = pd.DataFrame(
        {"Feature": feature_columns, "Importance": model.feature_importances_}
    ).sort_values("Importance", ascending=False)

    return fi.head(top_n).reset_index(drop=True)


def cross_validate(
    model,
    X_full: pd.DataFrame,
    y_full: pd.Series,
    cv: int = 5,
) -> dict:
    """
    Perform k-fold cross-validation and return a summary dict.
    """
    scores = cross_val_score(model, X_full, y_full, cv=cv, scoring="accuracy")
    return {
        "scores": scores.tolist(),
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "ci_lower": float(scores.mean() - 1.96 * scores.std()),
        "ci_upper": float(scores.mean() + 1.96 * scores.std()),
    }


# ── Hyperparameter tuning ──────────────────────────────────────────────────────
PARAM_GRIDS = {
    "Random Forest": {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 5],
    },
    "XGBoost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.1],
    },
}


def tune_model(
    model,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: int = 5,
) -> dict:
    """
    Run GridSearchCV for supported model types.

    Returns
    -------
    dict with keys: best_params, best_cv_score, accuracy_before, accuracy_after,
                    improvement, tuned_model
    """
    param_grid = PARAM_GRIDS.get(model_name)
    if param_grid is None:
        return {"error": f"No param grid defined for {model_name}"}

    accuracy_before = accuracy_score(y_test, model.predict(X_test))

    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )
    grid.fit(X_train, y_train)

    tuned_model = grid.best_estimator_
    accuracy_after = accuracy_score(y_test, tuned_model.predict(X_test))

    return {
        "best_params": grid.best_params_,
        "best_cv_score": float(grid.best_score_),
        "accuracy_before": float(accuracy_before),
        "accuracy_after": float(accuracy_after),
        "improvement": float(accuracy_after - accuracy_before),
        "tuned_model": tuned_model,
    }


# ── Persistence ────────────────────────────────────────────────────────────────
def save_model(payload: dict, path: str = MODEL_SAVE_PATH) -> None:
    """Pickle a payload dict (model + scaler + metadata) to disk."""
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def load_model(path: str = MODEL_SAVE_PATH) -> dict | None:
    """Load a pickled payload dict. Returns None if file does not exist."""
    p = Path(path)
    if not p.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ── Prediction helper ──────────────────────────────────────────────────────────
def predict_single(model, input_df: pd.DataFrame, ordinal_encoder) -> dict:
    """
    Run inference on a preprocessed single-row DataFrame.

    Returns
    -------
    dict with keys: label (str), probabilities (dict label→float)
    """
    pred_encoded = model.predict(input_df)[0]
    label = ordinal_encoder.inverse_transform([[pred_encoded]])[0][0]

    probabilities = {}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)[0]
        class_names = ordinal_encoder.categories_[0]
        probabilities = {cls: float(p) for cls, p in zip(class_names, proba)}

    return {"label": label, "probabilities": probabilities}
