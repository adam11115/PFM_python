
import math
from math import sqrt
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from sklearn.model_selection import cross_val_score

#US24 — Évaluation de régression : MAE, MSE, RMSE et R²
def evaluate_regression(y_true, y_pred):
    """
    Calculate regression evaluation metrics.

    Parameters
    ----------
    y_true : array-like
        Actual target values.
    y_pred : array-like
        Predicted target values.

    Returns
    -------
    dict
        MAE, MSE, RMSE and R2 scores.
    """

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2": float(r2)
    }


#US25 — Évaluation de classification : Accuracy, Precision, Recall, F1-score et matrice de confusion.
def evaluate_classification(y_true, y_pred):
    """
    Calculate classification evaluation metrics.

    Supports binary and multiclass classification.

    Parameters
    ----------
    y_true : array-like
        Actual class labels.
    y_pred : array-like
        Predicted class labels.

    Returns
    -------
    dict
        Accuracy, Precision, Recall, F1-score
        and confusion matrix.
    """

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred)

    return {
        "Accuracy": float(accuracy),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1-score": float(f1),
        "Confusion Matrix": cm.tolist()
    }



# US26 — Validation croisée K-Fold

def evaluate_cross_validation(
    model,
    X,
    y,
    cv: int = 5,
    scoring: str | None = None,
):
    """
    Evaluate an unfitted model using K-Fold cross-validation.

    Parameters
    ----------
    model : scikit-learn estimator
        An unfitted estimator. Use a Pipeline if preprocessing is needed.
    X : array-like
        Feature data.
    y : array-like
        Target values.
    cv : int, default=5
        Number of folds. Must be at least 2.
    scoring : str or None, default=None
        Scikit-learn scoring metric. If None, the estimator's default
        score method is used.

    Returns
    -------
    dict
        Individual fold scores, mean score, standard deviation and scoring.
    """

    if not isinstance(cv, int) or isinstance(cv, bool) or cv < 2:
        raise ValueError("cv must be an integer greater than or equal to 2.")

    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of samples.")

    if len(X) < cv:
        raise ValueError("The number of samples must be at least equal to cv.")

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
    )

    return {
        "Scores": scores.tolist(),
        "Mean": float(scores.mean()),
        "Std": float(scores.std()),
        "Scoring": scoring or "estimator default score",
    }



# US28 — Comparaison des modèles

def compare_models(results, sort_by=None):
    """
    Compare multiple models using their evaluation metrics.

    Supports classification, regression and clustering.

    Parameters
    ----------
    results : dict
        Dictionary containing model names and their evaluation metrics.
        Example:
        {
            "Model A": {"Accuracy": 0.90, "F1-score": 0.88},
            "Model B": {"Accuracy": 0.92, "F1-score": 0.91}
        }

    sort_by : str or None, default=None
        Metric used to sort the models.
        If None, a default metric is selected according to the task.

    Returns
    -------
    pandas.DataFrame
        Comparison table sorted by the selected metric.
        The best model appears in the first row.
    """

    if not isinstance(results, dict) or not results:
        raise ValueError("results must be a non-empty dictionary.")

    metric_groups = {
        "classification": {
            "Accuracy", "Precision", "Recall", "F1-score"
        },
        "regression": {
            "MAE", "MSE", "RMSE", "R2"
        },
        "clustering": {
            "Inertia", "Silhouette Score"
        }
    }

    ascending_metrics = {"MAE", "MSE", "RMSE", "Inertia"}

    rows = []
    detected_tasks = set()

    for model_name, metrics in results.items():

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Model names must be non-empty strings.")

        if not isinstance(metrics, dict):
            raise TypeError("Each model's metrics must be a dictionary.")

        recognized_metrics = {
            key: value
            for key, value in metrics.items()
            if any(key in group for group in metric_groups.values())
        }

        if not recognized_metrics:
            raise ValueError(
                f"No recognized evaluation metrics for model '{model_name}'."
            )

        model_tasks = {
            task
            for task, group in metric_groups.items()
            if any(key in group for key in recognized_metrics)
        }

        if len(model_tasks) != 1:
            raise ValueError(
                f"Metrics for model '{model_name}' contain different task types."
            )

        detected_tasks.update(model_tasks)

        row: dict[str, str | float] = {"Model": model_name}

        for metric, value in recognized_metrics.items():

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Metric '{metric}' for model '{model_name}' "
                    "must be a finite numeric value."
                )

            row[metric] = float(value)

        rows.append(row)

    if len(detected_tasks) != 1:
        raise ValueError(
            "Models from different task types cannot be compared together."
        )

    df = pd.DataFrame(rows)

    metric_columns = [column for column in df.columns if column != "Model"]

    if any(df[column].isna().any() for column in metric_columns):
        raise ValueError(
            "All models must provide the same evaluation metrics."
        )

    if sort_by is None:
        default_metrics = {
            "classification": "F1-score",
            "regression": "R2",
            "clustering": "Silhouette Score"
        }
        task = next(iter(detected_tasks))
        sort_by = default_metrics[task]

        if sort_by not in df.columns:
            sort_by = metric_columns[0]

    if sort_by not in metric_columns:
        raise ValueError(
            f"Cannot sort by '{sort_by}'. Available metrics: {metric_columns}"
        )

    df = df.sort_values(
        by=sort_by,
        ascending=sort_by in ascending_metrics
    ).reset_index(drop=True)

    return df
