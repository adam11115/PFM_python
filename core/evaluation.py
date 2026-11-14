
from math import sqrt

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
