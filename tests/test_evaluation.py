
import pytest
import pandas as pd
from core.evaluation import (
    evaluate_regression,
    evaluate_classification,
    evaluate_cross_validation,
)
from core.evaluation import compare_models
from sklearn.datasets import load_iris, make_regression
from sklearn.linear_model import LogisticRegression, LinearRegression



def test_evaluate_regression():
    result = evaluate_regression(
        [100, 200, 300, 400],
        [110, 190, 310, 380]
    )

    assert result["MAE"] == pytest.approx(12.5)
    assert result["MSE"] == pytest.approx(175.0)
    assert result["RMSE"] == pytest.approx(13.2287565553)
    assert result["R2"] == pytest.approx(0.986)


def test_evaluate_classification():
    result = evaluate_classification(
        [0, 0, 1, 1],
        [0, 1, 1, 1]
    )

    assert result["Accuracy"] == pytest.approx(0.75)
    assert result["Precision"] == pytest.approx(0.8333333333)
    assert result["Recall"] == pytest.approx(0.75)
    assert result["F1-score"] == pytest.approx(0.7333333333)

    assert result["Confusion Matrix"] == [
        [1, 1],
        [0, 2]
    ]


def test_cross_validation_classification():
    """Test 5-fold cross-validation on a classification dataset."""
    X, y = load_iris(return_X_y=True)

    model = LogisticRegression(max_iter=1000)

    result = evaluate_cross_validation(
        model,
        X,
        y,
        cv=5,
    )

    assert len(result["Scores"]) == 5
    assert 0 <= result["Mean"] <= 1
    assert result["Std"] >= 0
    assert result["Scoring"] == "estimator default score"


def test_cross_validation_regression():
    """Test 5-fold cross-validation on a regression dataset."""
    result_data = make_regression(
        n_samples=100,
        n_features=4,
        noise=10,
        random_state=42,
    )

    X = result_data[0]
    y = result_data[1]

    model = LinearRegression()

    result = evaluate_cross_validation(
        model,
        X,
        y,
        cv=5,
        scoring="r2",
    )

    assert len(result["Scores"]) == 5
    assert result["Mean"] > 0.9
    assert result["Scoring"] == "r2"


def test_cross_validation_invalid_cv():
    """The number of folds must be at least 2."""
    X, y = load_iris(return_X_y=True)

    model = LogisticRegression(max_iter=1000)

    with pytest.raises(ValueError, match="cv must be"):
        evaluate_cross_validation(model, X, y, cv=1)


def test_cross_validation_different_lengths():
    """X and y must have the same number of samples."""
    model = LogisticRegression(max_iter=1000)

    with pytest.raises(ValueError, match="same number of samples"):
        evaluate_cross_validation(
            model,
            [[1], [2], [3]],
            [0, 1],
            cv=2,
        )



# US28 — Tests de comparaison des modèles


from core.evaluation import compare_models


def test_compare_models_classification():
    results = {
        "Decision Tree": {
            "Accuracy": 0.90,
            "Precision": 0.89,
            "Recall": 0.90,
            "F1-score": 0.89,
            "Confusion Matrix": [[45, 5], [5, 45]]
        },
        "Random Forest": {
            "Accuracy": 0.95,
            "Precision": 0.94,
            "Recall": 0.95,
            "F1-score": 0.94,
            "Confusion Matrix": [[48, 2], [3, 47]]
        }
    }

    result = compare_models(results)

    assert isinstance(result, pd.DataFrame)
    assert result.iloc[0]["Model"] == "Random Forest"
    assert result.iloc[1]["Model"] == "Decision Tree"
    assert "Confusion Matrix" not in result.columns


def test_compare_models_regression():
    results = {
        "Linear Regression": {
            "MAE": 12.5,
            "MSE": 175.0,
            "RMSE": 13.23,
            "R2": 0.80
        },
        "Decision Tree": {
            "MAE": 8.0,
            "MSE": 100.0,
            "RMSE": 10.0,
            "R2": 0.92
        }
    }

    result = compare_models(results)

    assert result.iloc[0]["Model"] == "Decision Tree"


def test_compare_models_regression_sort_by_mae():
    results = {
        "Model A": {"MAE": 5.0, "MSE": 30.0, "RMSE": 5.47, "R2": 0.85},
        "Model B": {"MAE": 2.0, "MSE": 10.0, "RMSE": 3.16, "R2": 0.90}
    }

    result = compare_models(results, sort_by="MAE")

    assert result.iloc[0]["Model"] == "Model B"


def test_compare_models_clustering():
    results = {
        "KMeans A": {"Inertia": 150.0, "Silhouette Score": 0.45},
        "KMeans B": {"Inertia": 100.0, "Silhouette Score": 0.62}
    }

    result = compare_models(results)

    assert result.iloc[0]["Model"] == "KMeans B"


def test_compare_models_clustering_sort_by_inertia():
    results = {
        "KMeans A": {"Inertia": 100.0, "Silhouette Score": 0.50},
        "KMeans B": {"Inertia": 150.0, "Silhouette Score": 0.60}
    }

    result = compare_models(results, sort_by="Inertia")

    assert result.iloc[0]["Model"] == "KMeans A"


def test_compare_models_empty_results():
    with pytest.raises(ValueError):
        compare_models({})


def test_compare_models_mixed_tasks():
    results = {
        "Model A": {"Accuracy": 0.90, "F1-score": 0.88},
        "Model B": {"MAE": 5.0, "R2": 0.85}
    }

    with pytest.raises(ValueError):
        compare_models(results)


def test_compare_models_missing_metrics():
    results = {
        "Model A": {"Accuracy": 0.90, "F1-score": 0.88},
        "Model B": {"Accuracy": 0.95}
    }

    with pytest.raises(ValueError):
        compare_models(results)


def test_compare_models_invalid_metric_value():
    results = {
        "Model A": {"Accuracy": float("nan"), "F1-score": 0.88}
    }

    with pytest.raises(ValueError):
        compare_models(results)


def test_compare_models_invalid_sort_metric():
    results = {
        "Model A": {"Accuracy": 0.90, "F1-score": 0.88}
    }

    with pytest.raises(ValueError):
        compare_models(results, sort_by="MAE")
