
import pytest

from core.evaluation import (
    evaluate_regression,
    evaluate_classification,
    evaluate_cross_validation,
)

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
