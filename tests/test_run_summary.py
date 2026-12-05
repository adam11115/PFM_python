import numpy as np

from core.models import run_label, scalar_metrics


def test_run_label_without_params():
    assert run_label("KNN") == "KNN"
    assert run_label("KNN", {}) == "KNN"


def test_run_label_with_params():
    label = run_label("KNN", {"n_neighbors": 5, "metric": "euclidean"})
    assert label == "KNN (n_neighbors=5, metric=euclidean)"


def test_scalar_metrics_drops_confusion_matrix():
    metrics = {
        "Accuracy": np.float64(0.9),
        "Confusion Matrix": np.array([[1, 0], [0, 1]]),
    }
    assert scalar_metrics(metrics) == {"Accuracy": 0.9}