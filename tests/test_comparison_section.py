import numpy as np
import pandas as pd

from components.comparison_section import (
    _baseline_sentence,
    _cv_sentence,
    _latest_per_configuration,
    _scalar_metrics,
)


def _run(run_id, algorithm="KNN", rmse=0.3, params=None, baseline=0.8):
    return {
        "id": run_id,
        "algorithm": algorithm,
        "task": "regression",
        "params": params or {},
        "features": ["a", "b"],
        "target": "t",
        "split_id": "split-1",
        "metrics": {"RMSE": rmse},
        "baseline": {"RMSE": baseline} if baseline is not None else None,
    }


def test_scalar_metrics_keeps_only_numbers():
    metrics = {
        "RMSE": np.float64(0.3),
        "Confusion Matrix": np.array([[1, 0], [0, 1]]),
        "flag": True,
    }
    assert _scalar_metrics(metrics) == {"RMSE": 0.3}


def test_baseline_sentence_needs_a_baseline():
    assert _baseline_sentence([_run(1, baseline=None)], "regression") is None


def test_baseline_sentence_names_the_best_run():
    runs = [_run(1, "KNN", rmse=0.4), _run(2, "SVR", rmse=0.2)]
    text = _baseline_sentence(runs, "regression")
    assert "SVR" in text
    assert "75% lower" in text


def test_latest_run_of_each_configuration_is_kept():
    runs = [
        _run(1, "KNN", params={"n_neighbors": 5}),
        _run(2, "KNN", params={"n_neighbors": 5}),
        _run(3, "KNN", params={"n_neighbors": 7}),
    ]
    kept = _latest_per_configuration(runs)
    assert [run["id"] for run in kept] == [2, 3]


def test_cv_sentence_flags_a_disagreement():
    table = pd.DataFrame(
        {"Experiment": ["A", "B"], "RMSE": [0.1, 0.2], "CV mean": [0.90, 0.95]}
    )
    assert "B" in _cv_sentence(table, "RMSE")


def test_cv_sentence_is_silent_when_both_agree_or_cv_is_missing():
    agree = pd.DataFrame(
        {"Experiment": ["A", "B"], "RMSE": [0.1, 0.2], "CV mean": [0.95, 0.90]}
    )
    assert _cv_sentence(agree, "RMSE") is None
    no_cv = pd.DataFrame({"Experiment": ["A"], "RMSE": [0.1]})
    assert _cv_sentence(no_cv, "RMSE") is None