"""Unit tests for core/results_export.py (US34)."""

import io
import sys
import types
import zipfile

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes, load_iris
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core import results_export as export


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def classification():
    data = load_iris(as_frame=True)
    X, y = data.data, data.target
    model = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=500))])
    model.fit(X, y)
    metrics = {"Accuracy": 0.97, "F1-score": 0.96, "Confusion Matrix": [[50, 0, 0], [0, 47, 3], [0, 1, 49]]}
    return model, X, y, metrics


@pytest.fixture
def regression():
    data = load_diabetes(as_frame=True)
    X, y = data.data, data.target
    model = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])
    model.fit(X, y)
    return model, X, y, {"MAE": 40.0, "MSE": 2900.0, "RMSE": 53.8, "R2": 0.51}


def build(model, X, y, metrics, task, selection, **extra):
    return export.build_export_files(
        selection,
        df=X.assign(target=y),
        source="sample",
        target="target",
        features=list(X.columns),
        task=task,
        model=model,
        model_name="Test Model",
        metrics=metrics,
        X_train=X,
        X_test=X,
        y_test=y,
        **extra,
    )


# ----------------------------------------------------------------- tables
def test_metrics_dataframe_keeps_single_numbers_only():
    table = export.metrics_dataframe({"Accuracy": 0.9, "Confusion Matrix": [[1, 0], [0, 1]], "n": 3})

    assert table["Metric"].tolist() == ["Accuracy", "n"]
    assert table["Value"].tolist() == [0.9, 3.0]


@pytest.mark.parametrize("bad", [{}, None, {"Confusion Matrix": [[1]]}])
def test_metrics_dataframe_rejects_empty_or_non_numeric(bad):
    with pytest.raises(ValueError):
        export.metrics_dataframe(bad)


def test_confusion_matrix_dataframe_uses_class_labels():
    table = export.confusion_matrix_dataframe({"Confusion Matrix": [[3, 1], [0, 4]]}, labels=["a", "b"])

    assert table.index.tolist() == ["Actual a", "Actual b"]
    assert table.columns.tolist() == ["Predicted a", "Predicted b"]
    assert table.loc["Actual a", "Predicted b"] == 1


def test_confusion_matrix_dataframe_without_matrix_returns_none():
    assert export.confusion_matrix_dataframe({"R2": 0.5}) is None


def test_confusion_matrix_dataframe_falls_back_to_numbers_when_labels_do_not_fit():
    table = export.confusion_matrix_dataframe({"Confusion Matrix": [[1, 0], [0, 1]]}, labels=["only"])

    assert table.index.tolist() == ["Actual 0", "Actual 1"]


def test_predictions_classification_has_correct_column(classification):
    model, X, y, _ = classification

    out = export.predictions_dataframe(model, X, y, "classification")

    assert {"Actual", "Predicted", "Correct"} <= set(out.columns)
    assert len(out) == len(X)
    assert out["Correct"].mean() > 0.9
    assert "sepal length (cm)" in out.columns


def test_predictions_regression_has_error_column(regression):
    model, X, y, _ = regression

    out = export.predictions_dataframe(model, X, y, "regression")

    assert (out["Error"] == out["Actual"] - out["Predicted"]).all()


def test_predictions_unknown_task_raises(classification):
    model, X, y, _ = classification

    with pytest.raises(ValueError, match="task"):
        export.predictions_dataframe(model, X, y, "clustering")


# -------------------------------------------------------------- summaries
def test_model_summary_reads_hyperparameters_of_the_final_step(classification):
    model, *_ = classification

    summary = export.model_summary(model, "Logistic Regression", "classification")

    assert summary["Algorithm"] == "Logistic Regression"
    assert summary["Task"] == "classification"
    assert summary["Hyperparameters"]["max_iter"] == 500


def test_model_summary_works_without_a_pipeline():
    summary = export.model_summary(LogisticRegression(C=2.0), "", "classification")

    assert summary["Algorithm"] == "LogisticRegression"
    assert summary["Hyperparameters"]["C"] == 2.0


def test_dataset_summary_counts():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

    summary = export.dataset_summary(df, "file.csv", "b", ["a"], n_train=2, n_test=1)

    assert summary == {"Source": "file.csv", "Rows": 3, "Columns": 2, "Target": "b",
                       "Features": "a", "Train rows": 2, "Test rows": 1}


def test_dataset_summary_defaults_for_missing_values():
    summary = export.dataset_summary(pd.DataFrame({"a": [1]}), "", None, [])

    assert summary["Source"] == "unnamed"
    assert summary["Target"] == "not set"
    assert "Train rows" not in summary


# ------------------------------------------------------------ file builders
def test_csv_bytes_round_trip_and_keep_accents():
    df = pd.DataFrame({"ville": ["Tanger", "Fès"], "n": [1, 2]})

    data = export.dataframe_csv_bytes(df)

    assert data.startswith(b"\xef\xbb\xbf")  # BOM for Excel
    assert pd.read_csv(io.BytesIO(data)).equals(df)


def test_csv_bytes_reject_non_dataframe():
    with pytest.raises(TypeError):
        export.dataframe_csv_bytes([1, 2])


def test_excel_bytes_has_one_sheet_per_table():
    data = export.excel_bytes({"A": pd.DataFrame({"x": [1]}), "B": pd.DataFrame({"y": [2]})})

    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
    assert list(sheets) == ["A", "B"]
    assert sheets["B"]["y"].tolist() == [2]


def test_excel_bytes_cut_long_sheet_names():
    data = export.excel_bytes({"x" * 50: pd.DataFrame({"a": [1]})})

    assert len(list(pd.read_excel(io.BytesIO(data), sheet_name=None))[0]) == 31


def test_excel_bytes_errors():
    with pytest.raises(ValueError):
        export.excel_bytes({})
    with pytest.raises(TypeError):
        export.excel_bytes({"A": [1, 2]})


def test_figure_png_bytes_is_a_png():
    fig, ax = plt.subplots()
    ax.plot([1, 2])

    assert export.figure_png_bytes(fig).startswith(b"\x89PNG")


def test_charts_zip_contains_one_png_per_chart_with_safe_unique_names():
    figs = {"ROC curve": plt.figure(), "Confusion matrix!": plt.figure(), "roc curve": plt.figure()}

    data = export.charts_zip_bytes(figs)

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
    assert names == ["roc_curve.png", "confusion_matrix.png", "roc_curve_2.png"]


def test_charts_zip_needs_a_chart():
    with pytest.raises(ValueError):
        export.charts_zip_bytes({})


def test_report_html_and_pdf_bytes():
    fig, ax = plt.subplots()
    ax.plot([1, 2])
    report = export.build_report_data("My report", {"Rows": 3}, {"Algorithm": "KNN"}, {"R2": 0.5})

    html_bytes = export.report_bytes("html", report, {"Chart": fig})
    pdf_bytes = export.report_bytes("pdf", report, {"Chart": fig})

    assert b"My report" in html_bytes
    assert pdf_bytes.startswith(b"%PDF")


def test_report_bytes_unknown_kind_raises():
    with pytest.raises(ValueError, match="kind"):
        export.report_bytes("docx", {}, {})


def test_model_bytes_can_be_reloaded_and_predicts_the_same(classification):
    model, X, *_ = classification

    reloaded = joblib.load(io.BytesIO(export.model_bytes(model)))

    assert (reloaded.predict(X) == model.predict(X)).all()


# ------------------------------------------------------------------ charts
def test_available_charts_classification(classification):
    model, *_ = classification

    names = export.available_charts(model, "classification")

    assert "Confusion matrix" in names and "ROC curve" in names


def test_available_charts_regression(regression):
    model, *_ = regression

    names = export.available_charts(model, "regression")

    assert "Predicted vs actual" in names and "Residuals" in names


def test_available_charts_without_scores_has_no_roc():
    class NoScores:
        classes_ = np.array([0, 1])

        def predict(self, X):
            return np.zeros(len(X))

    names = export.available_charts(NoScores(), "classification")

    assert "ROC curve" not in names


def test_available_charts_unknown_task_is_empty(classification):
    model, *_ = classification

    assert export.available_charts(model, "clustering") == []


def test_build_charts_returns_figures_and_notes(classification):
    model, X, y, _ = classification

    charts, notes = export.build_charts(["Confusion matrix", "Nope"], model, "classification", X, y)

    assert list(charts) == ["Confusion matrix"]
    assert len(notes) == 1 and "Nope" in notes[0]


def test_build_charts_skips_a_chart_that_fails(classification):
    model, X, y, _ = classification

    charts, notes = export.build_charts(["ROC curve"], model, "classification", X, y.iloc[:0])

    assert charts == {}
    assert "ROC curve" in notes[0]


def test_model_specific_plots_are_included(monkeypatch, classification):
    model, X, y, _ = classification
    fake = types.ModuleType("core.model_plots")
    fake.available_model_plots = lambda m: ["Feature importance"]
    fake.MODEL_PLOTS = {"Feature importance": lambda m: plt.figure()}
    monkeypatch.setitem(sys.modules, "core.model_plots", fake)

    assert "Feature importance" in export.available_charts(model, "classification")
    charts, notes = export.build_charts(["Feature importance"], model, "classification", X, y)
    assert list(charts) == ["Feature importance"] and notes == []


# ------------------------------------------------------- build_export_files
def test_dataset_export_works_without_a_model():
    df = pd.DataFrame({"a": [1, 2]})

    files, notes = export.build_export_files(
        ["dataset_csv"], df=df, source="s", target=None, features=["a"], task=None
    )

    assert list(files) == ["dataset.csv"]
    assert files["dataset.csv"]["model_id"] is None
    assert notes == []


def test_result_options_need_a_trained_model():
    with pytest.raises(ValueError, match="Train a model"):
        export.build_export_files(
            ["metrics_csv"], df=pd.DataFrame({"a": [1]}), source="s", target=None,
            features=[], task="classification",
        )


def test_unknown_option_raises(classification):
    model, X, y, metrics = classification

    with pytest.raises(ValueError, match="Unknown export option"):
        build(model, X, y, metrics, "classification", ["magic"])


def test_classification_export_builds_every_file(classification):
    model, X, y, metrics = classification

    files, notes = build(
        model, X, y, metrics, "classification", list(export.EXPORT_OPTIONS),
        chart_names=["Confusion matrix", "ROC curve"],
    )

    assert set(files) == {
        "dataset.csv", "test_model_metrics.csv", "test_model_predictions.csv",
        "test_model_results.xlsx", "test_model.joblib", "test_model_report.html",
        "test_model_report.pdf", "test_model_charts.zip",
    }
    assert notes == []
    assert files["test_model.joblib"]["model_id"] == id(model)
    for info in files.values():
        assert info["data"] and info["mime"] and info["description"]


def test_excel_workbook_contains_the_expected_sheets(classification):
    model, X, y, metrics = classification

    files, _ = build(model, X, y, metrics, "classification", ["excel"])

    sheets = pd.read_excel(io.BytesIO(files["test_model_results.xlsx"]["data"]), sheet_name=None)
    assert list(sheets) == ["Metrics", "Confusion matrix", "Model", "Dataset", "Predictions"]
    assert "Hyperparameters: max_iter" in sheets["Model"]["Item"].tolist()


def test_regression_workbook_has_no_confusion_matrix(regression):
    model, X, y, metrics = regression

    files, _ = build(model, X, y, metrics, "regression", ["excel"])

    sheets = pd.read_excel(io.BytesIO(files["test_model_results.xlsx"]["data"]), sheet_name=None)
    assert "Confusion matrix" not in sheets


def test_zip_without_selected_charts_adds_a_note_and_no_file(classification):
    model, X, y, metrics = classification

    files, notes = build(model, X, y, metrics, "classification", ["charts_zip"], chart_names=[])

    assert files == {}
    assert "No chart" in notes[0]


def test_export_closes_the_figures_it_created(classification):
    model, X, y, metrics = classification
    plt.close("all")

    build(model, X, y, metrics, "classification", ["report_html"], chart_names=["Confusion matrix"])

    assert plt.get_fignums() == []