"""US34: build the files offered on the Export page.

CSV and Excel results, test predictions, the trained model, an HTML or PDF
report and the charts as PNG. Charts and reports reuse core/export.py.

This module contains no Streamlit UI code. Every builder returns bytes or
plain Python objects, so the page only passes them to st.download_button.
"""

from __future__ import annotations

import io
import re
import tempfile
import zipfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.classification_plots import plot_confusion_heatmap, plot_roc_curve
from core.export import generate_html_report, generate_pdf_report
from core.visualization import plot_predicted_vs_actual, plot_residuals

MIME_CSV = "text/csv"
MIME_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
MIME_HTML = "text/html"
MIME_PDF = "application/pdf"
MIME_ZIP = "application/zip"
MIME_BINARY = "application/octet-stream"

# What the user can export. The page builds its checkboxes from this dict.
EXPORT_OPTIONS = {
    "dataset_csv": {"label": "Cleaned dataset (CSV)", "needs_model": False,
                    "needs_charts": False, "default": True},
    "metrics_csv": {"label": "Metrics (CSV)", "needs_model": True,
                    "needs_charts": False, "default": True},
    "excel": {"label": "Results workbook (Excel)", "needs_model": True,
              "needs_charts": False, "default": True},
    "predictions_csv": {"label": "Test predictions (CSV)", "needs_model": True,
                        "needs_charts": False, "default": False},
    "model_joblib": {"label": "Trained model (joblib)", "needs_model": True,
                     "needs_charts": False, "default": True},
    "report_html": {"label": "Report (HTML)", "needs_model": True,
                    "needs_charts": True, "default": True},
    "report_pdf": {"label": "Report (PDF)", "needs_model": True,
                   "needs_charts": True, "default": False},
    "charts_zip": {"label": "Charts (PNG files in a ZIP)", "needs_model": True,
                   "needs_charts": True, "default": False},
}


# ----------------------------------------------------------------- tables
def _is_number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def metrics_dataframe(metrics: dict) -> pd.DataFrame:
    """Turn a metrics dict into a two-column table ``Metric`` / ``Value``.

    Only single numbers are kept (the confusion matrix has its own table).

    Raises:
        ValueError: if metrics is empty or holds no single number.
    """
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("metrics must be a non-empty dictionary.")

    rows = [
        {"Metric": str(name), "Value": float(value)}
        for name, value in metrics.items()
        if _is_number(value)
    ]
    if not rows:
        raise ValueError("metrics contains no numerical value.")

    return pd.DataFrame(rows)


def confusion_matrix_dataframe(metrics: dict, labels=None):
    """Return the confusion matrix of a metrics dict as a table, or None.

    Rows are the actual classes and columns the predicted classes.
    """
    matrix = metrics.get("Confusion Matrix") if isinstance(metrics, dict) else None
    if matrix is None:
        return None

    values = np.asarray(matrix)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        return None

    if labels is not None and len(labels) == len(values):
        names = [str(label) for label in labels]
    else:
        names = [str(i) for i in range(len(values))]

    return pd.DataFrame(
        values,
        index=[f"Actual {name}" for name in names],
        columns=[f"Predicted {name}" for name in names],
    )


def predictions_dataframe(model, X_test, y_test, task: str) -> pd.DataFrame:
    """Return the test features with the actual and predicted target.

    A ``Correct`` column is added for classification and an ``Error`` column
    (actual minus predicted) for regression.

    Raises:
        ValueError: for an unknown task or lengths that do not match.
    """
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'.")

    actual = np.asarray(y_test)
    predicted = np.asarray(model.predict(X_test))

    if len(actual) != len(predicted):
        raise ValueError("y_test and the predictions must have the same length.")

    result = pd.DataFrame({"Actual": actual, "Predicted": predicted})
    if task == "classification":
        result["Correct"] = result["Actual"] == result["Predicted"]
    else:
        result["Error"] = result["Actual"] - result["Predicted"]

    if isinstance(X_test, pd.DataFrame):
        result = pd.concat([X_test.reset_index(drop=True), result], axis=1)

    return result


# ---------------------------------------------------------------- summaries
def model_summary(model, model_name: str, task: str) -> dict:
    """Describe a trained model: algorithm, task and hyperparameters."""
    final_step = model.steps[-1][1] if hasattr(model, "steps") else model

    return {
        "Algorithm": model_name or type(final_step).__name__,
        "Task": task,
        "Hyperparameters": final_step.get_params(deep=False),
    }


def dataset_summary(df, source, target, features, n_train=None, n_test=None) -> dict:
    """Describe the dataset behind the results."""
    summary = {
        "Source": source or "unnamed",
        "Rows": int(len(df)),
        "Columns": int(df.shape[1]),
        "Target": target or "not set",
        "Features": ", ".join(str(f) for f in features),
    }
    if n_train is not None:
        summary["Train rows"] = int(n_train)
    if n_test is not None:
        summary["Test rows"] = int(n_test)
    return summary


def build_report_data(title, dataset, model, metrics) -> dict:
    """Assemble the dict expected by core.export report generators."""
    return {"title": title, "dataset": dataset, "model": model, "metrics": metrics}


def _summary_frame(summary: dict) -> pd.DataFrame:
    """Flatten a summary dict into ``Item`` / ``Value`` rows for Excel."""
    rows = []
    for key, value in summary.items():
        if isinstance(value, dict):
            rows.extend((f"{key}: {name}", str(item)) for name, item in value.items())
        else:
            rows.append((str(key), str(value)))
    return pd.DataFrame(rows, columns=["Item", "Value"])


# ------------------------------------------------------------ file builders
def dataframe_csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV with a BOM so Excel shows accents correctly."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    return df.to_csv(index=False).encode("utf-8-sig")


def excel_bytes(sheets: dict) -> bytes:
    """Write several tables into one .xlsx file (one sheet per table).

    Raises:
        ValueError: if no sheet is given.
        TypeError: if a sheet is not a DataFrame.
    """
    if not sheets:
        raise ValueError("At least one sheet is required.")

    if not all(isinstance(frame, pd.DataFrame) for frame in sheets.values()):
        raise TypeError("Every sheet must be a pandas DataFrame.")

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=str(name)[:31], index=False)
    return buffer.getvalue()


def figure_png_bytes(fig, dpi: int = 200) -> bytes:
    """Render a Matplotlib figure as PNG bytes."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    return buffer.getvalue()


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower() or "chart"


def charts_zip_bytes(charts: dict) -> bytes:
    """Put every chart in a ZIP archive as a PNG file.

    Raises:
        ValueError: if there is no chart.
    """
    if not charts:
        raise ValueError("At least one chart is required.")

    buffer = io.BytesIO()
    used = set()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for title, fig in charts.items():
            name = _slug(title)
            unique, count = name, 2
            while unique in used:
                unique, count = f"{name}_{count}", count + 1
            used.add(unique)
            archive.writestr(f"{unique}.png", figure_png_bytes(fig))
    return buffer.getvalue()


def report_bytes(kind: str, report_data: dict, charts: dict) -> bytes:
    """Build the HTML or PDF report and return its bytes.

    Args:
        kind: ``"html"`` or ``"pdf"``.

    Raises:
        ValueError: for an unknown kind (inputs are checked by core.export).
    """
    generators = {
        "html": (generate_html_report, ".html"),
        "pdf": (generate_pdf_report, ".pdf"),
    }
    if kind not in generators:
        raise ValueError("kind must be 'html' or 'pdf'.")

    generate, suffix = generators[kind]
    with tempfile.TemporaryDirectory() as folder:
        path = generate(report_data, charts, Path(folder) / f"report{suffix}")
        return Path(path).read_bytes()


def model_bytes(model) -> bytes:
    """Serialize a trained model (or pipeline) with joblib."""
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    return buffer.getvalue()


# ------------------------------------------------------------------ charts
def _model_plot_functions(model) -> dict:
    """Plots specific to the algorithm (tree, importance...), from core.model_plots."""
    try:
        from core.model_plots import MODEL_PLOTS, available_model_plots

        return {name: MODEL_PLOTS[name] for name in available_model_plots(model)}
    except Exception:  # module missing or no plot for this model
        return {}


def _chart_builders(model, task, X_test, y_test) -> dict:
    """Name -> function with no argument that returns a Figure."""
    if task == "classification":
        builders = {
            "Confusion matrix": lambda: plot_confusion_heatmap(
                y_test, model.predict(X_test), labels=model.classes_
            ),
        }
        if hasattr(model, "predict_proba") or hasattr(model, "decision_function"):
            builders["ROC curve"] = lambda: plot_roc_curve(model, X_test, y_test)
        return builders

    if task == "regression":
        return {
            "Predicted vs actual": lambda: plot_predicted_vs_actual(
                y_test, model.predict(X_test)
            ),
            "Residuals": lambda: plot_residuals(y_test, model.predict(X_test)),
        }

    return {}


def available_charts(model, task: str) -> list[str]:
    """Names of the charts that can be built for this trained model."""
    names = list(_chart_builders(model, task, None, None))
    names += [n for n in _model_plot_functions(model) if n not in names]
    return names


def build_charts(names, model, task, X_test, y_test):
    """Build the requested charts.

    Returns:
        ``(charts, notes)``: a dict name -> Figure, and a list of messages for
        the charts that were skipped (unknown name or plotting error).
    """
    charts, notes = {}, []
    builders = _chart_builders(model, task, X_test, y_test)
    model_plots = _model_plot_functions(model)

    for name in names:
        if name in builders:
            build = builders[name]
        elif name in model_plots:
            build = lambda plot=model_plots[name]: plot(model)
        else:
            notes.append(f"Chart '{name}' is not available and was skipped.")
            continue
        try:
            charts[name] = build()
        except Exception as error:
            notes.append(f"Chart '{name}' was skipped: {error}")

    return charts, notes


# ------------------------------------------------------------------- main
def build_export_files(
    selection,
    *,
    df,
    source,
    target,
    features,
    task,
    model=None,
    model_name="",
    metrics=None,
    X_train=None,
    X_test=None,
    y_test=None,
    chart_names=(),
    report_context=None,
):
    """Build every file the user selected.

    Args:
        selection: option keys from ``EXPORT_OPTIONS``.
        chart_names: charts to put in the reports and the PNG archive.

    Returns:
        ``(files, notes)``. ``files`` maps a file name to
        ``{"data": bytes, "mime": str, "description": str, "model_id": ...}``.
        ``model_id`` is None for files that do not depend on the model.
        ``notes`` lists charts that had to be skipped.

    Raises:
        ValueError: for an unknown option, or when a result option is chosen
            without a trained model, its metrics and a test set.
    """
    selection = list(selection)
    unknown = [key for key in selection if key not in EXPORT_OPTIONS]
    if unknown:
        raise ValueError(f"Unknown export option(s): {unknown}.")

    needs_model = any(EXPORT_OPTIONS[key]["needs_model"] for key in selection)
    if needs_model and (model is None or metrics is None or X_test is None or y_test is None):
        raise ValueError(
            "Train a model on the Model page before exporting results, the "
            "model or a report."
        )

    prefix = _slug(model_name) if model_name else "dataset"
    model_id = id(model) if model is not None else None
    files, notes = {}, []

    def add(name, data, mime, description, depends_on_model=True):
        files[name] = {
            "data": data,
            "mime": mime,
            "description": description,
            "model_id": model_id if depends_on_model else None,
        }

    if "dataset_csv" in selection:
        add("dataset.csv", dataframe_csv_bytes(df), MIME_CSV,
            "The dataset after your cleaning steps.", depends_on_model=False)

    feature_names = list(X_train.columns) if X_train is not None else list(features)
    n_train = len(X_train) if X_train is not None else None
    n_test = len(X_test) if X_test is not None else None

    if needs_model:
        model_info = model_summary(model, model_name, task)
        dataset_info = dataset_summary(df, source, target, feature_names, n_train, n_test)

    if "metrics_csv" in selection:
        add(f"{prefix}_metrics.csv", dataframe_csv_bytes(metrics_dataframe(metrics)),
            MIME_CSV, "Test-set metrics, one per row.")

    if "predictions_csv" in selection:
        add(f"{prefix}_predictions.csv",
            dataframe_csv_bytes(predictions_dataframe(model, X_test, y_test, task)),
            MIME_CSV, "Actual and predicted values for every test row.")

    if "excel" in selection:
        sheets = {"Metrics": metrics_dataframe(metrics)}
        matrix = confusion_matrix_dataframe(metrics, getattr(model, "classes_", None))
        if matrix is not None:
            sheets["Confusion matrix"] = matrix.rename_axis("Actual / Predicted").reset_index()
        sheets["Model"] = _summary_frame(model_info)
        sheets["Dataset"] = _summary_frame(dataset_info)
        sheets["Predictions"] = predictions_dataframe(model, X_test, y_test, task)
        add(f"{prefix}_results.xlsx", excel_bytes(sheets), MIME_XLSX,
            "Metrics, confusion matrix, model, dataset and predictions in one workbook.")

    if "model_joblib" in selection:
        add(f"{prefix}.joblib", model_bytes(model), MIME_BINARY,
            "The trained pipeline. Reload it with joblib.load().")

    wants_charts = any(key in selection for key in ("report_html", "report_pdf", "charts_zip"))
    charts = {}
    if wants_charts:
        charts, notes = build_charts(chart_names, model, task, X_test, y_test)

    try:
        if "report_html" in selection or "report_pdf" in selection:
            report = build_report_data(
                f"{model_info['Algorithm']} on {dataset_info['Source']}",
                dataset_info, model_info, metrics,
            )
            for section in ("preparation", "evaluation_context", "decision"):
                if report_context and report_context.get(section):
                    report[section] = report_context[section]
            if "report_html" in selection:
                add(f"{prefix}_report.html", report_bytes("html", report, charts),
                    MIME_HTML, "A standalone report with the charts included.")
            if "report_pdf" in selection:
                add(f"{prefix}_report.pdf", report_bytes("pdf", report, charts),
                    MIME_PDF, "The same report as a PDF.")

        if "charts_zip" in selection:
            if charts:
                add(f"{prefix}_charts.zip", charts_zip_bytes(charts), MIME_ZIP,
                    "Every selected chart as a PNG image.")
            else:
                notes.append("No chart was selected, so no ZIP was created.")
    finally:
        for fig in charts.values():
            plt.close(fig)

    return files, notes