"""Reproducible summaries and baselines for an analysis session."""

from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor

from core.evaluation import evaluate_classification, evaluate_regression


PRIMARY_METRICS = {"classification": "F1-score", "regression": "RMSE", "clustering": "Silhouette"}
BASELINE_NAMES = {"classification": "Most frequent class", "regression": "Mean training target"}


def evaluate_baseline(task: str, y_train, y_test) -> dict:
    """Evaluate a predictor based only on training targets on the same holdout."""
    train_placeholder = np.zeros((len(y_train), 1))
    test_placeholder = np.zeros((len(y_test), 1))
    if task == "classification":
        model = DummyClassifier(strategy="most_frequent")
        evaluate = evaluate_classification
    elif task == "regression":
        model = DummyRegressor(strategy="mean")
        evaluate = evaluate_regression
    else:
        return {}
    predicted = model.fit(train_placeholder, y_train).predict(test_placeholder)
    return {key: value for key, value in evaluate(y_test, predicted).items()
            if key != "Confusion Matrix"}


def dataset_counts(frame: pd.DataFrame) -> dict[str, int]:
    """Comparable counts before and after dataset preparation."""
    return {
        "Rows": len(frame),
        "Columns": len(frame.columns),
        "Missing values": int(frame.isna().sum().sum()),
    }


def describe_score(value) -> str:
    """Display finite scores and label metrics with undefined values."""
    return f"{value:.4f}" if value is not None and np.isfinite(value) else "Unavailable"


def decision_card_html(fields: dict[str, str], rationale: str, limits: str) -> bytes:
    """Build an escaped, printable summary of one selected experiment."""
    facts = "".join(
        f"<div><dt>{escape(label)}</dt><dd>{escape(str(value))}</dd></div>"
        for label, value in fields.items()
    )
    sections = "".join(
        f"<section><h2>{title}</h2><p>{escape(value)}</p></section>"
        for title, value in (("Model selection", rationale), ("Limitations", limits))
        if value.strip()
    )
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Model decision brief · ML Workbench</title>
<style>
@page {{ margin: 16mm; }}
body {{ margin: 32px auto; max-width: 760px; padding: 0 20px; font: 16px/1.45 system-ui, sans-serif; color: #253647; }}
header {{ border-bottom: 2px solid #96cbd0; padding-bottom: 12px; }}
h1 {{ font-size: 1.8rem; margin: 0; }}
h2 {{ font-size: 1rem; margin-bottom: .3rem; }}
small, dt {{ color: #526476; }}
dl {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
dl div, section {{ break-inside: avoid; }}
dd {{ font-weight: 650; margin: 0; overflow-wrap: anywhere; }}
p {{ margin-top: 0; overflow-wrap: anywhere; white-space: pre-wrap; }}
@media print {{ body {{ max-width: none; margin: 0; padding: 0; }} }}
</style>
<header><small>ML Workbench</small><h1>Model decision brief</h1></header>
<main><dl>{facts}</dl>{sections}</main></html>""".encode("utf-8")
