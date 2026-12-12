"""Compare saved experiments, their parameters and train-only baselines."""

import numbers

import pandas as pd
import streamlit as st

from core import state
from core.analysis import BASELINE_NAMES, PRIMARY_METRICS, describe_score
from core.evaluation import compare_models

LOWER_IS_BETTER = {"MAE", "MSE", "RMSE", "Inertia"}
BEST_STYLE = "background-color: rgba(46, 160, 67, 0.35); font-weight: 600;"


def _name(run: dict) -> str:
    return f"{run['algorithm']} · run {run['id']}"


def _run_card(run: dict) -> None:
    metric = PRIMARY_METRICS[run["task"]]
    st.markdown(f"**{_name(run)}**")
    st.metric(metric, describe_score(run["metrics"].get(metric)))
    if run["n_test"] is None:
        st.caption(f"{run['n_train']:,} clustered rows")
    else:
        st.caption(f"{run['n_train']:,} train · {run['n_test']:,} test · Split {run['split_id']}")
    st.text(f"Target: {run['target']}" if run["target"] is not None else "Unsupervised task")
    with st.expander("Parameters and inputs"):
        st.json({
            "Parameters": run["params"],
            "Features": run["features"],
            "Validation": {name: value for name, value in run["validation"].items() if name != "Scores"},
        }, expanded=True)


def _scalar_metrics(metrics: dict | None) -> dict[str, float]:
    """Keep only the single-number metrics (drops confusion matrices)."""
    return {
        name: float(value)
        for name, value in (metrics or {}).items()
        if isinstance(value, numbers.Real) and not isinstance(value, bool)
    }


def _baseline_sentence(runs: list[dict], task: str) -> str | None:
    """One readable sentence: the best run against its baseline."""
    primary = PRIMARY_METRICS[task]
    scored = [
        run for run in runs
        if run.get("baseline")
        and isinstance(run["metrics"].get(primary), numbers.Real)
        and isinstance(run["baseline"].get(primary), numbers.Real)
    ]
    if not scored:
        return None
    lower = primary in LOWER_IS_BETTER
    best = (min if lower else max)(scored, key=lambda run: run["metrics"][primary])
    value = float(best["metrics"][primary])
    base = float(best["baseline"][primary])
    text = (
        f"Best: {_name(best)}, {primary} {value:.4f} against {base:.4f} "
        f"for the baseline ({BASELINE_NAMES[task]})"
    )
    if lower and base > 0:
        text += f", {(base - value) / base:.0%} lower."
    else:
        text += "."
    return text


def _config_key(run: dict) -> tuple:
    """Identity of an experiment: same algorithm, settings, inputs and split."""
    params = sorted((run.get("params") or {}).items(), key=lambda item: item[0])
    return (
        run["algorithm"],
        repr(params),
        repr(run.get("features")),
        run.get("split_id"),
        run.get("target"),
    )


def _latest_per_configuration(runs: list[dict]) -> list[dict]:
    """Keep only the most recent run of each identical configuration."""
    latest = {}
    for run in runs:
        latest[_config_key(run)] = run
    return list(latest.values())


def _cv_sentence(table: pd.DataFrame, primary: str) -> str | None:
    """Warn when cross-validation and the test split disagree on the best model."""
    if primary not in table.columns or "CV mean" not in table.columns:
        return None
    with_cv = table.dropna(subset=["CV mean"])
    if len(with_cv) < 2:
        return None
    best_cv = with_cv.loc[with_cv["CV mean"].idxmax()]
    best_test = table.iloc[0]
    if best_cv["Experiment"] == best_test["Experiment"]:
        return None
    return (
        f"Highest cross-validation mean: {best_cv['Experiment']} "
        f"({best_cv['CV mean']:.4f}), while {best_test['Experiment']} is best on "
        "the test split. Small gaps on a small test set can be noise."
    )


def _render_leaderboard(runs: list[dict], task: str) -> None:
    """All experiments, all metrics, best value highlighted in each column."""
    st.markdown("**All experiments, all metrics**")
    current_split = st.session_state.get(state.SPLIT_ID, "")
    if task != "clustering" and current_split:
        if st.checkbox(
            "Only runs on the current train/test split",
            value=True,
            key="leaderboard_current_split",
        ):
            runs = [run for run in runs if run["split_id"] == current_split]
    if st.checkbox(
        "Only the latest run of each configuration",
        value=True,
        key="leaderboard_latest_only",
    ):
        runs = _latest_per_configuration(runs)
    if not runs:
        st.caption("No experiment on the current split yet.")
        return

    primary = PRIMARY_METRICS[task]
    baseline_column = f"Baseline {primary}"
    rows = []
    for run in runs:
        validation = run.get("validation") or {}
        rows.append({
            "Experiment": _name(run),
            **_scalar_metrics(run["metrics"]),
            "CV mean": validation.get("Mean"),
            "CV std": validation.get("Std"),
            baseline_column: (run.get("baseline") or {}).get(primary),
            "Test rows": run["n_test"],
            "Split": run["split_id"] or "clustering",
        })
    table = pd.DataFrame(rows)
    other = ["Experiment", "CV mean", "CV std", baseline_column, "Test rows", "Split"]
    metric_cols = [column for column in table.columns if column not in other]
    number_cols = metric_cols + ["CV mean", "CV std", baseline_column]
    for column in number_cols + ["Test rows"]:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table["Test rows"] = table["Test rows"].astype("Int64")
    if primary in table.columns:
        table = table.sort_values(
            primary, ascending=primary in LOWER_IS_BETTER, na_position="last"
        ).reset_index(drop=True)

    cv_sentence = _cv_sentence(table, primary)

    # Columns that are identical on every row go into the caption instead.
    notes = []
    for column, template in (
        ("Test rows", "{} test rows"),
        ("Split", "split {}"),
        (baseline_column, "baseline " + primary + " {:.4f}"),
    ):
        values = table[column].dropna().unique()
        if len(values) <= 1:
            if len(values) == 1:
                notes.append(template.format(values[0]))
            table = table.drop(columns=column)
    if table["CV mean"].isna().all():
        table = table.drop(columns=["CV mean", "CV std"])
        notes.append("no cross-validation run yet")

    formats = {
        column: "{:.4f}" for column in number_cols if column in table.columns
    }
    if "Test rows" in table.columns:
        formats["Test rows"] = "{}"
    styled = table.style.format(formats, na_rep="-")
    lower = [column for column in metric_cols if column in LOWER_IS_BETTER]
    higher = [column for column in metric_cols if column not in LOWER_IS_BETTER]
    if "CV mean" in table.columns:
        higher.append("CV mean")
        styled = styled.highlight_min(subset=["CV std"], props=BEST_STYLE)
    if lower:
        styled = styled.highlight_min(subset=lower, props=BEST_STYLE)
    if higher:
        styled = styled.highlight_max(subset=higher, props=BEST_STYLE)
    st.dataframe(styled, hide_index=True)

    caption = "Green = best value in each column (lowest error, highest score)."
    if "CV mean" in table.columns:
        caption += (
            " CV = k-fold cross-validation on the training set: mean and std over "
            "the folds (a lower std means a more stable model)."
        )
    if notes:
        caption += " Same for every run: " + ", ".join(notes) + "."
    st.caption(caption)

    sentence = _baseline_sentence(runs, task)
    if sentence:
        st.info(sentence)
    if cv_sentence:
        st.info(cv_sentence)
    if len(table) > 1 and metric_cols:
        chart_metric = st.selectbox(
            "Chart metric",
            metric_cols,
            index=metric_cols.index(primary) if primary in metric_cols else 0,
            key="leaderboard_chart_metric",
        )
        st.bar_chart(table.set_index("Experiment")[chart_metric])


def render_comparison_section() -> None:
    """Choose two experiments or compare one experiment with its baseline."""
    st.subheader("Compare experiments")
    task = st.session_state[state.TASK]
    runs = [run for run in state.get_experiments() if run["task"] == task]
    if not runs:
        legacy = {
            name: run["metrics"] for name, run in st.session_state[state.RUNS].items()
            if run["task"] == task
        }
        if len(legacy) >= 2:
            st.dataframe(compare_models(legacy), hide_index=True)
        else:
            st.caption("Train a model to compare its results with another experiment or a baseline.")
        return

    by_id = {run["id"]: run for run in runs}
    metric = PRIMARY_METRICS[task]
    left, right = st.columns(2)
    with left:
        first = st.selectbox("First experiment", list(by_id), index=len(runs) - 1,
                             format_func=lambda key: _name(by_id[key]), key="compare_run_one")
        _run_card(by_id[first])
    first_run = by_id[first]
    options = [run["id"] for run in runs if run["id"] != first]
    if first_run["baseline"]:
        options.insert(0, "baseline")
    if options:
        with right:
            second = st.selectbox(
                "Compare with", options,
                format_func=lambda key: BASELINE_NAMES[task] if key == "baseline" else _name(by_id[key]),
                key="compare_run_two",
            )
            if second == "baseline":
                st.markdown(f"**Baseline · {BASELINE_NAMES[task]}**")
                st.metric(metric, describe_score(first_run["baseline"].get(metric)))
                st.caption("Fitted on the training targets and scored on the same test rows.")
            else:
                _run_card(by_id[second])
        if second != "baseline":
            second_run = by_id[second]
            if first_run["split_id"] and first_run["split_id"] == second_run["split_id"]:
                st.success("Both experiments use the same train/test split.")
            elif first_run["split_id"]:
                st.info("The test splits differ. Read these scores with their evaluation context.")
            else:
                st.caption("Clustering scores describe the fitted groups and selected features.")
    else:
        with right:
            st.caption("Run another experiment to compare configurations.")

    _render_leaderboard(runs, task)