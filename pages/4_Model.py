"""Model page: choose an algorithm, set hyperparameters, train (US14 to US23).

Only UI code lives here. All ML logic is in core/models.py.
Uses the existing split or helps the user prepare it inline.
"""

import pandas as pd
import streamlit as st

from core.workspace import output_panel

from components.chart_display import show_figure
from components.clustering_section import render_clustering_section
from components.training_split import render_training_split, target_task_problem
from core import state
from core.analysis import evaluate_baseline
from core.evaluation import evaluate_cross_validation
from core.models import (
    DESCRIPTIONS,
    build_pipeline,
    get_hyperparams,
    list_algorithms,
    run_label,
    scalar_metrics,
    train_and_evaluate,
)
from core.preprocessing import detect_task
from core.model_plots import MODEL_PLOTS, available_model_plots
from core.ui import empty_state, next_step, page_header

page_header(
    "Train a model",
    "Choose a task and an algorithm, then train and validate your model.",
)

X_train = st.session_state[state.X_TRAIN]
X_test = st.session_state[state.X_TEST]
y_train = st.session_state[state.Y_TRAIN]
y_test = st.session_state[state.Y_TEST]

# ---- 1. task (auto-detected, the user can correct it)
TASKS = ["classification", "regression", "clustering"]
linked_task = st.query_params.get("task")
linked_task = linked_task if linked_task in TASKS else None
requested_algorithm = st.query_params.get("algorithm")
suggested = linked_task or st.session_state[state.TASK]
if suggested not in TASKS:
    if y_train is not None:
        try:
            suggested = detect_task(y_train.to_frame(name="target"), "target")
        except ValueError:
            suggested = "classification"
    else:
        suggested = "classification"
if linked_task and requested_algorithm:
    task = linked_task
else:
    task = st.radio(
        "Task",
        TASKS,
        index=TASKS.index(suggested),
        horizontal=True,
        help="Choose the kind of prediction you want to make or explore clusters.",
    )

if task == "clustering":
    render_clustering_section()
    if state.get_clustering() is not None:
        next_step("pages/5_Results.py", "Continue to Results")
else:
    target_problem = target_task_problem(y_train, task) if y_train is not None else None
    split_ready = X_train is not None and X_test is not None and target_problem is None
    with st.container():
        # ---- 2. algorithm
        st.subheader("Model configuration")
        with st.container(border=True):
            options = list_algorithms(task)
            if linked_task == task and requested_algorithm in options:
                algorithm = requested_algorithm
                st.subheader(algorithm)
            else:
                algorithm = st.selectbox("Algorithm", options, key=f"model_algorithm_{task}")
            st.caption(DESCRIPTIONS.get(algorithm, ""))

            # ---- 3. hyperparameters: the form is generated from core.models.HYPERPARAMS
            params = {}
            specs = get_hyperparams(algorithm)
            if specs:
                with st.expander("Advanced hyperparameters"):
                    for pname, spec in specs.items():
                        key = f"hp_{task}_{algorithm}_{pname}"
                        help_text = spec.get("help")
                        if spec["type"] == "int":
                            params[pname] = st.slider(
                                pname, spec["min"], spec["max"], spec["default"], key=key, help=help_text
                            )
                        elif spec["type"] == "choice":
                            options = spec["options"]
                            params[pname] = st.selectbox(
                                pname, options, index=options.index(spec["default"]),
                                key=key, help=help_text,
                            )
                        else:  # "layers"
                            params[pname] = st.text_input(pname, spec["default"], key=key, help=help_text)

            if algorithm == "Linear Regression" and split_ready:
                n_features = X_train.shape[1]
                st.info(
                    "Simple linear regression (1 feature)." if n_features == 1
                    else f"Multiple linear regression ({n_features} features)."
                )

            # ---- 4. options + training
            use_cv = st.checkbox("Also run k-fold cross-validation on the train set")
            folds = st.slider("Folds", 2, 10, 5) if use_cv else 5
    if split_ready:
        with st.container(border=True):
            st.subheader("Training data")
            target = st.session_state[state.TARGET]
            target_column, train_count, test_count = st.columns([1.25, 1, 1])
            target_column.metric("Target", str(target) if target is not None else "Target column")
            train_count.metric("Train rows", len(X_train), format="localized")
            test_count.metric("Test rows", len(X_test), format="localized")
            st.caption(f"{X_train.shape[1]} features · Split {st.session_state[state.SPLIT_ID] or 'current'}")
    else:
        df = state.get_df()
        if df is None:
            empty_state("No dataset loaded", "Choose an import method in the Data menu to start training.")
        else:
            with st.expander("Prepare training data", expanded=True):
                if target_problem:
                    st.warning(target_problem)
                st.caption("Choose a target and create a train/test split to enable training.")
                if render_training_split(df, task=task):
                    st.rerun()

    train = st.button("Train model", key="train_model", type="primary", disabled=not split_ready)
    training_feedback = st.empty()

    if train:
        with output_panel():
            try:
                pipeline = build_pipeline(task, algorithm, params, X=X_train)
                with st.status("Training model", expanded=True) as training:
                    st.write("Fitting the preprocessing and estimator on the training rows.")
                    results = train_and_evaluate(
                        pipeline, X_train, y_train, X_test, y_test, task
                    )
                    cv_result = None
                    st.write("Evaluating the model and baseline on the held-out test rows.")
                    baseline = evaluate_baseline(task, y_train, y_test)
                    if use_cv:
                        training.update(label="Running cross-validation")
                        st.write(f"Running {folds} validation folds on the training rows.")
                        cv_result = evaluate_cross_validation(
                            build_pipeline(task, algorithm, params, X=X_train),
                            X_train, y_train, cv=folds,
                        )
                    training.update(label="Training and evaluation complete", state="complete", expanded=False)
            except Exception as error:  # show a readable message instead of a traceback
                state.log_event("ML", f"Training failed · {error}", level="Error")
                training_feedback.error("Training could not finish. See Output for details.")
                st.error(f"Training failed: {error}")
                st.stop()

            st.session_state[state.TASK] = task
            st.session_state[state.MODEL] = pipeline
            st.session_state[state.MODEL_TASK] = task
            st.session_state[state.MODEL_NAME] = algorithm
            st.session_state[state.METRICS] = results["test"]  # read by the Results page
            st.session_state[state.CV_RESULT] = cv_result
            st.session_state[state.RUNS][run_label(algorithm, params)] = {
                "task": task,
                "metrics": scalar_metrics(results["test"]),
            }

            state.record_experiment(
                algorithm, params, task, scalar_metrics(results["test"]),
                baseline=baseline, validation=cv_result,
            )
            training_feedback.success(f"{algorithm} trained successfully. Results are in Output.")

            rows = {
                metric: {"Train": results["train"][metric], "Test": value}
                for metric, value in results["test"].items()
                if metric != "Confusion Matrix"
            }
            st.table(pd.DataFrame(rows).T.round(4))

            main = "Accuracy" if task == "classification" else "R2"
            if results["train"][main] - results["test"][main] > 0.15:
                st.warning(
                    f"Train {main} is much higher than test {main}: the model is "
                    "probably overfitting. Try a simpler setting."
                )
            if cv_result:
                st.write(
                    f"Cross-validation ({folds} folds): "
                    f"mean = {cv_result['Mean']:.4f}, std = {cv_result['Std']:.4f}"
                )
            for plot_name in available_model_plots(pipeline):
                with st.expander(plot_name, expanded=True):
                    show_figure(MODEL_PLOTS[plot_name](pipeline), plot_name)
    elif st.session_state[state.MODEL] is not None:
        with output_panel():
            st.info(
                f"A {st.session_state[state.MODEL_NAME]} model is already trained. "
                "Train again to replace it."
            )

    if st.session_state[state.MODEL] is not None:
        next_step("pages/5_Results.py", "Continue to Results")
