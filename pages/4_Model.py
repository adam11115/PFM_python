"""Model page: choose an algorithm, set hyperparameters, train (US14 to US23).

Only UI code lives here. All ML logic is in core/models.py.
Reads the split made on the Preprocess page (state.X_TRAIN, ...).
"""

import pandas as pd
import streamlit as st


from components.clustering_section import render_clustering_section
from core import state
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
from core.ui import next_step, page_header, pipeline_tracker, setup_page

state.init_state()
setup_page("Model", icon="model")
page_header(
    "model",
    "Model",
    "Pick an algorithm, tune it and train it.",
)
pipeline_tracker()

X_train = st.session_state[state.X_TRAIN]
X_test = st.session_state[state.X_TEST]
y_train = st.session_state[state.Y_TRAIN]
y_test = st.session_state[state.Y_TEST]

# ---- 1. task (auto-detected, the user can correct it)
TASKS = ["classification", "regression", "clustering"]
suggested = st.session_state[state.TASK]
if suggested not in TASKS:
    if y_train is not None:
        try:
            suggested = detect_task(y_train.to_frame(name="target"), "target")
        except ValueError:
            suggested = "classification"
    else:
        suggested = "classification"
task = st.radio(
    "Task",
    TASKS,
    index=TASKS.index(suggested),
    horizontal=True,
    help="Detected from the target column. Change it if the guess is wrong.",
)

if task == "clustering":
    render_clustering_section()
    if state.get_clustering() is not None:
        next_step("pages/5_Results.py", "Continue to Results")
    st.stop()

if X_train is None or X_test is None:
    st.warning(
        "No train/test split yet. Go to the Preprocess page, choose the target "
        "and the features, then split the data."
    )
    st.stop()

st.caption(
    f"Dataset: {state.get_source() or 'unnamed'} | "
    f"train: {len(X_train)} rows | test: {len(X_test)} rows | "
    f"{X_train.shape[1]} features"
)

# ---- 2. algorithm
algorithm = st.selectbox("Algorithm", list_algorithms(task))
st.caption(DESCRIPTIONS.get(algorithm, ""))

# ---- 3. hyperparameters: the form is generated from core.models.HYPERPARAMS
params = {}
specs = get_hyperparams(algorithm)
if specs:
    st.subheader("Hyperparameters")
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

if algorithm == "Linear Regression":
    n_features = X_train.shape[1]
    st.info(
        "Simple linear regression (1 feature)." if n_features == 1
        else f"Multiple linear regression ({n_features} features)."
    )

# ---- 4. options + training
use_cv = st.checkbox("Also run k-fold cross-validation on the train set")
folds = st.slider("Folds", 2, 10, 5) if use_cv else 5

if st.button("Train model", type="primary"):
    try:
        pipeline = build_pipeline(task, algorithm, params, X=X_train)
        with st.spinner("Training..."):
            results = train_and_evaluate(
                pipeline, X_train, y_train, X_test, y_test, task
            )
            cv_result = None
            if use_cv:
                cv_result = evaluate_cross_validation(
                    build_pipeline(task, algorithm, params, X=X_train),
                    X_train, y_train, cv=folds,
                )
    except Exception as error:  # show a readable message instead of a traceback
        st.error(f"Training failed: {error}")
        st.stop()

    st.session_state[state.TASK] = task
    st.session_state[state.MODEL] = pipeline
    st.session_state[state.MODEL_NAME] = algorithm
    st.session_state[state.METRICS] = results["test"]  # read by the Results page
    st.session_state[state.CV_RESULT] = cv_result
    st.session_state[state.RUNS][run_label(algorithm, params)] = {
        "task": task,
        "metrics": scalar_metrics(results["test"]),
    }

    st.success(f"{algorithm} trained. Details are on the Results page.")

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
            st.pyplot(MODEL_PLOTS[plot_name](pipeline))
elif st.session_state[state.MODEL] is not None:
    st.info(
        f"A {st.session_state[state.MODEL_NAME]} model is already trained. "
        "Train again to replace it."
    )

if st.session_state[state.MODEL] is not None:
    next_step("pages/5_Results.py", "Continue to Results")