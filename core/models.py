"""Model factory: algorithm name -> scikit-learn pipeline (US14 to US21, US23).

This module contains no user-interface code. The Streamlit page calls these
functions and displays the result.

Typical use::

    pipe = build_pipeline("classification", "KNN", {"n_neighbors": 7}, X=X_train)
    results = train_and_evaluate(pipe, X_train, y_train, X_test, y_test,
                                 "classification")

Every model is wrapped in a ``Pipeline`` ``[prep -> (poly) -> model]`` so the
imputers, encoders and scalers are learned from the TRAIN data only (no data
leakage), and the same pipeline can be saved with joblib and reused to
predict on new data (US35, US37).
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from core.evaluation import evaluate_classification, evaluate_regression
from core.preprocessing import split_columns

RANDOM_STATE = 42

# task -> {display name: scikit-learn class}
MODELS = {
    "classification": {
        "Logistic Regression": LogisticRegression,
        "KNN": KNeighborsClassifier,
        "Decision Tree": DecisionTreeClassifier,
        "Random Forest": RandomForestClassifier,
        "Naive Bayes": GaussianNB,
        "SVM": SVC,
        "Neural Network": MLPClassifier,
    },
    "regression": {
        "Linear Regression": LinearRegression,
        "Polynomial Regression": LinearRegression,  # + PolynomialFeatures
        "KNN": KNeighborsRegressor,
        "Decision Tree": DecisionTreeRegressor,
        "Random Forest": RandomForestRegressor,
        "SVR": SVR,
        "Neural Network": MLPRegressor,
    },
}

# Algorithms whose result depends on the scale of the features.
NEEDS_SCALING = {
    "Polynomial Regression",
    "Logistic Regression",
    "KNN",
    "SVM",
    "SVR",
    "Neural Network",
}

_C = {
    "type": "choice",
    "options": [0.01, 0.1, 1.0, 10.0, 100.0],
    "default": 1.0,
    "help": "Inverse regularization strength: smaller means stronger regularization.",
}

# Hyperparameters described as data: the UI builds its form from this dict.
# Types: "int" (min, max), "choice" (options), "layers" (text like "100,50").
HYPERPARAMS = {
    "Linear Regression": {},
    "Polynomial Regression": {
        "degree": {
            "type": "int", "min": 1, "max": 6, "default": 2,
            "help": "Highest power of the features. A high degree overfits.",
        },
    },
    "Logistic Regression": {
        "C": _C,
        "max_iter": {"type": "int", "min": 100, "max": 5000, "default": 1000,
                     "help": "Maximum number of solver iterations."},
    },
    "KNN": {
        "n_neighbors": {"type": "int", "min": 1, "max": 50, "default": 5,
                        "help": "Number of closest training points that vote."},
        "weights": {"type": "choice", "options": ["uniform", "distance"],
                    "default": "uniform",
                    "help": "'distance' gives closer neighbours more weight."},
        "metric": {"type": "choice", "options": ["euclidean", "manhattan"],
                   "default": "euclidean", "help": "How distance is measured."},
    },
    "Decision Tree": {
        "max_depth": {"type": "int", "min": 1, "max": 30, "default": 5,
                      "help": "Maximum depth. Too deep means overfitting."},
        "min_samples_split": {"type": "int", "min": 2, "max": 50, "default": 2,
                              "help": "Minimum samples needed to split a node."},
    },
    "Random Forest": {
        "n_estimators": {"type": "int", "min": 10, "max": 500, "default": 100,
                         "help": "Number of trees."},
        "max_depth": {"type": "int", "min": 1, "max": 30, "default": 10,
                      "help": "Maximum depth of each tree."},
    },
    "Naive Bayes": {
        "var_smoothing": {"type": "choice",
                          "options": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5],
                          "default": 1e-9,
                          "help": "Variance added for numerical stability."},
    },
    "SVM": {
        "kernel": {"type": "choice", "options": ["rbf", "linear", "poly"],
                   "default": "rbf", "help": "Shape of the decision boundary."},
        "C": _C,
        "gamma": {"type": "choice", "options": ["scale", "auto"],
                  "default": "scale", "help": "Reach of a single training point."},
    },
    "Neural Network": {
        "hidden_layer_sizes": {"type": "layers", "default": "100",
                               "help": "Neurons per hidden layer, e.g. 100 or 64,32."},
        "activation": {"type": "choice", "options": ["relu", "tanh", "logistic"],
                       "default": "relu", "help": "Activation function."},
        "learning_rate_init": {"type": "choice",
                               "options": [0.0001, 0.001, 0.01, 0.1],
                               "default": 0.001, "help": "Size of each update step."},
        "max_iter": {"type": "int", "min": 100, "max": 2000, "default": 500,
                     "help": "Maximum number of epochs."},
    },
}
HYPERPARAMS["SVR"] = HYPERPARAMS["SVM"]

# One-liners for the in-app help (US39).
DESCRIPTIONS = {
    "Linear Regression": "Fits the straight line (or hyperplane) that minimizes squared errors. One feature = simple regression, several = multiple regression.",
    "Polynomial Regression": "Adds powers of the features (x², x³...) then fits a linear model, so it can learn curves.",
    "Logistic Regression": "Applies a sigmoid to a linear score to output a probability between 0 and 1.",
    "KNN": "Predicts from the k closest training points.",
    "Decision Tree": "Asks a sequence of yes/no questions on features to split the data into pure groups.",
    "Random Forest": "Trains many trees on random subsets of data and features, then votes or averages.",
    "Naive Bayes": "Uses Bayes' theorem with the 'naive' assumption that features are independent.",
    "SVM": "Finds the boundary with the largest margin between classes; kernels allow curved boundaries.",
    "SVR": "Support Vector Machine for regression: fits a tube around the data.",
    "Neural Network": "Layers of connected neurons trained by backpropagation and gradient descent.",
}


# ------------------------------------------------------------ catalogue
def list_algorithms(task: str) -> list[str]:
    """Return the algorithm names available for a task.

    Raises:
        ValueError: for an unknown task.
    """
    if task not in MODELS:
        raise ValueError(
            f"Unknown task '{task}'. Choose from: {', '.join(MODELS)}."
        )
    return list(MODELS[task])


def get_hyperparams(name: str) -> dict:
    """Return the hyperparameter specs of an algorithm (empty if none)."""
    return HYPERPARAMS.get(name, {})


def default_params(name: str) -> dict:
    """Return ``{hyperparameter: default value}`` for an algorithm."""
    return {p: spec["default"] for p, spec in get_hyperparams(name).items()}


def needs_scaling(name: str) -> bool:
    """Return True if the algorithm needs scaled features."""
    return name in NEEDS_SCALING


# ---------------------------------------------------------- validation
def _parse_layers(value) -> tuple[int, ...]:
    """Turn ``"100, 50"`` into ``(100, 50)``."""
    try:
        sizes = tuple(int(p) for p in str(value).replace(" ", "").split(",") if p)
    except ValueError:
        raise ValueError(
            "hidden_layer_sizes must be whole numbers separated by commas, "
            "e.g. 100 or 64,32."
        ) from None
    if not sizes or any(size < 1 for size in sizes):
        raise ValueError("hidden_layer_sizes needs at least one positive number.")
    return sizes


def _prepare_params(name: str, params: dict | None) -> dict:
    """Validate user values, fill defaults and convert types.

    Raises:
        ValueError: for an unknown hyperparameter, an out-of-range integer, a
            choice not in the options, or invalid layer sizes.
    """
    specs = get_hyperparams(name)
    params = dict(params or {})
    unknown = set(params) - set(specs)
    if unknown:
        raise ValueError(
            f"Unknown hyperparameter(s) for {name}: {sorted(unknown)}."
        )
    clean = {}
    for pname, spec in specs.items():
        value = params.get(pname, spec["default"])
        if spec["type"] == "int":
            try:
                value = int(value)
            except (TypeError, ValueError):
                raise ValueError(f"'{pname}' must be an integer.") from None
            if not spec["min"] <= value <= spec["max"]:
                raise ValueError(
                    f"'{pname}' must be between {spec['min']} and {spec['max']}."
                )
        elif spec["type"] == "choice":
            if value not in spec["options"]:
                raise ValueError(
                    f"'{pname}' must be one of {spec['options']}, got {value!r}."
                )
        elif spec["type"] == "layers":
            value = _parse_layers(value)
        clean[pname] = value
    return clean


# ------------------------------------------------------------- builders
def build_estimator(task: str, name: str, params: dict | None = None):
    """Return an unfitted scikit-learn estimator (without preprocessing).

    Args:
        task: ``"classification"`` or ``"regression"``.
        name: an algorithm name from :func:`list_algorithms`.
        params: hyperparameters (missing ones use the defaults).

    Raises:
        ValueError: for an unknown task or algorithm, or invalid params.
    """
    algorithms = list_algorithms(task)
    if name not in algorithms:
        raise ValueError(
            f"'{name}' is not available for {task}. "
            f"Choose from: {', '.join(algorithms)}."
        )
    clean = _prepare_params(name, params)
    clean.pop("degree", None)  # handled by PolynomialFeatures, not the model
    model_class = MODELS[task][name]
    if "random_state" in model_class().get_params():
        clean["random_state"] = RANDOM_STATE
    return model_class(**clean)


def default_preprocessor(X: pd.DataFrame, scale: bool) -> ColumnTransformer:
    """Build a safe preprocessor when the user configured none.

    Numeric columns: median imputation (+ standard scaling if ``scale``).
    Text/category columns: most-frequent imputation + one-hot encoding.
    Everything is learned from the data given to ``fit`` only.

    Raises:
        ValueError: if ``X`` has no column.
    """
    numeric, categorical = split_columns(X)
    transformers = []
    if numeric:
        steps = [("impute", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(steps), numeric))
    if categorical:
        steps = [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("cat", Pipeline(steps), categorical))
    if not transformers:
        raise ValueError("There is no feature column to train on.")
    return ColumnTransformer(transformers, remainder="drop",
                             verbose_feature_names_out=False)


def build_pipeline(
    task: str,
    name: str,
    params: dict | None = None,
    X: pd.DataFrame | None = None,
    preprocessor=None,
) -> Pipeline:
    """Build an unfitted ``Pipeline`` for an algorithm.

    Args:
        task: ``"classification"`` or ``"regression"``.
        name: algorithm name.
        params: hyperparameters.
        X: the training features (only column names/dtypes are read). Needed
            when ``preprocessor`` is None.
        preprocessor: optional unfitted preprocessor, for example the result
            of ``core.preprocessing.build_preprocessor``. If None, a default
            one is built, with scaling only for algorithms that need it.

    Returns:
        ``Pipeline([("prep", ...), ("poly", ...)?, ("model", ...)])``.

    Raises:
        ValueError: for invalid inputs (see :func:`build_estimator`), or if
            both ``X`` and ``preprocessor`` are None.
    """
    estimator = build_estimator(task, name, params)
    if preprocessor is None:
        if X is None:
            raise ValueError("Give X or a preprocessor to build the pipeline.")
        preprocessor = default_preprocessor(X, scale=needs_scaling(name))

    steps = [("prep", preprocessor)]
    if name == "Polynomial Regression":
        degree = _prepare_params(name, params)["degree"]
        steps.append(("poly", PolynomialFeatures(degree=degree, include_bias=False)))
    steps.append(("model", estimator))
    return Pipeline(steps)


def train_and_evaluate(pipeline, X_train, y_train, X_test, y_test, task: str) -> dict:
    """Fit the pipeline on the train set and score train AND test sets.

    Comparing both scores shows overfitting (high train, low test).

    Returns:
        ``{"train": metrics, "test": metrics}`` where ``metrics`` is the dict
        returned by ``evaluate_classification`` or ``evaluate_regression``.
        The pipeline is fitted in place.

    Raises:
        ValueError: for an unknown task.
    """
    if task == "classification":
        evaluate = evaluate_classification
    elif task == "regression":
        evaluate = evaluate_regression
    else:
        raise ValueError("task must be 'classification' or 'regression'.")

    pipeline.fit(X_train, y_train)
    return {
        "train": evaluate(y_train, pipeline.predict(X_train)),
        "test": evaluate(y_test, pipeline.predict(X_test)),
    }

def run_label(algorithm: str, params: dict | None = None) -> str:
    """Readable name of a training run, e.g. ``KNN (n_neighbors=5)``."""
    if not params:
        return algorithm
    settings = ", ".join(f"{key}={value}" for key, value in params.items())
    return f"{algorithm} ({settings})"


def scalar_metrics(metrics: dict) -> dict[str, float]:
    """Keep only the single-number metrics (drops the confusion matrix)."""
    return {
        name: float(value)
        for name, value in metrics.items()
        if isinstance(value, (int, float))
    }