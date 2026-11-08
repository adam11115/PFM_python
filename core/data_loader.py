"""Data loading: files provided by the user and built-in sample datasets.

This module contains no user-interface code. The Streamlit pages call these
functions and display the result.
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".json")


# ---------------------------------------------------------------------------
# - Import a file (CSV / Excel / JSON)
# ---------------------------------------------------------------------------
def load_file(file) -> pd.DataFrame:
    """Load a dataset from a file path or an uploaded file object.

    Args:
        file: a path (str or Path) or a file-like object with a ``name``
            attribute (for example a Streamlit ``UploadedFile``).

    Returns:
        The dataset as a pandas DataFrame.

    Raises:
        ValueError: if the extension is not supported, the file cannot be
            decoded, or the file contains no data.
    """
    name = getattr(file, "name", str(file))
    extension = Path(name).suffix.lower()

    if extension == ".csv":
        df = _read_csv(file)
    elif extension == ".xlsx":
        df = pd.read_excel(file)
    elif extension == ".json":
        df = pd.read_json(file)
    else:
        raise ValueError(
            f"Unsupported file type '{extension}'. "
            f"Supported types: {', '.join(SUPPORTED_EXTENSIONS)}."
        )

    if df.empty:
        raise ValueError("The file contains no data.")
    return df


def _read_csv(file) -> pd.DataFrame:
    """Read a CSV, guessing the separator and trying several encodings."""
    for encoding in ("utf-8", "latin-1"):
        if hasattr(file, "seek"):
            file.seek(0)  # go back to the start before each attempt
        try:
            return pd.read_csv(file, sep=None, engine="python", encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode the CSV file.")


# ---------------------------------------------------------------------------
# - Built-in sample datasets
# ---------------------------------------------------------------------------
def list_samples() -> list[str]:
    """Return the names of the available sample datasets."""
    return [
        "iris",
        "wine",
        "breast_cancer",
        "diabetes",
        "california_housing",
        "titanic",
    ]


def load_sample(name: str) -> tuple[pd.DataFrame, str]:
    """Load a sample dataset.

    Args:
        name: one of the names returned by :func:`list_samples`.

    Returns:
        A tuple ``(dataframe, suggested_target_column)``.

    Raises:
        ValueError: if the name is unknown.

    Note:
        ``california_housing`` and ``titanic`` are downloaded the first time
        (internet connection needed); the other datasets work offline.
    """
    from sklearn import datasets

    if name == "iris":
        return datasets.load_iris(as_frame=True).frame, "target"
    if name == "wine":
        return datasets.load_wine(as_frame=True).frame, "target"
    if name == "breast_cancer":
        return datasets.load_breast_cancer(as_frame=True).frame, "target"
    if name == "diabetes":
        return datasets.load_diabetes(as_frame=True).frame, "target"
    if name == "california_housing":
        return datasets.fetch_california_housing(as_frame=True).frame, "MedHouseVal"
    if name == "titanic":
        df = datasets.fetch_openml(
    "titanic", version=1, as_frame=True, parser="liac-arff").frame
        # 'boat' and 'body' reveal the answer, so we remove them.
        df = df.drop(columns=["boat", "body"])
        # Categorical dtype causes problems when filling missing values.
        categorical = df.select_dtypes("category").columns
        df = df.astype({column: "object" for column in categorical})
        return df, "survived"

    raise ValueError(f"Unknown sample dataset '{name}'. Choose from: {list_samples()}")