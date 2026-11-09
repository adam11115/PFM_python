"""Data loading: files provided by the user and built-in sample datasets.

This module contains no user-interface code. The Streamlit pages call these
functions and display the result.
"""

from __future__ import annotations

import io
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse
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

# ---------------------------------------------------------------------------
# US3 - Import from a platform (URL / OpenML)
# ---------------------------------------------------------------------------
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
DOWNLOAD_TIMEOUT = 30  # seconds


def load_from_url(
    url: str, file_type: str | None = None, timeout: float = DOWNLOAD_TIMEOUT
) -> pd.DataFrame:
    """Download a dataset from a web link (CSV, Excel or JSON).

    Args:
        url: a link starting with ``http://`` or ``https://``. The file type
            is read from the end of the link (``.csv``, ``.xlsx``, ``.json``);
            anything after a ``?`` is ignored.
        file_type: the file type (``"csv"``, ``"xlsx"`` or ``"json"``), only
            needed when the link has no recognizable extension.
        timeout: the maximum waiting time, in seconds.

    Returns:
        The dataset as a pandas DataFrame.

    Raises:
        ValueError: if the link is not http(s), the file type is unknown or
            unsupported, the download fails (unreachable server, error
            answered by the server, timeout), the file is larger than
            ``MAX_DOWNLOAD_BYTES`` or it contains no data.
    """
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("The URL must start with http:// or https://.")

    if file_type is not None:
        extension = "." + file_type.lower().lstrip(".")
    else:
        extension = Path(parsed.path).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "Cannot tell the file type from the URL. Use a link ending with "
            f"{', '.join(SUPPORTED_EXTENSIONS)}, or give file_type "
            "('csv', 'xlsx' or 'json')."
        )

    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (ML-Analysis-App)"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content = response.read(MAX_DOWNLOAD_BYTES + 1)
    except urllib.error.HTTPError as error:
        raise ValueError(
            f"Could not download the file: the server answered {error.code}."
        ) from error
    except OSError as error:  # unreachable server, timeout...
        reason = getattr(error, "reason", error)
        raise ValueError(f"Could not download the file: {reason}.") from error

    if len(content) > MAX_DOWNLOAD_BYTES:
        raise ValueError(
            f"The file is larger than {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB."
        )

    # Reuse load_file: it only needs an object with a ``name`` ending with the
    # right extension.
    buffer = io.BytesIO(content)
    buffer.name = f"download{extension}"
    return load_file(buffer)


def load_openml(
    dataset: str | int, version: int | str = "active"
) -> tuple[pd.DataFrame, str | None]:
    """Load a dataset from the OpenML platform.

    Args:
        dataset: the dataset name (``"titanic"``) or its numeric id
            (``40945``, or ``"40945"``).
        version: the version to use with a name. ``"active"`` (default) takes
            the first active version. Ignored when an id is given.

    Returns:
        A tuple ``(dataframe, target_column)``. ``target_column`` is the
        target indicated by OpenML, or None if there is none.

    Raises:
        ValueError: if no name or id is given, the dataset is not found or
            the download fails.

    Note:
        An internet connection is needed the first time; the dataset is then
        cached on the computer. Category columns are converted to text.
    """
    from sklearn import datasets

    if isinstance(dataset, str):
        dataset = dataset.strip()
    if dataset is None or dataset == "":
        raise ValueError("Give an OpenML dataset name or id.")

    if isinstance(dataset, int) or (isinstance(dataset, str) and dataset.isdigit()):
        kwargs = {"data_id": int(dataset)}
    else:
        kwargs = {"name": dataset, "version": version}

    try:
        # "liac-arff" avoids a pandas/scikit-learn parsing bug seen on Titanic.
        bunch = datasets.fetch_openml(as_frame=True, parser="liac-arff", **kwargs)
    except (OSError, ValueError) as error:
        raise ValueError(
            f"Could not load the OpenML dataset '{dataset}': {error}"
        ) from error

    df = bunch.frame
    categorical = df.select_dtypes("category").columns
    df = df.astype({column: "object" for column in categorical})

    target_names = getattr(bunch, "target_names", None) or []
    target = target_names[0] if target_names else None
    return df, target