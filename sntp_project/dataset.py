"""Read and validate the released files. Keep external IDs one-based."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "FakeNews_n_InfluentialNodesDetector-main" / "data"
COLUMNS = ("SourceID", "TargetID", "MessageID", "PeriodID", "Type")


@dataclass
class Dataset:
    vectors: np.ndarray
    labels: np.ndarray
    num_users: int
    sir: np.ndarray
    transactions: np.ndarray


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer_array(values, name, low, high):
    require(values.dtype.kind in "iuf" and np.isfinite(values).all(),
            f"{name} must contain finite numbers")
    require(np.equal(values, np.floor(values)).all() and
            np.all((low <= values) & (values <= high)),
            f"{name} must contain integers in [{low}, {high}]")
    return values.astype(np.int64, copy=False)


def load_data(directory):
    mat_path = directory / "Covid_Twitter_Data.mat"
    csv_path = directory / "transactions.csv"
    for path in (mat_path, csv_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    root = loadmat(mat_path, variable_names=["Dataset"], struct_as_record=False)["Dataset"].item()
    messages = root.Messages.item()
    x = messages.Vectors
    require(x.shape == (14300, 300) and x.dtype.kind in "iuf" and np.isfinite(x).all(),
            "Expected 14,300 finite 300-dimensional message vectors")
    require(messages.Labels.shape == (len(x), 1), "Expected one label per message")
    labels = integer_array(messages.Labels[:, 0], "Labels", 0, 1)
    require(np.min(np.bincount(labels, minlength=2)) >= 5, "Five folds require both classes")
    users = root.Network.item().NumUsers
    require(users.shape == (1, 1), "NumUsers must be a scalar")
    n = int(integer_array(users, "NumUsers", 300, np.iinfo(np.int32).max).item())
    sir = root.GroundTruth.item().SIR_Ranking
    require(sir.shape == (n, 1), "Expected one SIR ranking entry per user")
    sir = integer_array(sir[:, 0], "SIR_Ranking", 1, n)
    require(np.unique(sir[:300]).size == 300, "Duplicate user in the SIR top 300")
    require(np.unique(sir).size == n, "SIR_Ranking must be a permutation of user IDs")

    with csv_path.open(encoding="utf-8-sig", newline="") as src:
        header = next(csv.reader(src), [])
        require(len(header) == len(COLUMNS) and set(header) == set(COLUMNS),
                f"Expected transaction columns {COLUMNS}, found {header}")
        tx = np.loadtxt(src, delimiter=",", dtype=np.int64, converters=int, comments=None, ndmin=2)
    require(tx.shape == (267798, 5), "Expected 267,798 transactions with five columns")
    tx = tx[:, [header.index(name) for name in COLUMNS]]
    for index, high in enumerate((n, n, len(labels), 3, 2)):
        require(np.all((tx[:, index] >= 1) & (tx[:, index] <= high)),
                f"{COLUMNS[index]} outside [1, {high}]")
    return Dataset(x, labels, n, sir, tx)
