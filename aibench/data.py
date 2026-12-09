"""UCI HAR dataset: download, parse, cache and integrity check.

Dataset: "Human Activity Recognition Using Smartphones" (Anguita et al., ESANN 2013).
It is distributed by the UCI repository (id 240), by OpenML (data_id 1478, "har")
and by Kaggle ("uciml/human-activity-recognition-with-smartphones").

Each sample is a 2.56 s window of waist-mounted smartphone accelerometer and
gyroscope signals (50 Hz), summarised by 561 time/frequency-domain features.
Six classes: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING.

We keep the ORIGINAL subject-independent split: 21 volunteers for training
(7,352 windows) and 9 different volunteers for testing (2,947 windows), so the
test score measures generalisation to people the model has never seen.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import tempfile
import urllib.request
import warnings
import zipfile

import numpy as np

# Download sources, tried in order. The archive is identical in all of them;
# the parsed arrays are verified against EXPECTED_SHA256 below.
UCI_ZIP_URLS = [
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
]
GITHUB_MIRROR = (
    "https://raw.githubusercontent.com/srvds/Human-Activity-Recognition/"
    "master/UCI_HAR_Dataset"
)
REQUIRED_FILES = [
    "features.txt",
    "activity_labels.txt",
    "train/X_train.txt",
    "train/y_train.txt",
    "train/subject_train.txt",
    "test/X_test.txt",
    "test/y_test.txt",
    "test/subject_test.txt",
]

# SHA-256 of the parsed arrays (X_train, y_train, X_test, y_test as little-endian
# float64/int64). Independent of the download source and of text formatting.
EXPECTED_SHA256 = "7d4d13d212f90fc802b3c16f0dd19d9e20a82fb3aa4f17bb0a58e262adbe3f94"

CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]


# ---------------------------------------------------------------------------
# Locating / downloading the raw files
# ---------------------------------------------------------------------------
def find_root(path: str) -> str | None:
    """Return the folder under `path` that contains train/X_train.txt, if any."""
    if not path or not os.path.isdir(path):
        return None
    for dirpath, _dirnames, filenames in os.walk(path):
        if "X_train.txt" in filenames and os.path.basename(dirpath) == "train":
            root = os.path.dirname(dirpath)
            if all(os.path.isfile(os.path.join(root, f)) for f in REQUIRED_FILES):
                return root
    return None


def _extract_zip_recursive(data: bytes, dest: str) -> None:
    """Extract a zip; if it contains another zip (UCI 'static' archive), extract that too."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in zf.namelist():
            # refuse absolute paths / path traversal
            target = os.path.realpath(os.path.join(dest, member))
            if not target.startswith(os.path.realpath(dest)):
                continue
            if member.endswith(".zip"):
                _extract_zip_recursive(zf.read(member), dest)
            elif not member.endswith("/") and "__MACOSX" not in member:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "wb") as fh:
                    fh.write(zf.read(member))


def download(dest: str, timeout: int = 120) -> str:
    """Download the dataset into `dest` and return the folder with the files."""
    os.makedirs(dest, exist_ok=True)
    for url in UCI_ZIP_URLS:
        try:
            print(f"[data] downloading {url}")
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                payload = resp.read()
            _extract_zip_recursive(payload, dest)
            root = find_root(dest)
            if root:
                return root
        except Exception as exc:  # network errors, bad archive ...
            print(f"[data]   failed: {exc}")
    # Fallback: file-by-file from a public GitHub mirror of the same archive
    root = os.path.join(dest, "UCI_HAR_Dataset")
    print(f"[data] downloading from GitHub mirror {GITHUB_MIRROR}")
    for rel in REQUIRED_FILES:
        os.makedirs(os.path.dirname(os.path.join(root, rel)) or root, exist_ok=True)
        with urllib.request.urlopen(f"{GITHUB_MIRROR}/{rel}", timeout=timeout) as resp:
            with open(os.path.join(root, rel), "wb") as fh:
                shutil.copyfileobj(resp, fh)
    return root


# ---------------------------------------------------------------------------
# Parsing, fingerprinting and caching
# ---------------------------------------------------------------------------
def parse(root: str) -> dict:
    """Parse the whitespace-separated text files into numpy arrays."""
    def txt(rel, dtype):
        return np.loadtxt(os.path.join(root, rel), dtype=dtype)

    features = []
    with open(os.path.join(root, "features.txt"), encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                features.append(parts[1])
    return {
        "X_train": txt("train/X_train.txt", np.float64),
        "y_train": txt("train/y_train.txt", np.int64),
        "s_train": txt("train/subject_train.txt", np.int64),
        "X_test": txt("test/X_test.txt", np.float64),
        "y_test": txt("test/y_test.txt", np.int64),
        "s_test": txt("test/subject_test.txt", np.int64),
        "feature_names": np.array(features),
    }


def fingerprint(d: dict) -> str:
    h = hashlib.sha256()
    for key in ("X_train", "y_train", "X_test", "y_test"):
        arr = np.ascontiguousarray(d[key])
        arr = arr.astype("<f8") if arr.dtype.kind == "f" else arr.astype("<i8")
        h.update(arr.tobytes())
    return h.hexdigest()


def check(d: dict) -> None:
    """Sanity checks that hold for the official UCI HAR split."""
    assert d["X_train"].shape == (7352, 561), d["X_train"].shape
    assert d["X_test"].shape == (2947, 561), d["X_test"].shape
    assert set(np.unique(d["y_train"])) == set(range(1, 7))
    assert len(np.unique(d["s_train"])) == 21 and len(np.unique(d["s_test"])) == 9
    assert not set(np.unique(d["s_train"])) & set(np.unique(d["s_test"])), "subject leakage"
    fp = fingerprint(d)
    if EXPECTED_SHA256 not in ("", "FILLED_IN_BELOW") and fp != EXPECTED_SHA256:
        warnings.warn(
            "UCI HAR arrays differ from the reference fingerprint used in the paper "
            f"({fp[:12]}... vs {EXPECTED_SHA256[:12]}...). Results may not be comparable."
        )


def load(data_dir: str | None = None, cache_path: str | None = None) -> dict:
    """Load the dataset (from cache, local folder or download) and verify it.

    Returns a dict with X_train, y_train, s_train, X_test, y_test, s_test,
    feature_names. Labels are 1..6 as in the original files.
    """
    if cache_path and os.path.isfile(cache_path):
        with np.load(cache_path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        check(d)
        return d

    root = find_root(data_dir) if data_dir else None
    if root is None:
        dest = data_dir or os.path.join(tempfile.gettempdir(), "uci_har")
        root = download(dest)
    d = parse(root)
    check(d)
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        np.savez(cache_path, **d)
    return d


def describe(d: dict) -> dict:
    """Dataset facts reported in the paper (Table: dataset characteristics)."""
    counts_tr = np.bincount(d["y_train"])[1:]
    counts_te = np.bincount(d["y_test"])[1:]
    return {
        "name": "UCI HAR (Human Activity Recognition Using Smartphones)",
        "openml_id": 1478,
        "uci_id": 240,
        "n_train": int(d["X_train"].shape[0]),
        "n_test": int(d["X_test"].shape[0]),
        "n_features": int(d["X_train"].shape[1]),
        "n_classes": int(len(counts_tr)),
        "classes": CLASS_NAMES,
        "train_class_counts": counts_tr.tolist(),
        "test_class_counts": counts_te.tolist(),
        "n_subjects_train": int(len(np.unique(d["s_train"]))),
        "n_subjects_test": int(len(np.unique(d["s_test"]))),
        "feature_range": [float(d["X_train"].min()), float(d["X_train"].max())],
        "train_matrix_MB": d["X_train"].nbytes / 2**20,
        "fingerprint_sha256": fingerprint(d),
    }
