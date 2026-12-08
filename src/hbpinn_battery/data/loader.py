"""MATLAB .mat file discovery, loading, and safe type conversions."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io


def find_mat_files(data_dir: str | Path) -> list[Path]:
    """Find all MATLAB ``.mat`` files inside ``data_dir``, sorted by filename."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")
    return sorted(data_dir.rglob("*.mat"), key=lambda p: (p.stem, str(p)))


def load_mat_file(file_path: str | Path) -> dict:
    """Load one NASA battery ``.mat`` file."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"MAT file does not exist: {file_path}")
    return scipy.io.loadmat(file_path)


def matlab_string_to_python(value) -> str:
    """Convert a MATLAB character array loaded by SciPy into a stripped string."""
    if hasattr(value, "squeeze"):
        value = value.squeeze()
    if hasattr(value, "size") and value.size == 1:
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8").strip()
    if isinstance(value, str):
        return value.strip()
    if hasattr(value, "ravel"):
        return "".join(str(item) for item in value.ravel()).strip()
    return str(value).strip()


def matlab_array_to_1d(value, dtype=float) -> np.ndarray:
    """Convert a MATLAB numeric array into a clean 1D real NumPy array."""
    arr = np.asarray(value).squeeze()
    if arr.size == 0:
        return np.array([], dtype=dtype)
    arr = np.atleast_1d(arr)
    if np.iscomplexobj(arr):
        arr = np.real(arr)
    return arr.astype(dtype, copy=False)


def matlab_real_scalar(value) -> float:
    """Extract a finite real float scalar from a MATLAB array, or NaN if empty/invalid."""
    arr = np.asarray(value).squeeze()
    if arr.size == 0:
        return float("nan")
    scalar = arr.item() if arr.size == 1 else arr.ravel()[0]
    val = float(np.real(scalar))
    return val if np.isfinite(val) else float("nan")


def matlab_time_to_timestamp(value) -> pd.Timestamp:
    """Convert a 6-element MATLAB date vector ``[Y, M, D, h, m, s]`` to ``pd.Timestamp``."""
    vec = matlab_array_to_1d(value, dtype=float)
    if vec.size < 6 or not np.all(np.isfinite(vec[:6])):
        return pd.NaT
    year, month, day, hour, minute = (int(round(x)) for x in vec[:5])
    sec_float = float(vec[5])
    sec_int = int(np.floor(sec_float))
    microsecond = int(round((sec_float - sec_int) * 1_000_000))
    if microsecond >= 1_000_000:
        sec_int += 1
        microsecond -= 1_000_000
    if sec_int >= 60:
        base = pd.Timestamp(datetime(year, month, day, hour, minute, 0))
        return base + pd.to_timedelta(sec_int, unit="s") + pd.to_timedelta(microsecond, unit="us")
    return pd.Timestamp(datetime(year, month, day, hour, minute, sec_int, microsecond))
