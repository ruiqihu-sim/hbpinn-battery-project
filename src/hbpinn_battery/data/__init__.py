"""Clean, leak-free data loading, protocol metadata, QC cleaning, and diagnostics."""

from .cleaning import CleaningConfig, CleanedDataset, clean_nasa_dataset
from .diagnostics import generate_cleaning_diagnostics
from .loader import (
    find_mat_files,
    load_mat_file,
    matlab_array_to_1d,
    matlab_real_scalar,
    matlab_string_to_python,
    matlab_time_to_timestamp,
)
from .protocol import (
    NASA_SET5_PROTOCOLS,
    BatteryProtocol,
    get_battery_protocol,
    list_protocol_groups,
)

__all__ = [
    "BatteryProtocol",
    "CleaningConfig",
    "CleanedDataset",
    "NASA_SET5_PROTOCOLS",
    "clean_nasa_dataset",
    "find_mat_files",
    "generate_cleaning_diagnostics",
    "get_battery_protocol",
    "list_protocol_groups",
    "load_mat_file",
    "matlab_array_to_1d",
    "matlab_real_scalar",
    "matlab_string_to_python",
    "matlab_time_to_timestamp",
]
