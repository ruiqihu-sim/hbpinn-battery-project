import hbpinn_battery
from hbpinn_battery import (
    BatteryProtocol,
    CleaningConfig,
    CleanedDataset,
    clean_nasa_dataset,
    find_mat_files,
    get_battery_protocol,
    mae,
    rmse,
)


def test_package_version_and_exports():
    assert hbpinn_battery.__version__ == "0.2.0"
    assert callable(clean_nasa_dataset)
    assert callable(find_mat_files)
    assert callable(get_battery_protocol)
    assert callable(mae)
    assert callable(rmse)
    assert BatteryProtocol is not None
    assert CleaningConfig is not None
    assert CleanedDataset is not None
