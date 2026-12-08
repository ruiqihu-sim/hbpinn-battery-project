"""Unit, QC, objective-admission, and anti-leakage tests for the strict v2 cleaning pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io

from hbpinn_battery.data import (
    NASA_SET5_PROTOCOLS,
    CleaningConfig,
    clean_nasa_dataset,
    generate_cleaning_diagnostics,
    get_battery_protocol,
    list_protocol_groups,
    matlab_array_to_1d,
    matlab_real_scalar,
    matlab_string_to_python,
    matlab_time_to_timestamp,
)
from hbpinn_battery.data.cleaning import (
    integrate_discharge_profile,
    trim_discharge_curve,
)


def _make_discharge_cycle(
    t_vec,
    cap,
    n_steps=20,
    duration_s=1900.0,
    current_a=-2.0,
    v_start=4.2,
    v_end=2.7,
    ambient_temp=24.0,
    add_ocv_tail=True,
    pulsed=False,
):
    time_s = np.linspace(0.0, duration_s, n_steps)
    voltage_v = np.linspace(v_start, v_end, n_steps)
    if pulsed:
        current = np.where(np.arange(n_steps) % 2 == 0, current_a, 0.0).astype(float)
    else:
        current = np.full(n_steps, current_a, dtype=float)
    temp_c = np.linspace(ambient_temp, ambient_temp + 8.0, n_steps)
    if add_ocv_tail:
        time_s = np.concatenate([time_s, [duration_s + 100.0, duration_s + 200.0]])
        voltage_v = np.concatenate([voltage_v, [3.1, 3.3]])
        current = np.concatenate([current, [0.0, 0.0]])
        temp_c = np.concatenate([temp_c, [ambient_temp + 6.0, ambient_temp + 5.0]])

    data_dtype = np.dtype(
        [
            ("Voltage_measured", "O"),
            ("Current_measured", "O"),
            ("Temperature_measured", "O"),
            ("Time", "O"),
            ("Capacity", "O"),
        ]
    )
    cap_arr = np.array([[cap]], dtype=float) if cap is not None else np.array([], dtype=float)
    data = np.empty((1, 1), dtype=data_dtype)
    data[0, 0] = (
        voltage_v.reshape(1, -1),
        current.reshape(1, -1),
        temp_c.reshape(1, -1),
        time_s.reshape(1, -1),
        cap_arr,
    )
    return ("discharge", np.array([[ambient_temp]]), np.array([t_vec], dtype=float), data)


def _make_impedance_cycle(t_vec, re_ohm, rct_ohm, ambient_temp=24.0):
    data_dtype = np.dtype([("Re", "O"), ("Rct", "O")])
    data = np.empty((1, 1), dtype=data_dtype)
    data[0, 0] = (np.array([[re_ohm]], dtype=float), np.array([[rct_ohm]], dtype=float))
    return ("impedance", np.array([[ambient_temp]]), np.array([t_vec], dtype=float), data)


def _write_synthetic_mat(path: Path, battery_id: str, cycle_tuples: list[tuple]) -> Path:
    cycle_dtype = np.dtype(
        [("type", "O"), ("ambient_temperature", "O"), ("time", "O"), ("data", "O")]
    )
    cycles = np.empty((1, len(cycle_tuples)), dtype=cycle_dtype)
    for idx, tup in enumerate(cycle_tuples):
        cycles[0, idx] = tup
    batt_dtype = np.dtype([("cycle", "O")])
    batt = np.empty((1, 1), dtype=batt_dtype)
    batt[0, 0] = (cycles,)
    scipy.io.savemat(path, {battery_id: batt})
    return path


def _ts_to_vec(ts: pd.Timestamp) -> list[float]:
    return [ts.year, ts.month, ts.day, ts.hour, ts.minute, float(ts.second)]


def test_protocol_registry_covers_all_34_cells_and_9_batches():
    assert len(NASA_SET5_PROTOCOLS) == 34
    groups = list_protocol_groups()
    assert len(groups) == 9
    assert groups["Batch_1"] == ["B0005", "B0006", "B0007", "B0018"]
    assert groups["Batch_5"] == ["B0038", "B0039", "B0040"]
    assert groups["Batch_6"] == ["B0041", "B0042", "B0043", "B0044"]
    assert groups["Batch_9"] == ["B0053", "B0054", "B0055", "B0056"]
    unknown = get_battery_protocol("B9999")
    assert unknown.batch_id == "Unknown"


def test_matlab_loader_helpers():
    assert matlab_string_to_python(np.array([" discharge "])) == "discharge"
    assert matlab_real_scalar(np.array([[0.055 + 1e-9j]])) == pytest.approx(0.055)
    assert np.isnan(matlab_real_scalar(np.array([])))
    arr = matlab_array_to_1d(np.array([[1.0 + 0j, 2.0 + 0j]]))
    np.testing.assert_allclose(arr, [1.0, 2.0])
    ts = matlab_time_to_timestamp(np.array([2008, 4, 2, 15, 25, 41.5]))
    assert ts == pd.Timestamp("2008-04-02 15:25:41.500000")
    ts_roll = matlab_time_to_timestamp(np.array([2008, 4, 2, 15, 25, 60.0]))
    assert ts_roll == pd.Timestamp("2008-04-02 15:26:00")


def test_trim_and_signed_trapezoidal_integration():
    time_s = np.array([0.0, 1800.0, 3600.0, 4000.0])
    voltage_v = np.array([4.0, 3.5, 2.7, 3.2])
    current_a = np.array([-1.0, -2.0, -3.0, 0.5])
    temp_c = np.array([24.0, 26.0, 28.0, 25.0])

    v, i, temp, t = trim_discharge_curve(voltage_v, current_a, temp_c, time_s)
    assert len(v) == 3
    assert v[-1] == pytest.approx(2.7)

    prof = integrate_discharge_profile(v, i, t)
    assert prof["cycle_integrated_ah"] == pytest.approx(2.0)
    assert prof["cycle_energy_kwh"] > 0.0
    assert (prof["dt_s"] >= 0.0).all()
    assert (prof["used_capacity_ah"] >= 0.0).all()


def test_two_tier_qc_causality_and_regeneration_preservation(tmp_path):
    cycles = [
        _make_discharge_cycle([2008, 4, 1, 0, 0, 0], cap=1.85),
        _make_discharge_cycle([2008, 4, 1, 4, 0, 0], cap=1.83),
        _make_discharge_cycle([2008, 4, 1, 8, 0, 0], cap=1.81),
        _make_impedance_cycle([2008, 4, 1, 10, 0, 0], re_ohm=0.050, rct_ohm=0.070),
        # Early-stopped discharge (valid waveform, zero 2.7 V capacity obs!)
        _make_discharge_cycle([2008, 4, 1, 12, 0, 0], cap=0.0, v_end=2.9),
        # Aborted short cycle (invalid waveform AND invalid capacity obs)
        _make_discharge_cycle([2008, 4, 1, 16, 0, 0], cap=1.80, n_steps=3, duration_s=20.0, add_ocv_tail=False),
        # 30 h long rest -> genuine regeneration jump +0.05 Ah (MUST BE KEPT!)
        _make_discharge_cycle([2008, 4, 2, 22, 0, 0], cap=1.86),
        # Undervoltage sensor crash (< 1.5 V -> invalid waveform)
        _make_discharge_cycle([2008, 4, 3, 2, 0, 0], cap=0.35, v_end=1.10),
        # Impossible over-capacity glitch (> 2.25 Ah -> capacity flagged)
        _make_discharge_cycle([2008, 4, 3, 6, 0, 0], cap=2.45),
        # Normal valid cycle inheriting Re=0.050 (NOT future 0.065!)
        _make_discharge_cycle([2008, 4, 3, 10, 0, 0], cap=1.79),
        _make_impedance_cycle([2008, 4, 3, 14, 0, 0], re_ohm=0.065, rct_ohm=0.095),
    ]
    mat_path = _write_synthetic_mat(tmp_path / "B0005.mat", "B0005", cycles)

    dataset = clean_nasa_dataset([mat_path], config=CleaningConfig())
    cs = dataset.cycle_summary
    ts = dataset.discharge_timeseries

    # 1. Anti-leakage checks
    assert "soc" not in ts.columns
    assert "capacity_ah" not in ts.columns
    assert "energy_frac" not in ts.columns
    assert "energy_frac" not in cs.columns

    # 2. Waveform validity keeps cycle 3 while rejecting cycle 4 (short) and cycle 6 (undervoltage)
    assert cs["is_valid_discharge"].tolist() == [True, True, True, True, False, True, False, True, True]
    assert cs["is_valid_capacity_obs"].tolist() == [True, True, True, False, False, True, False, False, True]

    # 3. Genuine regeneration peak after ~30 h rest preserved
    regen_row = cs.loc[5]
    assert regen_row["is_valid_capacity_obs"]
    assert regen_row["capacity_ah"] == pytest.approx(1.86)
    assert regen_row["delta_capacity_ah"] == pytest.approx(0.05)
    assert regen_row["is_long_rest"]
    assert regen_row["rest_time_h"] > 24.0

    # 4. Strictly causal EIS alignment
    assert cs.loc[:2, "re_ohm"].isna().all()
    assert cs.loc[5, "re_ohm"] == pytest.approx(0.050)
    assert cs.loc[8, "re_ohm"] == pytest.approx(0.050)
    assert cs.loc[8, "rct_ohm"] == pytest.approx(0.070)

    # 5. Save & diagnostics smoke test (3 acceptance figures + markdown report)
    saved = dataset.save(tmp_path / "out")
    assert all(p.exists() for p in saved.values())
    diag = generate_cleaning_diagnostics(dataset, tmp_path / "out")
    assert len(diag) == 4
    assert all(p.exists() for p in diag.values())


def test_abnormal_initial_low_cycles_removed(tmp_path):
    """Undercharged/unformed low initial prefix (single or multi-cycle) is removed."""
    t0 = pd.Timestamp("2008-05-01 00:00:00")
    # First 2 cycles are abnormally low (1.28, 1.31), followed by jump to stable 1.82..1.75
    caps = [1.28, 1.31, 1.82, 1.81, 1.80, 1.79, 1.78, 1.77, 1.76, 1.75]
    cycles = [
        _make_discharge_cycle(_ts_to_vec(t0 + pd.Timedelta(hours=4 * i)), cap=c)
        for i, c in enumerate(caps)
    ]
    mat_path = _write_synthetic_mat(tmp_path / "SYN_INIT.mat", "SYN_INIT", cycles)
    dataset = clean_nasa_dataset([mat_path], config=CleaningConfig())
    cs = dataset.cycle_summary

    assert not cs.loc[0, "is_valid_capacity_obs"]
    assert not cs.loc[1, "is_valid_capacity_obs"]
    assert "abnormal_initial_low_cycle" in cs.loc[0, "capacity_qc_flags"]
    assert "abnormal_initial_low_cycle" in cs.loc[1, "capacity_qc_flags"]
    assert cs.loc[2:, "is_valid_capacity_obs"].all()


def test_downward_spikes_crash_blocks_removed_and_long_rest_regeneration_kept(tmp_path):
    """Downward needle, 3-cycle crash block, and V-notch are removed; >=12h regen peak is kept."""
    t = pd.Timestamp("2008-06-01 00:00:00")
    base_caps = np.linspace(1.85, 1.65, 36).tolist()
    # Inject a sharp V-notch (-0.095 Ah below trend) at index 6
    base_caps[6] = base_caps[6] - 0.095
    # Inject a 3-cycle consecutive short crash block at indices 14, 15, 16 (like B0033)
    base_caps[14] = 0.28
    base_caps[15] = 0.21
    base_caps[16] = 0.35
    # Inject a genuine long-rest regeneration spike (+0.24 Ah after 72 h rest) at index 24
    regen_idx = 24
    base_caps[regen_idx] = base_caps[regen_idx - 1] + 0.24

    cycles = []
    for i, c in enumerate(base_caps):
        if i == regen_idx:
            t += pd.Timedelta(hours=72)
        elif i > 0:
            t += pd.Timedelta(hours=4)
        cycles.append(_make_discharge_cycle(_ts_to_vec(t), cap=c))

    mat_path = _write_synthetic_mat(tmp_path / "SYN_SPIKE.mat", "SYN_SPIKE", cycles)
    dataset = clean_nasa_dataset([mat_path], config=CleaningConfig())
    cs = dataset.cycle_summary

    # V-notch and all 3 crash-block cycles MUST be removed
    for bad_i in (6, 14, 15, 16):
        assert not cs.loc[bad_i, "is_valid_capacity_obs"]
        assert "downward_spike_or_crash_block" in cs.loc[bad_i, "capacity_qc_flags"]

    # Long-rest regeneration peak MUST be preserved
    assert cs.loc[regen_idx, "is_valid_capacity_obs"]
    assert cs.loc[regen_idx, "is_long_rest"]
    assert cs.loc[regen_idx, "capacity_ah"] == pytest.approx(base_caps[regen_idx])

    # Because relaxation after long-rest peak is NOT a cliff, this cell passes aging admission!
    assert dataset.cleaning_audit.loc[0, "dataset_split"] == "modeling_aging_clean"
    assert len(dataset.modeling_aging_clean) == 32


def test_objective_battery_admission_without_hardcoded_ids(tmp_path):
    """Verify objective separation into modeling_aging_clean, modeling_voltage_dynamic, rejected."""
    t0 = pd.Timestamp("2008-07-01 00:00:00")

    def build_cc_series(n: int, c_start: float, c_end: float, cliff_at: int | None = None):
        caps = np.linspace(c_start, c_end, n).tolist()
        if cliff_at is not None:
            for j in range(cliff_at, n):
                caps[j] -= 0.28
        return [
            _make_discharge_cycle(_ts_to_vec(t0 + pd.Timedelta(hours=4 * i)), cap=c)
            for i, c in enumerate(caps)
        ]

    # SYN01: 35 clean CC cycles, init 1.85 Ah -> modeling_aging_clean
    p1 = _write_synthetic_mat(tmp_path / "SYN01.mat", "SYN01", build_cc_series(35, 1.85, 1.50))
    # SYN02: only 20 CC cycles (< 30) -> rejected
    p2 = _write_synthetic_mat(tmp_path / "SYN02.mat", "SYN02", build_cc_series(20, 1.80, 1.65))
    # SYN03: 35 CC cycles but initial stable capacity 0.95 Ah (< 1.10 Ah) -> rejected
    p3 = _write_synthetic_mat(tmp_path / "SYN03.mat", "SYN03", build_cc_series(35, 0.95, 0.70))
    # SYN04: 35 CC cycles with non-rest cliff drop -0.28 Ah -> rejected
    p4 = _write_synthetic_mat(tmp_path / "SYN04.mat", "SYN04", build_cc_series(35, 1.80, 1.55, cliff_at=20))
    # SYN05: 24 pulsed cycles (2 A square wave) -> modeling_voltage_dynamic
    p5_cycles = [
        _make_discharge_cycle(
            _ts_to_vec(t0 + pd.Timedelta(hours=4 * i)),
            cap=1.80 - 0.002 * i,
            current_a=-2.0,
            pulsed=True,
        )
        for i in range(24)
    ]
    p5 = _write_synthetic_mat(tmp_path / "SYN05.mat", "SYN05", p5_cycles)
    # SYN06: 35 multi-temp / multi-load cycles -> modeling_voltage_dynamic
    p6_cycles = [
        _make_discharge_cycle(
            _ts_to_vec(t0 + pd.Timedelta(hours=4 * i)),
            cap=1.75 - 0.005 * i,
            current_a=-2.0 if i < 18 else -1.0,
            ambient_temp=24.0 if i < 18 else 44.0,
        )
        for i in range(35)
    ]
    p6 = _write_synthetic_mat(tmp_path / "SYN06.mat", "SYN06", p6_cycles)

    dataset = clean_nasa_dataset([p1, p2, p3, p4, p5, p6], config=CleaningConfig())
    splits = dict(zip(dataset.cleaning_audit["battery_id"], dataset.cleaning_audit["dataset_split"]))

    assert splits == {
        "SYN01": "modeling_aging_clean",
        "SYN02": "rejected",
        "SYN03": "rejected",
        "SYN04": "rejected",
        "SYN05": "modeling_voltage_dynamic",
        "SYN06": "modeling_voltage_dynamic",
    }

    # Strict separation & anti-leakage checks on modeling tables
    assert set(dataset.modeling_aging_clean["battery_id"].unique()) == {"SYN01"}
    assert set(dataset.modeling_aging_timeseries["battery_id"].unique()) == {"SYN01"}
    assert set(dataset.modeling_voltage_dynamic["battery_id"].unique()) == {"SYN05", "SYN06"}
    assert "soc" not in dataset.modeling_aging_timeseries.columns
    assert "capacity_ah" not in dataset.modeling_aging_timeseries.columns
    assert "energy_frac" not in dataset.modeling_aging_clean.columns

    # Rejected log contains battery-level rejection reasons for non-aging cells
    batt_log = dataset.rejected_log[dataset.rejected_log["record_type"] == "battery"]
    assert set(batt_log["battery_id"]) == {"SYN02", "SYN03", "SYN04", "SYN05", "SYN06"}
    reasons = dict(zip(batt_log["battery_id"], batt_log["qc_flags"]))
    assert "insufficient_clean_cycles" in reasons["SYN02"]
    assert "low_initial_capacity" in reasons["SYN03"]
    assert "non_rest_cliff_drop" in reasons["SYN04"]
    assert "non_constant_cc_regime" in reasons["SYN05"]
    assert "non_constant_cc_regime" in reasons["SYN06"]


def test_multi_load_cold_cycles_kept_for_voltage_and_not_falsely_flagged(tmp_path):
    cycles = [
        _make_discharge_cycle([2008, 4, 1, 0, 0, 0], cap=1.48, duration_s=5300.0, current_a=-1.0, v_end=2.2, ambient_temp=4.0),
        _make_discharge_cycle([2008, 4, 1, 6, 0, 0], cap=1.46, duration_s=5200.0, current_a=-1.0, v_end=2.2, ambient_temp=4.0),
        _make_discharge_cycle([2008, 4, 1, 12, 0, 0], cap=1.44, duration_s=5150.0, current_a=-1.0, v_end=2.2, ambient_temp=4.0),
        _make_discharge_cycle([2008, 4, 1, 18, 0, 0], cap=0.08, duration_s=1000.0, current_a=-4.0, v_end=2.15, ambient_temp=4.0),
        _make_discharge_cycle([2008, 4, 2, 0, 0, 0], cap=0.09, duration_s=990.0, current_a=-4.0, v_end=2.15, ambient_temp=4.0),
        _make_discharge_cycle([2008, 4, 2, 6, 0, 0], cap=1.42, duration_s=5100.0, current_a=-1.0, v_end=2.2, ambient_temp=4.0),
    ]
    mat_path = _write_synthetic_mat(tmp_path / "B0042.mat", "B0042", cycles)
    dataset = clean_nasa_dataset([mat_path], config=CleaningConfig())
    cs = dataset.cycle_summary

    assert cs["is_valid_discharge"].all()
    assert cs.loc[3, "load_regime"] == "4A_CC"
    assert cs.loc[3, "integrated_ah"] == pytest.approx(1000.0 * 4.0 / 3600.0, rel=1e-2)
    assert cs["is_valid_capacity_obs"].tolist() == [True, True, True, False, False, True]


def test_eis_spike_removed_and_does_not_pollute_subsequent_cycles(tmp_path):
    """EIS Re/Rct outlier spikes are flagged invalid and never leaked/propagated to later cycles."""
    t0 = pd.Timestamp("2008-08-01 00:00:00")
    re_seq = [0.050, 0.051, 0.052, 0.145, 0.053, 0.054, 0.055]
    rct_seq = [0.080, 0.081, 0.082, 0.175, 0.083, 0.084, 0.085]

    cycles = []
    hour = 0
    for i, (re_val, rct_val) in enumerate(zip(re_seq, rct_seq)):
        cycles.append(_make_impedance_cycle(_ts_to_vec(t0 + pd.Timedelta(hours=hour)), re_val, rct_val))
        hour += 1
        cycles.append(_make_discharge_cycle(_ts_to_vec(t0 + pd.Timedelta(hours=hour)), cap=1.85 - 0.01 * i))
        hour += 3

    mat_path = _write_synthetic_mat(tmp_path / "SYN_EIS.mat", "SYN_EIS", cycles)
    dataset = clean_nasa_dataset([mat_path], config=CleaningConfig())
    eis = dataset.impedance_summary
    cs = dataset.cycle_summary

    # The 0.145 Ohm spike at EIS index 3 must be flagged invalid
    assert not eis.loc[3, "is_valid_eis"]
    assert eis.loc[3, "eis_qc_flags"] == "eis_spike_outlier"
    assert np.isnan(eis.loc[3, "re_ohm"])
    assert eis.loc[[0, 1, 2, 4, 5, 6], "is_valid_eis"].all()

    # Discharge cycle 3 (right after the spiked EIS) must inherit the last CLEAN prior EIS (0.052, NOT 0.145 and NOT future 0.053!)
    assert cs.loc[2, "re_ohm"] == pytest.approx(0.052)
    assert cs.loc[3, "re_ohm"] == pytest.approx(0.052)
    assert cs.loc[3, "rct_ohm"] == pytest.approx(0.082)
    # Discharge cycle 4 inherits the clean EIS at index 4 (0.053)
    assert cs.loc[4, "re_ohm"] == pytest.approx(0.053)
