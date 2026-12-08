"""Objective, physics-first, leak-free cleaning pipeline for NASA Set #5 cells.

Separates raw audit tables from strictly modeling-ready datasets:
1. ``modeling_aging_clean.csv`` & ``modeling_aging_timeseries.csv``:
   Homogeneous constant-current, constant-temperature aging fleets with:
   - Abnormal low/transient initial cycles removed
   - Downward spikes, short crash blocks, and terminal cliffs removed
   - Genuine long-rest (``rest_time_h >= 12 h``) capacity regeneration peaks preserved
   - Strict objective battery-level admission (no hardcoded battery IDs)
2. ``modeling_voltage_dynamic.csv`` & ``modeling_voltage_dynamic_timeseries.csv``:
   Complete valid discharge waveforms from pulsed or multi-load / multi-temperature
   cells, strictly isolated from constant-current aging curves.
3. ``rejected_log.csv``:
   Objective battery-level rejection reasons + statistics and cycle-level removed
   cycle records (``battery_id``, ``discharge_index``, ``capacity_ah``, ``qc_flags``).
4. Anti-leakage guarantees:
   - No retrospective ``E / E_max`` anywhere.
   - No test-cycle ``capacity_ah`` used to compute time-step SOC.
   - Strictly causal backward-only EIS (``re_ohm``, ``rct_ohm``) alignment.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .loader import (
    load_mat_file,
    matlab_array_to_1d,
    matlab_real_scalar,
    matlab_string_to_python,
    matlab_time_to_timestamp,
)
from .protocol import RATED_CAPACITY_AH, get_battery_protocol


@dataclass(frozen=True)
class CleaningConfig:
    """Explicit, objective physics-based cycle-level QC & battery admission thresholds."""

    # Waveform validity thresholds
    min_steps_per_cycle: int = 10
    min_duration_s: float = 60.0
    min_active_current_a: float = 0.2
    min_integrated_ah: float = 0.05
    max_integrated_ah: float = 2.40
    min_physical_voltage_v: float = 1.50

    # Basic physical capacity bounds
    min_capacity_ah: float = 0.20
    max_capacity_ah: float = 2.25

    # Cycle-level outlier / formation / spike thresholds
    initial_low_prefix_max: int = 5
    initial_low_ratio: float = 0.95
    initial_low_jump_ah: float = 0.08
    initial_high_ratio: float = 1.08
    initial_high_drop_ah: float = 0.14
    spike_rolling_window: int = 11
    max_downward_spike_ah: float = 0.10
    max_v_notch_drop_ah: float = 0.08
    max_isolated_glitch_ah: float = 0.35

    # EIS validity bounds & spike QC
    min_valid_re_ohm: float = 1e-4
    max_valid_re_ohm: float = 1.0
    min_valid_rct_ohm: float = 1e-4
    max_valid_rct_ohm: float = 2.0
    eis_rolling_window: int = 11
    max_eis_re_spike_ohm: float = 0.010
    max_eis_rct_spike_ohm: float = 0.060

    # Rest / regeneration threshold
    long_rest_threshold_h: float = 12.0

    # Objective battery-level admission thresholds (zero hardcoded IDs)
    min_clean_aging_cycles: int = 30
    min_initial_stable_capacity_ah: float = 1.10
    max_non_rest_cliff_drop_ah: float = 0.15
    min_dynamic_voltage_cycles: int = 20
    min_dynamic_valid_waveform_ratio: float = 0.50


@dataclass
class CleanedDataset:
    """Container for raw audit tables and strictly separated modeling-ready tables."""

    discharge_timeseries: pd.DataFrame
    cycle_summary: pd.DataFrame
    impedance_summary: pd.DataFrame
    cleaning_audit: pd.DataFrame
    modeling_aging_clean: pd.DataFrame
    modeling_aging_timeseries: pd.DataFrame
    modeling_voltage_dynamic: pd.DataFrame
    modeling_voltage_dynamic_timeseries: pd.DataFrame
    rejected_log: pd.DataFrame
    config: CleaningConfig

    def save(self, out_dir: str | Path) -> dict[str, Path]:
        """Persist raw audit tables and separated modeling-ready CSV tables."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = {
            # Strictly separated modeling-ready tables
            "modeling_aging_clean": out_dir / "modeling_aging_clean.csv",
            "modeling_aging_timeseries": out_dir / "modeling_aging_timeseries.csv",
            "modeling_voltage_dynamic": out_dir / "modeling_voltage_dynamic.csv",
            "modeling_voltage_dynamic_timeseries": out_dir / "modeling_voltage_dynamic_timeseries.csv",
            "rejected_log": out_dir / "rejected_log.csv",
            # Raw full-audit tables
            "discharge_timeseries": out_dir / "discharge_timeseries_clean.csv",
            "cycle_summary_all": out_dir / "cycle_summary_all.csv",
            "cycle_summary_valid_discharge": out_dir / "cycle_summary_valid_discharge.csv",
            "cycle_summary_valid_capacity": out_dir / "cycle_summary_valid_capacity.csv",
            "impedance_summary": out_dir / "impedance_summary.csv",
            "cleaning_audit": out_dir / "cleaning_audit.csv",
        }
        self.modeling_aging_clean.to_csv(paths["modeling_aging_clean"], index=False)
        self.modeling_aging_timeseries.to_csv(paths["modeling_aging_timeseries"], index=False)
        self.modeling_voltage_dynamic.to_csv(paths["modeling_voltage_dynamic"], index=False)
        self.modeling_voltage_dynamic_timeseries.to_csv(
            paths["modeling_voltage_dynamic_timeseries"], index=False
        )
        self.rejected_log.to_csv(paths["rejected_log"], index=False)

        self.discharge_timeseries.to_csv(paths["discharge_timeseries"], index=False)
        self.cycle_summary.to_csv(paths["cycle_summary_all"], index=False)
        self.cycle_summary[self.cycle_summary["is_valid_discharge"]].to_csv(
            paths["cycle_summary_valid_discharge"], index=False
        )
        self.cycle_summary[self.cycle_summary["is_valid_capacity_obs"]].to_csv(
            paths["cycle_summary_valid_capacity"], index=False
        )
        self.impedance_summary.to_csv(paths["impedance_summary"], index=False)
        self.cleaning_audit.to_csv(paths["cleaning_audit"], index=False)
        return paths


def trim_discharge_curve(
    voltage_v: np.ndarray,
    current_a: np.ndarray,
    temperature_c: np.ndarray,
    time_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align discharge channels and trim trailing open-circuit recovery past min voltage."""
    n_raw = min(len(voltage_v), len(current_a), len(temperature_c), len(time_s))
    if n_raw == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty, empty

    v = np.asarray(voltage_v[:n_raw], dtype=float)
    i = np.asarray(current_a[:n_raw], dtype=float)
    temp = np.asarray(temperature_c[:n_raw], dtype=float)
    t = np.asarray(time_s[:n_raw], dtype=float)

    finite_mask = np.isfinite(v) & np.isfinite(i) & np.isfinite(temp) & np.isfinite(t)
    v, i, temp, t = v[finite_mask], i[finite_mask], temp[finite_mask], t[finite_mask]
    if len(v) == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty, empty

    min_idx = int(np.argmin(v))
    return v[: min_idx + 1], i[: min_idx + 1], temp[: min_idx + 1], t[: min_idx + 1]


def integrate_discharge_profile(
    voltage_v: np.ndarray,
    current_a: np.ndarray,
    time_s: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Compute signed trapezoidal discharge Ah and kWh profiles."""
    n = len(time_s)
    if n == 0:
        empty = np.array([], dtype=float)
        return {
            "elapsed_s": empty,
            "dt_s": empty,
            "discharge_current_a": empty,
            "step_discharge_ah": empty,
            "used_capacity_ah": empty,
            "step_energy_kwh": empty,
            "cycle_integrated_ah": 0.0,
            "cycle_energy_kwh": 0.0,
        }

    elapsed_s = time_s - time_s[0]
    dt_s = np.zeros(n, dtype=float)
    if n > 1:
        dt_s[1:] = np.maximum(np.diff(time_s), 0.0)

    discharge_current_a = np.maximum(-current_a, 0.0)
    power_w = np.maximum(voltage_v, 0.0) * discharge_current_a

    step_discharge_ah = np.zeros(n, dtype=float)
    step_energy_kwh = np.zeros(n, dtype=float)
    if n > 1:
        step_discharge_ah[1:] = (
            0.5 * (discharge_current_a[:-1] + discharge_current_a[1:]) * dt_s[1:] / 3600.0
        )
        step_energy_kwh[1:] = (
            0.5 * (power_w[:-1] + power_w[1:]) * dt_s[1:] / 3_600_000.0
        )

    used_capacity_ah = np.cumsum(step_discharge_ah)
    return {
        "elapsed_s": elapsed_s,
        "dt_s": dt_s,
        "discharge_current_a": discharge_current_a,
        "step_discharge_ah": step_discharge_ah,
        "used_capacity_ah": used_capacity_ah,
        "step_energy_kwh": step_energy_kwh,
        "cycle_integrated_ah": float(used_capacity_ah[-1]),
        "cycle_energy_kwh": float(np.sum(step_energy_kwh)),
    }


def _infer_load_regime(median_active_curr: float, discharge_current_a: np.ndarray) -> str:
    """Classify the observed per-cycle discharge load regime directly from current data."""
    if len(discharge_current_a) == 0 or median_active_curr < 0.2:
        return "NoLoad"
    zero_frac = float(np.mean(discharge_current_a < 0.1))
    curr_bin = int(round(median_active_curr))
    if zero_frac > 0.25:
        return f"{curr_bin}A_Pulse"
    return f"{curr_bin}A_CC"


def _apply_regime_aware_capacity_qc(
    battery_cycles: pd.DataFrame,
    config: CleaningConfig,
) -> pd.DataFrame:
    """Remove abnormal initial cycles, downward spikes, and short crash blocks.

    All checks operate strictly within each homogeneous ``(ambient_temp_c, load_regime)``
    sequence and NEVER remove genuine upward capacity regeneration peaks after long rests
    (``rest_time_h >= config.long_rest_threshold_h``).
    """
    df = battery_cycles.copy().reset_index(drop=True)
    cap_flags_list = [f.split(";") if f else [] for f in df["capacity_qc_flags"].tolist()]

    regime_keys = df["ambient_temp_c"].round(0).astype(str) + "|" + df["load_regime"].astype(str)
    for _, grp in df.groupby(regime_keys, sort=False):
        # 1. Abnormal initial low prefix (unformed / undercharged start followed by >0.08 Ah jump)
        valid_idx = [idx for idx in grp.index if df.loc[idx, "is_valid_discharge"] and not cap_flags_list[idx]]
        if len(valid_idx) >= 4:
            caps = df.loc[valid_idx, "capacity_ah"].to_numpy(dtype=float)
            rests = df.loc[valid_idx, "rest_time_h"].to_numpy(dtype=float)
            max_k = min(config.initial_low_prefix_max, len(valid_idx) - 3)
            for k in range(max_k - 1, -1, -1):
                jump = caps[k + 1] - caps[k]
                next_is_long_rest = np.isfinite(rests[k + 1]) and rests[k + 1] >= config.long_rest_threshold_h
                if jump > config.initial_low_jump_ah and not next_is_long_rest:
                    stable_med = float(np.median(caps[k + 1 : k + 4]))
                    if all(caps[j] < config.initial_low_ratio * stable_med for j in range(k + 1)):
                        for j in range(k + 1):
                            cap_flags_list[valid_idx[j]].append("abnormal_initial_low_cycle")
                        break

        # 1b. Abnormal initial high thermal-equilibration transient (cycle 0 drops steeply to plateau)
        valid_idx = [idx for idx in grp.index if df.loc[idx, "is_valid_discharge"] and not cap_flags_list[idx]]
        if len(valid_idx) >= 5:
            caps = df.loc[valid_idx, "capacity_ah"].to_numpy(dtype=float)
            med_next3 = float(np.median(caps[1:4]))
            if (
                caps[0] > config.initial_high_ratio * med_next3
                and (caps[0] - caps[1]) > config.initial_high_drop_ah
            ):
                cap_flags_list[valid_idx[0]].append("abnormal_initial_transient_cycle")

        # 2. Downward spikes, short crash blocks, and sharp downward V-notches
        valid_idx = [idx for idx in grp.index if df.loc[idx, "is_valid_discharge"] and not cap_flags_list[idx]]
        if len(valid_idx) >= 5:
            caps = df.loc[valid_idx, "capacity_ah"].to_numpy(dtype=float)
            rolling_med = (
                pd.Series(caps)
                .rolling(window=config.spike_rolling_window, center=True, min_periods=3)
                .median()
                .to_numpy(dtype=float)
            )
            for pos, idx in enumerate(valid_idx):
                if (caps[pos] - rolling_med[pos]) < -config.max_downward_spike_ah:
                    cap_flags_list[idx].append("downward_spike_or_crash_block")
                elif 0 < pos < len(valid_idx) - 1:
                    left_drop = caps[pos - 1] - caps[pos]
                    right_rise = caps[pos + 1] - caps[pos]
                    if min(left_drop, right_rise) > config.max_v_notch_drop_ah:
                        cap_flags_list[idx].append("downward_spike_or_crash_block")

        # 3. Isolated upward sensor glitch ONLY when NOT following a long rest (>= 12 h)
        valid_idx = [idx for idx in grp.index if df.loc[idx, "is_valid_discharge"] and not cap_flags_list[idx]]
        if len(valid_idx) >= 5:
            caps = df.loc[valid_idx, "capacity_ah"].to_numpy(dtype=float)
            rests = df.loc[valid_idx, "rest_time_h"].to_numpy(dtype=float)
            rolling_med = (
                pd.Series(caps)
                .rolling(window=9, center=True, min_periods=3)
                .median()
                .to_numpy(dtype=float)
            )
            for pos, idx in enumerate(valid_idx):
                is_long_rest = np.isfinite(rests[pos]) and rests[pos] >= config.long_rest_threshold_h
                if is_long_rest:
                    continue
                if (caps[pos] - rolling_med[pos]) > config.max_isolated_glitch_ah:
                    prev_diff = abs(caps[pos] - caps[pos - 1]) if pos > 0 else np.inf
                    next_diff = abs(caps[pos] - caps[pos + 1]) if pos + 1 < len(caps) else np.inf
                    if min(prev_diff, next_diff) > config.max_isolated_glitch_ah:
                        cap_flags_list[idx].append("isolated_upward_glitch")

    df["capacity_qc_flags"] = [";".join(f) for f in cap_flags_list]
    df["is_valid_capacity_obs"] = df["is_valid_discharge"] & (df["capacity_qc_flags"] == "")

    # Physical nominal SOH = capacity_ah / 2.0 Ah (zero initial-cycle distortion or leakage).
    df["soh_nominal"] = np.where(
        df["is_valid_capacity_obs"],
        df["capacity_ah"] / RATED_CAPACITY_AH,
        np.nan,
    )

    # Delta capacity between consecutive valid capacity observations IN THE SAME regime.
    delta_cap = np.full(len(df), np.nan, dtype=float)
    for _, grp in df.groupby(regime_keys, sort=False):
        v_pos = grp.index[df.loc[grp.index, "is_valid_capacity_obs"]].to_numpy()
        if len(v_pos) > 1:
            v_caps = df.loc[v_pos, "capacity_ah"].to_numpy(dtype=float)
            delta_cap[v_pos[1:]] = np.diff(v_caps)
    df["delta_capacity_ah"] = delta_cap
    df["is_long_rest"] = df["rest_time_h"] >= config.long_rest_threshold_h
    return df


def _apply_eis_spike_qc(
    impedance_df: pd.DataFrame,
    config: CleaningConfig,
) -> pd.DataFrame:
    """Flag and remove EIS Re/Rct spikes via centered rolling median within one cell."""
    if impedance_df.empty:
        return impedance_df
    df = impedance_df.copy().reset_index(drop=True)
    valid_mask = df["is_valid_eis"].to_numpy(dtype=bool)
    valid_pos = np.where(valid_mask)[0]
    flags = ["" if ok else "out_of_physical_bounds" for ok in valid_mask]

    if len(valid_pos) >= 5:
        re_vals = df.loc[valid_pos, "re_ohm"].to_numpy(dtype=float)
        rct_vals = df.loc[valid_pos, "rct_ohm"].to_numpy(dtype=float)
        re_med = (
            pd.Series(re_vals)
            .rolling(window=config.eis_rolling_window, center=True, min_periods=3)
            .median()
            .to_numpy(dtype=float)
        )
        rct_med = (
            pd.Series(rct_vals)
            .rolling(window=config.eis_rolling_window, center=True, min_periods=3)
            .median()
            .to_numpy(dtype=float)
        )
        is_spike = (np.abs(re_vals - re_med) > config.max_eis_re_spike_ohm) | (
            np.abs(rct_vals - rct_med) > config.max_eis_rct_spike_ohm
        )
        for pos_idx, spiked in zip(valid_pos, is_spike):
            if spiked:
                df.loc[pos_idx, "is_valid_eis"] = False
                df.loc[pos_idx, "re_ohm"] = float("nan")
                df.loc[pos_idx, "rct_ohm"] = float("nan")
                flags[pos_idx] = "eis_spike_outlier"

    df["eis_qc_flags"] = flags
    return df


def _align_causal_eis_to_cycles(
    cycle_df: pd.DataFrame,
    impedance_df: pd.DataFrame,
) -> pd.DataFrame:
    """Strictly backward-only causal alignment of post-QC valid EIS onto discharge cycles."""
    df = cycle_df.copy()
    n = len(df)
    re_arr = np.full(n, np.nan, dtype=float)
    rct_arr = np.full(n, np.nan, dtype=float)
    age_arr = np.full(n, np.nan, dtype=float)

    if not df.empty and not impedance_df.empty:
        valid_eis = impedance_df[impedance_df["is_valid_eis"]].sort_values("original_cycle_index")
        if not valid_eis.empty:
            eis_orig = valid_eis["original_cycle_index"].to_numpy(dtype=np.int64)
            eis_re = valid_eis["re_ohm"].to_numpy(dtype=float)
            eis_rct = valid_eis["rct_ohm"].to_numpy(dtype=float)
            eis_ts = valid_eis["timestamp"].tolist()

            cyc_orig = df["original_cycle_index"].to_numpy(dtype=np.int64)
            cyc_ts = df["timestamp"].tolist()
            # Strictly prior EIS: eis_orig < cyc_orig
            insert_pos = np.searchsorted(eis_orig, cyc_orig, side="left") - 1
            for i, pos in enumerate(insert_pos):
                if pos >= 0:
                    re_arr[i] = eis_re[pos]
                    rct_arr[i] = eis_rct[pos]
                    if pd.notna(cyc_ts[i]) and pd.notna(eis_ts[pos]):
                        age_arr[i] = max((cyc_ts[i] - eis_ts[pos]).total_seconds() / 3600.0, 0.0)

    df["re_ohm"] = re_arr
    df["rct_ohm"] = rct_arr
    df["eis_age_h"] = age_arr
    return df


def _evaluate_battery_admission(
    cycle_df: pd.DataFrame,
    config: CleaningConfig,
) -> dict:
    """Objectively classify one battery into aging_clean, voltage_dynamic, or rejected.

    Uses strictly numerical operating-regime and capacity-integrity criteria with zero
    hardcoded battery IDs.
    """
    valid_dis = cycle_df[cycle_df["is_valid_discharge"]] if not cycle_df.empty else cycle_df
    valid_cap = (
        cycle_df[cycle_df["is_valid_capacity_obs"]].reset_index(drop=True)
        if not cycle_df.empty
        else cycle_df
    )

    temps = (
        sorted(set(int(round(float(x))) for x in valid_dis["ambient_temp_c"].dropna()))
        if not valid_dis.empty
        else []
    )
    regimes = sorted(valid_dis["load_regime"].unique().tolist()) if not valid_dis.empty else []
    is_single_constant_cc = len(temps) == 1 and len(regimes) == 1 and regimes[0].endswith("_CC")
    operating_regime = f"{temps[0]}C | {regimes[0]}" if is_single_constant_cc else (
        f"{'/'.join(str(t) for t in temps)}C | {'/'.join(regimes)}" if temps and regimes else "Invalid"
    )

    n_total = len(cycle_df)
    n_valid_dis = len(valid_dis)
    n_valid_cap = len(valid_cap)
    valid_waveform_ratio = float(n_valid_dis / n_total) if n_total > 0 else 0.0

    if n_valid_cap >= 3:
        initial_stable_cap = float(np.median(valid_cap["capacity_ah"].iloc[:3]))
    elif n_valid_cap > 0:
        initial_stable_cap = float(valid_cap["capacity_ah"].iloc[0])
    else:
        initial_stable_cap = float("nan")

    # Compute largest non-rest downward cliff drop between consecutive valid capacity cycles.
    # Relaxation immediately after a long-rest regeneration peak (rest_time_h >= 12 h)
    # is measured relative to the pre-rest baseline rather than the transient peak itself.
    max_non_rest_drop = 0.0
    if n_valid_cap > 1:
        caps = valid_cap["capacity_ah"].to_numpy(dtype=float)
        rests = valid_cap["rest_time_h"].to_numpy(dtype=float)
        for i in range(1, len(caps)):
            drop = caps[i - 1] - caps[i]
            if drop > 0.0:
                prev_was_long_rest = (
                    np.isfinite(rests[i - 1]) and rests[i - 1] >= config.long_rest_threshold_h
                )
                if prev_was_long_rest and i >= 2:
                    effective_drop = max(caps[i - 2] - caps[i], 0.0)
                else:
                    effective_drop = drop
                if effective_drop > max_non_rest_drop:
                    max_non_rest_drop = float(effective_drop)

    aging_fail_reasons: list[str] = []
    if n_valid_cap < config.min_clean_aging_cycles:
        aging_fail_reasons.append(
            f"insufficient_clean_cycles({n_valid_cap}<{config.min_clean_aging_cycles})"
        )
    if not is_single_constant_cc:
        aging_fail_reasons.append(
            f"non_constant_cc_regime(temps={temps},loads={regimes})"
        )
    if not np.isfinite(initial_stable_cap) or initial_stable_cap < config.min_initial_stable_capacity_ah:
        cap_str = f"{initial_stable_cap:.3f}" if np.isfinite(initial_stable_cap) else "nan"
        aging_fail_reasons.append(
            f"low_initial_capacity({cap_str}<{config.min_initial_stable_capacity_ah:.2f})"
        )
    if max_non_rest_drop > config.max_non_rest_cliff_drop_ah:
        aging_fail_reasons.append(
            f"non_rest_cliff_drop({max_non_rest_drop:.3f}>{config.max_non_rest_cliff_drop_ah:.2f})"
        )

    if not aging_fail_reasons:
        dataset_split = "modeling_aging_clean"
    elif (
        (not is_single_constant_cc)
        and n_valid_dis >= config.min_dynamic_voltage_cycles
        and valid_waveform_ratio >= config.min_dynamic_valid_waveform_ratio
    ):
        dataset_split = "modeling_voltage_dynamic"
    else:
        dataset_split = "rejected"

    return {
        "dataset_split": dataset_split,
        "operating_regime": operating_regime,
        "is_single_constant_cc": is_single_constant_cc,
        "valid_waveform_ratio": round(valid_waveform_ratio, 4),
        "initial_stable_capacity_ah": initial_stable_cap,
        "max_non_rest_drop_ah": round(max_non_rest_drop, 4),
        "rejection_reasons": ";".join(aging_fail_reasons),
        "observed_temps_c": ",".join(str(t) for t in temps),
        "observed_load_regimes": ",".join(regimes),
    }


def _process_single_battery(
    battery_id: str,
    mat_path: Path,
    config: CleaningConfig,
) -> tuple[list[pd.DataFrame], pd.DataFrame, pd.DataFrame, dict]:
    """Extract and clean discharge sequences, cycle summaries, and EIS for one cell."""
    protocol = get_battery_protocol(battery_id)
    mat_data = load_mat_file(mat_path)
    battery_struct = mat_data[battery_id][0, 0]
    cycle_array = np.atleast_1d(battery_struct["cycle"].squeeze())

    first_timestamp: pd.Timestamp | None = None
    prev_any_timestamp: pd.Timestamp | None = None
    prev_discharge_start: pd.Timestamp | None = None
    prev_discharge_end: pd.Timestamp | None = None

    cumulative_energy_kwh = 0.0
    discharge_index = 0

    last_re_ohm = float("nan")
    last_rct_ohm = float("nan")
    last_eis_timestamp: pd.Timestamp | None = None

    ts_frames: list[pd.DataFrame] = []
    cycle_rows: list[dict] = []
    impedance_rows: list[dict] = []
    n_charge = 0

    for orig_idx, cycle in enumerate(cycle_array):
        cycle_type = matlab_string_to_python(cycle["type"]).lower()
        ambient_temp_c = matlab_real_scalar(cycle["ambient_temperature"])
        timestamp = matlab_time_to_timestamp(cycle["time"])
        if first_timestamp is None and pd.notna(timestamp):
            first_timestamp = timestamp

        data_obj = cycle["data"][0, 0]
        field_names = data_obj.dtype.names or ()

        if cycle_type == "charge":
            n_charge += 1
            if pd.notna(timestamp):
                prev_any_timestamp = timestamp
            continue

        if cycle_type == "impedance":
            re_ohm = matlab_real_scalar(data_obj["Re"]) if "Re" in field_names else float("nan")
            rct_ohm = matlab_real_scalar(data_obj["Rct"]) if "Rct" in field_names else float("nan")
            re_valid = np.isfinite(re_ohm) and (config.min_valid_re_ohm <= re_ohm <= config.max_valid_re_ohm)
            rct_valid = np.isfinite(rct_ohm) and (config.min_valid_rct_ohm <= rct_ohm <= config.max_valid_rct_ohm)
            if re_valid:
                last_re_ohm = re_ohm
                if pd.notna(timestamp):
                    last_eis_timestamp = timestamp
            if rct_valid:
                last_rct_ohm = rct_ohm
                if pd.notna(timestamp):
                    last_eis_timestamp = timestamp

            elapsed_days = (
                (timestamp - first_timestamp).total_seconds() / 86400.0
                if (first_timestamp is not None and pd.notna(timestamp))
                else float("nan")
            )
            impedance_rows.append(
                {
                    "battery_id": battery_id,
                    "batch_id": protocol.batch_id,
                    "batch_label": protocol.batch_label,
                    "original_cycle_index": orig_idx,
                    "timestamp": timestamp,
                    "elapsed_days": elapsed_days,
                    "ambient_temp_c": ambient_temp_c,
                    "cumulative_energy_kwh": cumulative_energy_kwh,
                    "re_ohm": re_ohm if re_valid else float("nan"),
                    "rct_ohm": rct_ohm if rct_valid else float("nan"),
                    "is_valid_eis": bool(re_valid and rct_valid),
                }
            )
            if pd.notna(timestamp):
                prev_any_timestamp = timestamp
            continue

        if cycle_type != "discharge":
            if pd.notna(timestamp):
                prev_any_timestamp = timestamp
            continue

        voltage_v = matlab_array_to_1d(data_obj["Voltage_measured"])
        current_a = matlab_array_to_1d(data_obj["Current_measured"])
        temperature_c = matlab_array_to_1d(data_obj["Temperature_measured"])
        time_s = matlab_array_to_1d(data_obj["Time"])
        capacity_ah = matlab_real_scalar(data_obj["Capacity"]) if "Capacity" in field_names else float("nan")

        v_trim, i_trim, temp_trim, t_trim = trim_discharge_curve(
            voltage_v, current_a, temperature_c, time_s
        )
        profile = integrate_discharge_profile(v_trim, i_trim, t_trim)

        n_steps = len(t_trim)
        duration_s = float(profile["elapsed_s"][-1]) if n_steps > 0 else 0.0
        dis_curr = profile["discharge_current_a"]
        active_curr = dis_curr[dis_curr > 0.1]
        median_active_curr = float(np.median(active_curr)) if len(active_curr) > 0 else 0.0
        mean_active_curr = float(np.mean(active_curr)) if len(active_curr) > 0 else 0.0
        min_v = float(np.min(v_trim)) if n_steps > 0 else float("nan")
        integrated_ah = float(profile["cycle_integrated_ah"])
        load_regime = _infer_load_regime(median_active_curr, dis_curr)

        # Strictly causal rest intervals computed from real wall-clock timestamps.
        inter_discharge_h = (
            max((timestamp - prev_discharge_start).total_seconds() / 3600.0, 0.0)
            if (prev_discharge_start is not None and pd.notna(timestamp))
            else float("nan")
        )
        rest_time_h = (
            max((timestamp - prev_discharge_end).total_seconds() / 3600.0, 0.0)
            if (prev_discharge_end is not None and pd.notna(timestamp))
            else float("nan")
        )
        idle_after_prev_cycle_h = (
            max((timestamp - prev_any_timestamp).total_seconds() / 3600.0, 0.0)
            if (prev_any_timestamp is not None and pd.notna(timestamp))
            else float("nan")
        )
        elapsed_days = (
            (timestamp - first_timestamp).total_seconds() / 86400.0
            if (first_timestamp is not None and pd.notna(timestamp))
            else float("nan")
        )
        eis_age_h = (
            max((timestamp - last_eis_timestamp).total_seconds() / 3600.0, 0.0)
            if (last_eis_timestamp is not None and pd.notna(timestamp))
            else float("nan")
        )

        # 1. Objective waveform validity
        dis_flags: list[str] = []
        if n_steps < config.min_steps_per_cycle or duration_s < config.min_duration_s:
            dis_flags.append("short_cycle")
        if median_active_curr < config.min_active_current_a:
            dis_flags.append("low_discharge_current")
        if integrated_ah < config.min_integrated_ah or integrated_ah > config.max_integrated_ah:
            dis_flags.append("integrated_ah_out_of_bounds")
        if not np.isfinite(min_v) or min_v < config.min_physical_voltage_v:
            dis_flags.append("undervoltage_sensor_crash")

        is_valid_discharge = len(dis_flags) == 0

        # 2. Objective NASA 2.7 V reference-capacity basic physical bounds
        cap_flags: list[str] = []
        if not np.isfinite(capacity_ah) or capacity_ah <= 0.0:
            cap_flags.append("missing_or_zero_capacity")
        elif capacity_ah < config.min_capacity_ah:
            cap_flags.append("below_2p7v_cold_or_early_cutoff")
        elif capacity_ah > config.max_capacity_ah:
            cap_flags.append("capacity_above_physical_max")

        cycle_energy_kwh = float(profile["cycle_energy_kwh"])
        energy_start_kwh = cumulative_energy_kwh
        energy_end_kwh = energy_start_kwh + cycle_energy_kwh
        cumulative_energy_within_cycle = energy_start_kwh + np.cumsum(profile["step_energy_kwh"])

        cycle_rows.append(
            {
                "battery_id": battery_id,
                "batch_id": protocol.batch_id,
                "batch_label": protocol.batch_label,
                "load_profile": protocol.load_profile,
                "load_regime": load_regime,
                "discharge_index": discharge_index,
                "original_cycle_index": orig_idx,
                "timestamp": timestamp,
                "elapsed_days": elapsed_days,
                "inter_discharge_h": inter_discharge_h,
                "rest_time_h": rest_time_h,
                "idle_after_prev_cycle_h": idle_after_prev_cycle_h,
                "ambient_temp_c": ambient_temp_c,
                "cutoff_voltage_v": protocol.cutoff_voltage_v,
                "n_steps": n_steps,
                "duration_s": duration_s,
                "energy_age_start_kwh": energy_start_kwh,
                "energy_age_kwh": energy_end_kwh,
                "cycle_energy_kwh": cycle_energy_kwh,
                "capacity_ah": capacity_ah,
                "integrated_ah": integrated_ah,
                "mean_discharge_current_a": mean_active_curr,
                "median_discharge_current_a": median_active_curr,
                "start_voltage_v": float(v_trim[0]) if n_steps > 0 else float("nan"),
                "end_voltage_v": float(v_trim[-1]) if n_steps > 0 else float("nan"),
                "min_voltage_v": min_v,
                "start_temp_c": float(temp_trim[0]) if n_steps > 0 else float("nan"),
                "mean_temp_c": float(np.mean(temp_trim)) if n_steps > 0 else float("nan"),
                "min_temp_c": float(np.min(temp_trim)) if n_steps > 0 else float("nan"),
                "max_temp_c": float(np.max(temp_trim)) if n_steps > 0 else float("nan"),
                "temp_rise_c": float(np.max(temp_trim) - temp_trim[0]) if n_steps > 0 else float("nan"),
                "re_ohm": last_re_ohm,
                "rct_ohm": last_rct_ohm,
                "eis_age_h": eis_age_h,
                "discharge_qc_flags": ";".join(dis_flags),
                "is_valid_discharge": is_valid_discharge,
                "capacity_qc_flags": ";".join(cap_flags),
            }
        )

        if is_valid_discharge and n_steps > 0:
            ts_frames.append(
                pd.DataFrame(
                    {
                        "battery_id": battery_id,
                        "batch_id": protocol.batch_id,
                        "load_regime": load_regime,
                        "discharge_index": np.full(n_steps, discharge_index, dtype=np.int32),
                        "original_cycle_index": np.full(n_steps, orig_idx, dtype=np.int32),
                        "step_index": np.arange(n_steps, dtype=np.int32),
                        "elapsed_s": profile["elapsed_s"],
                        "dt_s": profile["dt_s"],
                        "current_a": i_trim,
                        "discharge_current_a": dis_curr,
                        "voltage_v": v_trim,
                        "temperature_c": temp_trim,
                        "ambient_temp_c": np.full(n_steps, ambient_temp_c, dtype=float),
                        "step_discharge_ah": profile["step_discharge_ah"],
                        "used_capacity_ah": profile["used_capacity_ah"],
                        "step_energy_kwh": profile["step_energy_kwh"],
                        "cumulative_energy_kwh": cumulative_energy_within_cycle,
                    }
                )
            )

        cumulative_energy_kwh = energy_end_kwh
        if pd.notna(timestamp):
            prev_discharge_start = timestamp
            prev_discharge_end = timestamp + pd.to_timedelta(duration_s, unit="s")
            prev_any_timestamp = prev_discharge_end
        discharge_index += 1

    cycle_df = pd.DataFrame(cycle_rows)
    impedance_df = pd.DataFrame(impedance_rows)
    if not impedance_df.empty:
        impedance_df = _apply_eis_spike_qc(impedance_df, config)
    if not cycle_df.empty:
        cycle_df = _align_causal_eis_to_cycles(cycle_df, impedance_df)
        cycle_df = _apply_regime_aware_capacity_qc(cycle_df, config)

    admission = _evaluate_battery_admission(cycle_df, config)
    if not cycle_df.empty:
        cycle_df["dataset_split"] = admission["dataset_split"]
        cycle_df["operating_regime"] = admission["operating_regime"]

    if not impedance_df.empty:
        impedance_df["dataset_split"] = admission["dataset_split"]
        impedance_df["operating_regime"] = admission["operating_regime"]

    valid_dis = cycle_df[cycle_df["is_valid_discharge"]] if not cycle_df.empty else cycle_df
    valid_cap = cycle_df[cycle_df["is_valid_capacity_obs"]] if not cycle_df.empty else cycle_df

    corr_rest_dcap = float("nan")
    if len(valid_cap) >= 10:
        sub = valid_cap[["rest_time_h", "delta_capacity_ah"]].dropna()
        if len(sub) >= 8:
            x_lr = np.log1p(sub["rest_time_h"].to_numpy(dtype=float))
            y_dc = sub["delta_capacity_ah"].to_numpy(dtype=float)
            if float(np.std(x_lr)) > 1e-12 and float(np.std(y_dc)) > 1e-12:
                corr_rest_dcap = float(np.corrcoef(x_lr, y_dc)[0, 1])

    audit_row = {
        "battery_id": battery_id,
        "batch_id": protocol.batch_id,
        "batch_label": protocol.batch_label,
        "dataset_split": admission["dataset_split"],
        "operating_regime": admission["operating_regime"],
        "observed_temps_c": admission["observed_temps_c"],
        "observed_load_regimes": admission["observed_load_regimes"],
        "cutoff_voltage_v": protocol.cutoff_voltage_v,
        "n_charge_cycles": n_charge,
        "n_discharge_total": len(cycle_df),
        "n_valid_discharge": len(valid_dis),
        "n_valid_capacity_obs": len(valid_cap),
        "valid_waveform_ratio": admission["valid_waveform_ratio"],
        "n_valid_timesteps": int(sum(len(f) for f in ts_frames)),
        "n_eis_valid": int(impedance_df["is_valid_eis"].sum()) if not impedance_df.empty else 0,
        "initial_stable_capacity_ah": admission["initial_stable_capacity_ah"],
        "max_non_rest_drop_ah": admission["max_non_rest_drop_ah"],
        "cap_min_ah": float(valid_cap["capacity_ah"].min()) if not valid_cap.empty else float("nan"),
        "cap_max_ah": float(valid_cap["capacity_ah"].max()) if not valid_cap.empty else float("nan"),
        "qint_med_ah": float(valid_dis["integrated_ah"].median()) if not valid_dis.empty else float("nan"),
        "total_energy_kwh": float(cumulative_energy_kwh),
        "corr_log_rest_dcap": round(corr_rest_dcap, 4) if np.isfinite(corr_rest_dcap) else float("nan"),
        "rejection_reasons": admission["rejection_reasons"],
    }

    return ts_frames, cycle_df, impedance_df, audit_row


def _build_rejected_log(audit_df: pd.DataFrame, cycle_df: pd.DataFrame) -> pd.DataFrame:
    """Build combined battery-level and cycle-level rejection log."""
    rows: list[dict] = []

    if not audit_df.empty:
        non_aging = audit_df[audit_df["dataset_split"] != "modeling_aging_clean"]
        for row in non_aging.itertuples(index=False):
            rows.append(
                {
                    "record_type": "battery",
                    "battery_id": row.battery_id,
                    "batch_id": row.batch_id,
                    "dataset_split": row.dataset_split,
                    "discharge_index": np.nan,
                    "capacity_ah": np.nan,
                    "qc_flags": row.rejection_reasons,
                    "n_valid_discharge": row.n_valid_discharge,
                    "n_valid_capacity_obs": row.n_valid_capacity_obs,
                    "initial_stable_capacity_ah": row.initial_stable_capacity_ah,
                    "max_non_rest_drop_ah": row.max_non_rest_drop_ah,
                    "observed_temps_c": row.observed_temps_c,
                    "observed_load_regimes": row.observed_load_regimes,
                }
            )

    if not cycle_df.empty:
        removed_cycles = cycle_df[~cycle_df["is_valid_capacity_obs"]]
        for row in removed_cycles.itertuples(index=False):
            combined_flags = ";".join(
                f for f in (row.discharge_qc_flags, row.capacity_qc_flags) if f
            )
            rows.append(
                {
                    "record_type": "cycle",
                    "battery_id": row.battery_id,
                    "batch_id": row.batch_id,
                    "dataset_split": row.dataset_split,
                    "discharge_index": int(row.discharge_index),
                    "capacity_ah": row.capacity_ah,
                    "qc_flags": combined_flags,
                    "n_valid_discharge": np.nan,
                    "n_valid_capacity_obs": np.nan,
                    "initial_stable_capacity_ah": np.nan,
                    "max_non_rest_drop_ah": np.nan,
                    "observed_temps_c": str(int(round(row.ambient_temp_c))) if np.isfinite(row.ambient_temp_c) else "",
                    "observed_load_regimes": row.load_regime,
                }
            )

    cols = [
        "record_type",
        "battery_id",
        "batch_id",
        "dataset_split",
        "discharge_index",
        "capacity_ah",
        "qc_flags",
        "n_valid_discharge",
        "n_valid_capacity_obs",
        "initial_stable_capacity_ah",
        "max_non_rest_drop_ah",
        "observed_temps_c",
        "observed_load_regimes",
    ]
    return pd.DataFrame(rows, columns=cols)


def clean_nasa_dataset(
    mat_files: Iterable[str | Path],
    config: CleaningConfig | None = None,
) -> CleanedDataset:
    """Run the strict, objective v2 cleaning and dataset-separation pipeline."""
    cfg = config or CleaningConfig()
    mat_map = {Path(p).stem: Path(p) for p in mat_files}
    if not mat_map:
        raise ValueError("No .mat files were provided.")

    all_ts_frames: list[pd.DataFrame] = []
    all_cycle_frames: list[pd.DataFrame] = []
    all_eis_frames: list[pd.DataFrame] = []
    audit_rows: list[dict] = []

    for battery_id in sorted(mat_map):
        ts_frames, cycle_df, eis_df, audit_row = _process_single_battery(
            battery_id, mat_map[battery_id], cfg
        )
        all_ts_frames.extend(ts_frames)
        if not cycle_df.empty:
            all_cycle_frames.append(cycle_df)
        if not eis_df.empty:
            all_eis_frames.append(eis_df)
        audit_rows.append(audit_row)

    discharge_ts = pd.concat(all_ts_frames, ignore_index=True) if all_ts_frames else pd.DataFrame()
    cycle_summary = pd.concat(all_cycle_frames, ignore_index=True) if all_cycle_frames else pd.DataFrame()
    impedance_summary = pd.concat(all_eis_frames, ignore_index=True) if all_eis_frames else pd.DataFrame()
    cleaning_audit = pd.DataFrame(audit_rows)

    # Strictly separate modeling-ready tables from raw audit tables
    if not cycle_summary.empty:
        modeling_aging_clean = cycle_summary[
            (cycle_summary["dataset_split"] == "modeling_aging_clean")
            & cycle_summary["is_valid_capacity_obs"]
        ].reset_index(drop=True)
        modeling_voltage_dynamic = cycle_summary[
            (cycle_summary["dataset_split"] == "modeling_voltage_dynamic")
            & cycle_summary["is_valid_discharge"]
        ].reset_index(drop=True)
    else:
        modeling_aging_clean = pd.DataFrame()
        modeling_voltage_dynamic = pd.DataFrame()

    if not discharge_ts.empty and not modeling_aging_clean.empty:
        clean_keys = modeling_aging_clean[["battery_id", "discharge_index"]].drop_duplicates()
        modeling_aging_timeseries = discharge_ts.merge(
            clean_keys, on=["battery_id", "discharge_index"], how="inner"
        )
    else:
        modeling_aging_timeseries = pd.DataFrame(columns=discharge_ts.columns)

    if not discharge_ts.empty and not modeling_voltage_dynamic.empty:
        dyn_keys = modeling_voltage_dynamic[["battery_id", "discharge_index"]].drop_duplicates()
        modeling_voltage_dynamic_timeseries = discharge_ts.merge(
            dyn_keys, on=["battery_id", "discharge_index"], how="inner"
        )
    else:
        modeling_voltage_dynamic_timeseries = pd.DataFrame(columns=discharge_ts.columns)

    rejected_log = _build_rejected_log(cleaning_audit, cycle_summary)

    return CleanedDataset(
        discharge_timeseries=discharge_ts,
        cycle_summary=cycle_summary,
        impedance_summary=impedance_summary,
        cleaning_audit=cleaning_audit,
        modeling_aging_clean=modeling_aging_clean,
        modeling_aging_timeseries=modeling_aging_timeseries,
        modeling_voltage_dynamic=modeling_voltage_dynamic,
        modeling_voltage_dynamic_timeseries=modeling_voltage_dynamic_timeseries,
        rejected_log=rejected_log,
        config=cfg,
    )


def config_to_dict(config: CleaningConfig) -> dict:
    """Serialize a ``CleaningConfig`` to a plain dictionary."""
    return asdict(config)
