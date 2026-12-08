# HB-PINN Battery Prognosis (v2 Rebuild)

A clean, leak-free Python implementation of **Hybrid Bayesian Physics-Informed Neural Networks (HB-PINN)** for lithium-ion battery prognosis, grounded in [Nascimento et al., *Scientific Reports* (2023)](https://doi.org/10.1038/s41598-023-33018-0) and extended with rest-induced capacity regeneration modeling across **all 34 batteries** in the NASA Ames Set #5 dataset.

> **Branch status (`v2-rebuild`)**: Completed **Step 1 — Clean Data Foundation** covering all 34 NASA Set #5 cells across all 9 official experimental batches. Legacy v1 code and artifacts remain preserved on `main`.

## Step 1: Unbiased, Physics-First Clean Data Foundation

The v2 data pipeline (`src/hbpinn_battery/data/`) processes **every cell and every cycle** objectively without legacy v1 subset selection:

1. **Two distinct, objective validity flags** (never discarding valid voltage physics because of a 2.7 V capacity artifact):
   - `is_valid_discharge`: keeps all physically valid discharge waveforms (including cold 4 A cycles in `B0041–B0044`, multi-temperature/multi-load cycles in `B0038–B0040`, square-wave pulse cycles in `B0025–B0028`, and partial/early-stopped discharges) for ODE-RNN voltage physics.
   - `is_valid_capacity_obs`: tracks valid 2.7 V reference-capacity observations with regime-aware isolated glitch detection (comparing only within the same `(ambient_temp_c, load_regime)`).
2. **Physical units & zero future leakage**:
   - Uses physical `capacity_ah` (Ah), `integrated_ah` (Ah), and strictly prospective `energy_age_kwh` (kWh), matching Nascimento et al. (2023).
   - Removes retrospective `E / E_max`, removes test-cycle `capacity_ah` SOC leakage, and aligns EIS `re_ohm` / `rct_ohm` strictly backward in time.
3. **All 9 official NASA Set #5 batches & regeneration preservation**:
   - Maps all 34 cells to `Batch_1`–`Batch_9` matching the official NASA `README` files, and extracts wall-clock `cycle["time"]` to compute `rest_time_h` without flattening local peaks or troughs.

## Quick Start

```bash
python scripts/01_clean_nasa_dataset.py --raw-dir "../nasa_raw_data/5. Battery Data Set/extracted" --out-dir data/processed
python -m pytest -v
```

### Generated Outputs (`data/processed/`, gitignored)

- `discharge_timeseries_clean.csv` — trimmed, leak-free time-step discharge profiles across all valid waveforms
- `cycle_summary_all.csv` / `cycle_summary_valid_discharge.csv` / `cycle_summary_valid_capacity.csv`
- `impedance_summary.csv` — all EIS `Re` / `Rct` measurements aligned to causal cumulative energy
- `cleaning_audit.csv` & `data_cleaning_report.md` — full 34-battery, 9-batch audit report
- `figures/01_*.png` – `05_*.png` — unbiased diagnostic plots covering all 34 batteries and all 9 batches
