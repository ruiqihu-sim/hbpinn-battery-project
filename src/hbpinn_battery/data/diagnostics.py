"""High-quality acceptance figures and audit report for strictly modeling-ready NASA Set #5 data."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .cleaning import CleanedDataset

REGIME_DISPLAY_ORDER = [
    ("24C | 2A_CC", "24°C | 2A CC"),
    ("24C | 4A_CC", "24°C | 4A CC"),
    ("43C | 4A_CC", "43°C | 4A CC"),
    ("4C | 1A_CC", "4°C | 1A CC"),
    ("4C | 2A_CC", "4°C | 2A CC"),
]


def _plot_before_vs_after_cleaning(dataset: CleanedDataset, path: Path) -> None:
    """Compare raw vs cleaned capacity curves on representative dirty batteries."""
    cs = dataset.cycle_summary
    audit = dataset.cleaning_audit

    preferred = ["B0033", "B0026", "B0029", "B0045", "B0050", "B0046"]
    available = set(cs["battery_id"].unique()) if not cs.empty else set()
    chosen = [b for b in preferred if b in available]

    if not chosen and not cs.empty:
        # Fallback for small synthetic test datasets
        counts = (
            cs.groupby("battery_id")["is_valid_capacity_obs"]
            .apply(lambda s: int((~s).sum()))
            .sort_values(ascending=False)
        )
        chosen = counts.index[:6].tolist()

    n_panels = max(len(chosen), 1)
    ncols = min(3, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.1 * nrows), squeeze=False)

    split_map = (
        dict(zip(audit["battery_id"], audit["dataset_split"])) if not audit.empty else {}
    )
    regime_map = (
        dict(zip(audit["battery_id"], audit["operating_regime"])) if not audit.empty else {}
    )

    for ax, bid in zip(axes.flat, chosen):
        g = cs[cs["battery_id"] == bid].sort_values("discharge_index")
        raw_finite = g[np.isfinite(g["capacity_ah"]) & (g["capacity_ah"] > 0.0)]
        removed = raw_finite[~raw_finite["is_valid_capacity_obs"]]
        clean = g[g["is_valid_capacity_obs"]]

        if not raw_finite.empty:
            ax.plot(
                raw_finite["energy_age_kwh"],
                raw_finite["capacity_ah"],
                color="#9ca3af",
                linestyle="--",
                linewidth=1.2,
                alpha=0.85,
                label="Raw observations",
                zorder=2,
            )
        if not removed.empty:
            ax.scatter(
                removed["energy_age_kwh"],
                removed["capacity_ah"],
                color="#dc2626",
                marker="x",
                s=46,
                linewidths=1.5,
                label=f"Removed bad cycles (n={len(removed)})",
                zorder=5,
            )
        if not clean.empty:
            ax.plot(
                clean["energy_age_kwh"],
                clean["capacity_ah"],
                color="#1d4ed8",
                linewidth=1.6,
                label=f"Cleaned series (n={len(clean)})",
                zorder=4,
            )

        split_tag = split_map.get(bid, "").upper().replace("MODELING_", "")
        reg_tag = regime_map.get(bid, "")
        ax.set_title(f"{bid} ({reg_tag}) [{split_tag}]", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Prospective cumulative energy E (kWh)", fontsize=8.5)
        ax.set_ylabel("Capacity (Ah)", fontsize=8.5)
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7.5, loc="best")

    for ax in axes.flat[len(chosen) :]:
        ax.axis("off")

    fig.suptitle(
        "Before vs After Cycle-Level Cleaning on Typical Dirty Batteries",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_clean_aging_fleets(dataset: CleanedDataset, path: Path) -> None:
    """Plot ONLY admitted modeling_aging_clean batteries grouped by homogeneous regime."""
    clean = dataset.modeling_aging_clean
    if clean.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.text(0.5, 0.5, "No batteries admitted to modeling_aging_clean", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
        return

    observed_regimes = list(dict.fromkeys(clean["operating_regime"].tolist()))
    ordered_regimes: list[tuple[str, str]] = []
    for key, label in REGIME_DISPLAY_ORDER:
        if key in observed_regimes:
            ordered_regimes.append((key, label))
    for key in observed_regimes:
        if key not in {k for k, _ in ordered_regimes}:
            ordered_regimes.append((key, key))

    n_panels = len(ordered_regimes)
    ncols = min(3, max(n_panels, 1))
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4.3 * nrows), squeeze=False)

    for ax, (reg_key, reg_label) in zip(axes.flat, ordered_regimes):
        sub = clean[clean["operating_regime"] == reg_key]
        long_rest_labeled = False
        for bid, grp in sub.groupby("battery_id", sort=True):
            grp = grp.sort_values("energy_age_kwh")
            ax.plot(
                grp["energy_age_kwh"],
                grp["capacity_ah"],
                linewidth=1.5,
                label=f"{bid} (n={len(grp)})",
            )
            lr = grp[grp["is_long_rest"]]
            if not lr.empty:
                ax.scatter(
                    lr["energy_age_kwh"],
                    lr["capacity_ah"],
                    color="#d95f02",
                    s=24,
                    zorder=5,
                    label="Rest >= 12 h" if not long_rest_labeled else None,
                )
                long_rest_labeled = True

        ax.set_title(f"{reg_label} (n_cells={sub['battery_id'].nunique()})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Prospective cumulative energy E (kWh)", fontsize=8.5)
        ax.set_ylabel("Capacity (Ah)", fontsize=8.5)
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7.6, loc="best")

    for ax in axes.flat[len(ordered_regimes) :]:
        ax.axis("off")

    n_cells = int(clean["battery_id"].nunique())
    n_cycles = len(clean)
    fig.suptitle(
        f"Clean Admitted Constant-Current Aging Fleets ({n_cells} Cells, {n_cycles:,} Clean Cycles)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_clean_eis_and_voltage(dataset: CleanedDataset, path: Path) -> None:
    """Top row: EIS Re (Ohm) for admitted aging fleets; Bottom row: CC & dynamic pulse voltage curves."""
    eis = dataset.impedance_summary
    clean_ids = (
        set(dataset.modeling_aging_clean["battery_id"].unique())
        if not dataset.modeling_aging_clean.empty
        else set()
    )
    valid_eis = (
        eis[eis["is_valid_eis"] & eis["battery_id"].isin(clean_ids)].copy()
        if not eis.empty and clean_ids
        else pd.DataFrame()
    )

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.6))

    # Top row: EIS Re (Ohm) grouped into 3 clean thermal/load buckets
    eis_groups = [
        ("24°C | 2A CC Fleet EIS", {"24C | 2A_CC"}),
        ("24°C & 43°C | 4A CC Fleet EIS", {"24C | 4A_CC", "43C | 4A_CC"}),
        ("4°C | 1A & 2A CC Fleet EIS", {"4C | 1A_CC", "4C | 2A_CC"}),
    ]
    used_any_eis = False
    for ax, (title, reg_set) in zip(axes[0], eis_groups):
        if not valid_eis.empty:
            sub = valid_eis[valid_eis["operating_regime"].isin(reg_set)]
            if sub.empty and not used_any_eis and reg_set == {"24C | 2A_CC"}:
                sub = valid_eis
            for bid, grp in sub.groupby("battery_id", sort=True):
                grp = grp.sort_values("cumulative_energy_kwh")
                ax.plot(
                    grp["cumulative_energy_kwh"],
                    grp["re_ohm"],
                    linewidth=1.35,
                    label=f"{bid} (n={len(grp)})",
                )
                used_any_eis = True
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Cumulative energy E (kWh)", fontsize=8.5)
        ax.set_ylabel("Ohmic resistance Re (Ohm)", fontsize=8.5)
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7.3, loc="best")

    # Bottom row: typical clean constant-current and dynamic/pulsed discharge voltage profiles
    ts_aging = dataset.modeling_aging_timeseries
    ts_dyn = dataset.modeling_voltage_dynamic_timeseries
    ts_all = dataset.discharge_timeseries

    voltage_showcase = [
        ("B0005", "CC Aging: B0005 (24°C, 2A CC)", ts_aging),
        ("B0046", "CC Aging: B0046 (4°C, 1A CC)", ts_aging),
        ("B0025", "Dynamic Voltage: B0025 (24°C, 4A Pulse)", ts_dyn),
    ]
    fallback_bids = sorted(ts_all["battery_id"].unique().tolist()) if not ts_all.empty else []

    for idx_panel, (ax, (pref_bid, title, source_ts)) in enumerate(zip(axes[1], voltage_showcase)):
        ts_use = source_ts if (not source_ts.empty and pref_bid in set(source_ts["battery_id"])) else ts_all
        bid = pref_bid if (not ts_use.empty and pref_bid in set(ts_use["battery_id"])) else (
            fallback_bids[idx_panel] if idx_panel < len(fallback_bids) else None
        )
        if bid is not None and not ts_use.empty:
            b_ts = ts_use[ts_use["battery_id"] == bid]
            cyc_list = sorted(b_ts["discharge_index"].unique().tolist())
            if cyc_list:
                pick = sorted(
                    set([cyc_list[0], cyc_list[len(cyc_list) // 2], cyc_list[-1]])
                )
                colors = ["#1b9e77", "#7570b3", "#d95f02"]
                for cyc_idx, col in zip(pick, colors):
                    seg = b_ts[b_ts["discharge_index"] == cyc_idx]
                    reg = seg["load_regime"].iloc[0]
                    t_amb = seg["ambient_temp_c"].iloc[0]
                    ax.plot(
                        seg["elapsed_s"] / 60.0,
                        seg["voltage_v"],
                        color=col,
                        linewidth=1.35,
                        label=f"Cycle #{cyc_idx} ({reg}, {t_amb:.0f}°C)",
                    )
                if bid != pref_bid:
                    title = f"Voltage Profile: {bid}"
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Elapsed discharge time (min)", fontsize=8.5)
        ax.set_ylabel("Terminal voltage (V)", fontsize=8.5)
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7.5, loc="best")

    fig.suptitle(
        "Admitted Aging Fleet EIS Ohmic Resistance (Re) & Typical CC / Pulsed Voltage Profiles",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _write_audit_markdown(dataset: CleanedDataset, figure_paths: dict[str, Path], report_path: Path) -> None:
    audit = dataset.cleaning_audit
    aging_audit = audit[audit["dataset_split"] == "modeling_aging_clean"] if not audit.empty else audit
    dyn_audit = audit[audit["dataset_split"] == "modeling_voltage_dynamic"] if not audit.empty else audit
    rej_audit = audit[audit["dataset_split"] == "rejected"] if not audit.empty else audit

    lines = [
        "# NASA Set #5 Modeling-Ready Data Cleaning Report (v2 Strict)",
        "",
        "## 1. Dataset Separation Summary",
        "",
        f"- **Admitted constant-current aging fleet (`modeling_aging_clean.csv`)**: **{len(aging_audit)} batteries**, "
        f"**{len(dataset.modeling_aging_clean):,} clean capacity cycles**, **{len(dataset.modeling_aging_timeseries):,} clean time steps**",
        f"- **Dynamic / pulsed / multi-load voltage test set (`modeling_voltage_dynamic.csv`)**: **{len(dyn_audit)} batteries**, "
        f"**{len(dataset.modeling_voltage_dynamic):,} valid discharge waveforms**, **{len(dataset.modeling_voltage_dynamic_timeseries):,} time steps**",
        f"- **Rejected batteries (`rejected_log.csv`)**: **{len(rej_audit)} batteries** (logged with objective numerical reasons and cycle-level QC flags)",
        "",
        "## 2. Admitted Constant-Current Aging Fleet",
        "",
        "| Battery | Operating Regime | Clean Cycles | Cap Range (Ah) | Init Stable Cap (Ah) | Max Non-Rest Drop (Ah) | Total E (kWh) |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in aging_audit.sort_values(["operating_regime", "battery_id"]).itertuples(index=False):
        lines.append(
            f"| {row.battery_id} | {row.operating_regime} | {row.n_valid_capacity_obs} | "
            f"{row.cap_min_ah:.3f}–{row.cap_max_ah:.3f} | {row.initial_stable_capacity_ah:.3f} | "
            f"{row.max_non_rest_drop_ah:.3f} | {row.total_energy_kwh:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Dynamic / Pulsed Voltage Test Set",
            "",
            "| Battery | Operating Regime | Valid Waveforms | Clean Cap Obs | Total E (kWh) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for row in dyn_audit.sort_values(["batch_id", "battery_id"]).itertuples(index=False):
        lines.append(
            f"| {row.battery_id} | {row.operating_regime} | {row.n_valid_discharge} | "
            f"{row.n_valid_capacity_obs} | {row.total_energy_kwh:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Rejected Batteries",
            "",
            "| Battery | Batch | Valid WF / Total | Clean Cap Obs | Init Stable Cap (Ah) | Max Non-Rest Drop (Ah) | Objective Rejection Reasons |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in rej_audit.sort_values(["batch_id", "battery_id"]).itertuples(index=False):
        init_s = f"{row.initial_stable_capacity_ah:.3f}" if np.isfinite(row.initial_stable_capacity_ah) else "—"
        lines.append(
            f"| {row.battery_id} | {row.batch_id} | {row.n_valid_discharge}/{row.n_discharge_total} | "
            f"{row.n_valid_capacity_obs} | {init_s} | {row.max_non_rest_drop_ah:.3f} | `{row.rejection_reasons}` |"
        )

    lines.extend(["", "## 5. Acceptance Figures", ""])
    for name, fpath in figure_paths.items():
        lines.append(f"- `{name}`: `{fpath.as_posix()}`")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def generate_cleaning_diagnostics(
    dataset: CleanedDataset,
    out_dir: str | Path,
) -> dict[str, Path]:
    """Generate the 3 modeling-readiness acceptance figures and markdown report."""
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Clear legacy figure files so only the 3 acceptance figures remain.
    for old_png in fig_dir.glob("*.png"):
        old_png.unlink()

    figure_paths = {
        "before_vs_after_cleaning": fig_dir / "01_before_vs_after_cleaning.png",
        "clean_aging_fleets": fig_dir / "02_clean_aging_fleets.png",
        "clean_eis_and_voltage": fig_dir / "03_clean_eis_and_voltage.png",
    }

    _plot_before_vs_after_cleaning(dataset, figure_paths["before_vs_after_cleaning"])
    _plot_clean_aging_fleets(dataset, figure_paths["clean_aging_fleets"])
    _plot_clean_eis_and_voltage(dataset, figure_paths["clean_eis_and_voltage"])

    report_path = out_dir / "data_cleaning_report.md"
    _write_audit_markdown(dataset, figure_paths, report_path)
    return {**figure_paths, "audit_report": report_path}
