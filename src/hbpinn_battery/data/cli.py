"""Command-line interface for cleaning raw NASA Set #5 battery data."""

import argparse
from pathlib import Path

from .cleaning import CleaningConfig, clean_nasa_dataset
from .diagnostics import generate_cleaning_diagnostics
from .loader import find_mat_files


def default_raw_dir() -> Path:
    """Resolve default location of the external NASA Set #5 directory."""
    project_root = Path(__file__).resolve().parents[3]
    return project_root.parent / "nasa_raw_data" / "5. Battery Data Set" / "extracted"


def default_out_dir() -> Path:
    """Resolve default output directory inside the repository."""
    project_root = Path(__file__).resolve().parents[3]
    return project_root / "data" / "processed"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clean NASA Set #5 .mat files into leak-free v2 tables and diagnostics."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=default_raw_dir(),
        help="Directory containing NASA Set #5 .mat files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_out_dir(),
        help="Output directory for cleaned CSV tables, figures, and audit report.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating diagnostic plots and markdown report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    mat_files = find_mat_files(args.raw_dir)
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found under: {args.raw_dir}")

    print(f"Found {len(mat_files)} .mat files in {args.raw_dir}")
    dataset = clean_nasa_dataset(mat_files, config=CleaningConfig())
    saved = dataset.save(args.out_dir)

    print(f"Saved cleaned tables to {args.out_dir}:")
    for key, path in saved.items():
        print(f"  - {key}: {path.name}")

    if not args.no_plots:
        diag_paths = generate_cleaning_diagnostics(dataset, args.out_dir)
        print(f"Generated diagnostics ({len(diag_paths)} artifacts) in {args.out_dir}")

    audit = dataset.cleaning_audit
    n_aging = int((audit["dataset_split"] == "modeling_aging_clean").sum())
    n_dyn = int((audit["dataset_split"] == "modeling_voltage_dynamic").sum())
    n_rej = int((audit["dataset_split"] == "rejected").sum())
    print(
        f"\nSummary ({len(audit)} batteries total):\n"
        f"  - modeling_aging_clean:     {n_aging} batteries | "
        f"{len(dataset.modeling_aging_clean):,} clean cycles | "
        f"{len(dataset.modeling_aging_timeseries):,} time steps\n"
        f"  - modeling_voltage_dynamic: {n_dyn} batteries | "
        f"{len(dataset.modeling_voltage_dynamic):,} valid waveforms | "
        f"{len(dataset.modeling_voltage_dynamic_timeseries):,} time steps\n"
        f"  - rejected:                 {n_rej} batteries | "
        f"{len(dataset.rejected_log):,} rejected log rows\n"
        f"  - valid EIS records:        {int(dataset.impedance_summary['is_valid_eis'].sum()):,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
