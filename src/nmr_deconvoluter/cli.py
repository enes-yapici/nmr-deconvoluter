"""Command-line interface: ``nmr-deconvolute spectra.csv [options]``."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .fitting import LINE_SHAPES, deconvolute
from .io import load_spectra


def _safe_name(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_") or "spectrum"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nmr-deconvolute",
        description="Deconvolute overlapping peaks in 1D NMR spectra stored as CSV.",
    )
    p.add_argument("csv", type=Path, help="CSV file: one chemical-shift column + intensity column(s)")
    p.add_argument("-c", "--column", action="append", dest="columns",
                   help="Intensity column to fit (repeatable). Default: all columns.")
    p.add_argument("--shift-column", help="Name of the chemical-shift column (auto-detected by default)")
    p.add_argument("--center", type=float,
                   help="Center of the fitting window in ppm. Default: the most intense point.")
    p.add_argument("--width", type=float, default=0.5,
                   help="Half-width of the fitting window in ppm (default: 0.5)")
    p.add_argument("-n", "--n-peaks", type=int,
                   help="Number of components. Default: detected automatically.")
    p.add_argument("--shape", choices=sorted(LINE_SHAPES), default="lorentzian",
                   help="Line shape (default: lorentzian)")
    p.add_argument("--prominence", type=float, default=0.02,
                   help="Relative prominence for peak detection (default: 0.02)")
    p.add_argument("--shoulder-sensitivity", type=float, default=0.1, metavar="S",
                   help="Shoulder detection threshold; lower finds more shoulders, 0 disables "
                        "(default: 0.1)")
    p.add_argument("--no-baseline", action="store_true", help="Disable ALS baseline correction")
    p.add_argument("--baseline-lam", type=float, default=1e7, help="ALS smoothness (default: 1e7)")
    p.add_argument("--baseline-p", type=float, default=1e-5, help="ALS asymmetry (default: 1e-5)")
    p.add_argument("-o", "--output", type=Path, default=Path("results"),
                   help="Output directory (default: ./results)")
    p.add_argument("--no-plots", action="store_true", help="Do not save PNG plots")
    p.add_argument("--show", action="store_true", help="Show plots interactively")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plotting import plot_result

    spectra = load_spectra(args.csv, args.columns, args.shift_column)
    args.output.mkdir(parents=True, exist_ok=True)

    tables = []
    for spec in spectra:
        center = args.center if args.center is not None else spec.max_position()
        region = spec.window(center, args.width)
        result = deconvolute(
            region,
            n_peaks=args.n_peaks,
            line_shape=args.shape,
            baseline=not args.no_baseline,
            baseline_lam=args.baseline_lam,
            baseline_p=args.baseline_p,
            prominence=args.prominence,
            shoulder_prominence=args.shoulder_sensitivity or None,
        )
        table = result.peak_table()
        tables.append(table)
        hint = ""
        if args.n_peaks is None and result.r_squared < 0.99:
            hint = "  (poor fit: try --n-peaks N or a lower --shoulder-sensitivity)"
        print(f"{spec.label:>12}: {result.n_peaks} peaks, R² = {result.r_squared:.5f}{hint}")

        if not args.no_plots or args.show:
            fig = plot_result(result)
            if not args.no_plots:
                fig.savefig(args.output / f"{_safe_name(spec.label)}.png", dpi=150)
            if args.show:
                plt.show()
            plt.close(fig)

    all_peaks = pd.concat(tables, ignore_index=True)
    out_csv = args.output / "peaks.csv"
    all_peaks.to_csv(out_csv, index=False)
    print(f"\nPeak table written to {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
