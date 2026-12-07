"""Loading 1D NMR spectra exported as CSV."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Spectrum:
    """A single 1D spectrum: chemical shift axis (ppm) and intensity."""

    ppm: np.ndarray
    intensity: np.ndarray
    label: str = ""

    def __post_init__(self) -> None:
        self.ppm = np.asarray(self.ppm, dtype=float)
        self.intensity = np.asarray(self.intensity, dtype=float)
        if self.ppm.shape != self.intensity.shape:
            raise ValueError("ppm and intensity must have the same shape")
        # Keep the axis ascending so slicing and peak finding behave predictably.
        if self.ppm.size > 1 and self.ppm[0] > self.ppm[-1]:
            self.ppm = self.ppm[::-1].copy()
            self.intensity = self.intensity[::-1].copy()

    def window(self, center: float, half_width: float) -> "Spectrum":
        """Return the region ``center ± half_width`` ppm."""
        mask = (self.ppm >= center - half_width) & (self.ppm <= center + half_width)
        if mask.sum() < 10:
            raise ValueError(
                f"Window {center:.3f} ± {half_width:.3f} ppm contains only "
                f"{mask.sum()} points; choose a wider window."
            )
        return Spectrum(self.ppm[mask], self.intensity[mask], self.label)

    def max_position(self) -> float:
        """Chemical shift of the most intense point."""
        return float(self.ppm[np.argmax(self.intensity)])


def _find_shift_column(columns: list[str]) -> str:
    for col in columns:
        name = col.lower()
        if "ppm" in name or "shift" in name:
            return col
    # Fall back to the first column, which is how most NMR software exports.
    return columns[0]


def load_csv(
    path: str | Path,
    shift_column: str | None = None,
    columns: list[str] | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Load a CSV with one chemical-shift column and one or more intensity columns.

    The shift column is detected automatically (a header containing "ppm" or
    "shift", otherwise the first column) unless ``shift_column`` is given.
    If ``columns`` is given only those intensity columns are read, which is
    much faster for large files.

    Returns the ppm axis and a DataFrame holding only the intensity columns.
    """
    header = [str(c).strip() for c in pd.read_csv(path, nrows=0).columns]
    col = shift_column or _find_shift_column(header)
    wanted = [col] + list(columns or [])
    missing = [c for c in wanted if c not in header]
    if missing:
        raise KeyError(f"Columns not found: {missing}. Available: {header}")

    usecols = None if not columns else [i for i, h in enumerate(header) if h in wanted]
    df = pd.read_csv(path, usecols=usecols)
    df.columns = [str(c).strip() for c in df.columns]
    ppm = df[col].to_numpy(dtype=float)
    intensities = df.drop(columns=[col]).apply(pd.to_numeric, errors="coerce")
    intensities = intensities.dropna(axis=1, how="all")
    if columns:
        intensities = intensities[list(columns)]
    return ppm, intensities


def load_spectra(
    path: str | Path,
    columns: list[str] | None = None,
    shift_column: str | None = None,
) -> list[Spectrum]:
    """Load the requested intensity columns (all of them by default) as spectra."""
    ppm, intensities = load_csv(path, shift_column, columns)
    return [Spectrum(ppm, intensities[c].to_numpy(), label=c) for c in intensities.columns]
