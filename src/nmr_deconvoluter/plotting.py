"""Plotting helpers."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .fitting import DeconvolutionResult


def plot_result(result: DeconvolutionResult, ax: Axes | None = None) -> Figure:
    """Plot data, fit, individual components and residuals (NMR convention: ppm axis reversed)."""
    if ax is None:
        fig, (ax, ax_res) = plt.subplots(
            2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [4, 1]}
        )
    else:
        fig, ax_res = ax.figure, None

    x = result.spectrum.ppm
    y = result.corrected
    ax.plot(x, y, color="black", lw=1.2, label="Data (baseline-corrected)")
    ax.plot(x, result.best_fit, color="tab:red", lw=1.5, label="Fit")
    # Number peaks from high to low ppm, matching DeconvolutionResult.peak_table().
    centers = {name: result.fit.params[name + "center"].value for name in result.components}
    for k, name in enumerate(sorted(centers, key=centers.get, reverse=True), start=1):
        comp = result.components[name]
        ax.fill_between(x, comp, alpha=0.25, lw=0)
        ax.plot(x, comp, lw=0.8, ls="--", label=f"Peak {k} ({centers[name]:.3f} ppm)")
    title = result.spectrum.label or "Spectrum"
    ax.set_title(f"{title}  —  {result.n_peaks} × {result.line_shape},  R² = {result.r_squared:.4f}")
    ax.set_ylabel("Intensity")
    ax.legend(fontsize="small", ncol=2 if result.n_peaks > 5 else 1)
    ax.invert_xaxis()

    if ax_res is not None:
        ax_res.plot(x, y - result.best_fit, color="gray", lw=0.8)
        ax_res.axhline(0, color="black", lw=0.5)
        ax_res.set_ylabel("Residual")
        ax_res.set_xlabel("Chemical shift (ppm)")
    else:
        ax.set_xlabel("Chemical shift (ppm)")

    fig.tight_layout()
    return fig
