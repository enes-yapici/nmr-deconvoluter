"""Peak detection and line-shape deconvolution."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lmfit.model import ModelResult
from lmfit.models import (
    ConstantModel,
    GaussianModel,
    LorentzianModel,
    PseudoVoigtModel,
    VoigtModel,
)
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths

from .baseline import baseline_als
from .io import Spectrum

LINE_SHAPES = {
    "lorentzian": LorentzianModel,
    "gaussian": GaussianModel,
    "voigt": VoigtModel,
    "pseudovoigt": PseudoVoigtModel,
}


@dataclass
class DeconvolutionResult:
    spectrum: Spectrum
    """The (windowed) input spectrum."""
    baseline: np.ndarray
    """Estimated baseline (zeros when baseline correction is disabled)."""
    fit: ModelResult
    line_shape: str
    n_peaks: int
    scale: float = 1.0
    """The fit runs on a normalised signal; multiply by this to get original units."""
    components: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def corrected(self) -> np.ndarray:
        return self.spectrum.intensity - self.baseline

    @property
    def best_fit(self) -> np.ndarray:
        return self.fit.best_fit * self.scale

    @property
    def r_squared(self) -> float:
        y = self.corrected
        ss_res = np.sum((y - self.best_fit) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return float(1.0 - ss_res / ss_tot)

    def peak_table(self) -> pd.DataFrame:
        """One row per fitted peak: center, FWHM, height, area and relative area."""
        p = self.fit.params
        s = self.scale

        def err(name: str, factor: float = 1.0) -> float:
            e = p[name].stderr
            return np.nan if e is None else e * factor

        rows = []
        for i in range(1, self.n_peaks + 1):
            pre = f"p{i}_"
            rows.append(
                {
                    "spectrum": self.spectrum.label,
                    "peak": i,
                    "center_ppm": p[pre + "center"].value,
                    "center_err": err(pre + "center"),
                    "fwhm_ppm": p[pre + "fwhm"].value,
                    "height": p[pre + "height"].value * s,
                    "area": p[pre + "amplitude"].value * s,
                    "area_err": err(pre + "amplitude", s),
                }
            )
        table = pd.DataFrame(rows).sort_values("center_ppm", ascending=False)
        total = table["area"].sum()
        table["area_percent"] = 100.0 * table["area"] / total if total else np.nan
        table["peak"] = range(1, len(table) + 1)
        table["r_squared"] = self.r_squared
        return table.reset_index(drop=True)


def _noise_level(y: np.ndarray) -> float:
    """Robust noise estimate from point-to-point differences (MAD)."""
    d = np.diff(y)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def detect_peaks(
    ppm: np.ndarray,
    y: np.ndarray,
    prominence: float = 0.02,
    shoulder_prominence: float | None = 0.1,
    smoothing: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Find candidate peaks.

    Returns ``(indices, widths)`` sorted strongest first, where ``widths`` is
    the estimated FWHM in data points.

    A peak must stand out by ``prominence`` × max(y) and by at least five
    times the noise level. Unless ``shoulder_prominence`` is None, minima of
    the smoothed second derivative whose prominence exceeds that fraction of
    its maximum are added too; this picks up overlapping peaks that have no
    local maximum of their own. Lower values find more shoulders.
    """
    n = len(y)
    smoothing = smoothing or max(2, n // 200)
    smooth = gaussian_filter1d(y, sigma=smoothing)
    ymax = np.max(smooth)
    threshold = max(prominence * ymax, 5 * _noise_level(y))

    peaks, _ = find_peaks(smooth, prominence=threshold)
    if peaks.size == 0:
        peaks = np.array([int(np.argmax(smooth))])
    widths = list(peak_widths(smooth, peaks, rel_height=0.5)[0])
    candidates = list(peaks)

    if shoulder_prominence is not None:
        # Second derivatives amplify noise, so smooth on the scale of the
        # narrowest real peak rather than a fixed number of points.
        d2_sigma = max(smoothing, min(widths) / 5)
        d2 = np.gradient(np.gradient(gaussian_filter1d(y, sigma=d2_sigma)))
        shoulders, _ = find_peaks(-d2, prominence=shoulder_prominence * np.max(-d2))
        min_sep = max(2 * smoothing, min(widths) / 3)
        for sh in shoulders:
            # A shoulder must be concave and sit clearly above the noise.
            if d2[sh] >= 0 or smooth[sh] < threshold:
                continue
            if all(abs(sh - c) > min_sep for c in candidates):
                nearest = int(np.argmin([abs(sh - c) for c in candidates]))
                candidates.append(sh)
                widths.append(widths[nearest])

    order = np.argsort([-smooth[i] for i in candidates])
    return np.asarray(candidates, dtype=int)[order], np.asarray(widths, dtype=float)[order]


def _initial_guesses(
    ppm: np.ndarray,
    y: np.ndarray,
    n_peaks: int | None,
    prominence: float,
    shoulder_prominence: float | None,
) -> list[tuple[float, float, float]]:
    """(center, fwhm, height) starting values for each component."""
    step = abs(np.median(np.diff(ppm)))
    idx, widths = detect_peaks(ppm, y, prominence, shoulder_prominence)
    widths = np.clip(widths, 3, None) * step
    guesses = [(ppm[i], w, y[i]) for i, w in zip(idx, widths)]

    if n_peaks is None:
        return guesses
    if len(guesses) >= n_peaks:
        return guesses[:n_peaks]

    # More components requested than visible features: spread the extra ones
    # symmetrically around the strongest peak, within roughly its FWHM.
    c0, w0, h0 = guesses[0]
    extra = n_peaks - len(guesses)
    offsets = []
    k = 1
    while len(offsets) < extra:
        offsets.append(k)
        if len(offsets) < extra:
            offsets.append(-k)
        k += 1
    spacing = w0 / (extra + 1)
    for o in offsets:
        guesses.append((c0 + o * spacing, w0, h0 * 0.3))
    return guesses


def _fit_components(
    x: np.ndarray,
    yn: np.ndarray,
    guesses: list[tuple[float, float, float]],
    line_shape: str,
    shift_limit: float,
) -> ModelResult:
    step = abs(np.median(np.diff(x)))
    span = x.max() - x.min()

    model = ConstantModel(prefix="bg_")
    params = model.make_params(c=0.0)
    params["bg_c"].set(min=-0.5, max=0.5)

    shape_cls = LINE_SHAPES[line_shape]
    for i, (c, w, h) in enumerate(guesses, start=1):
        m = shape_cls(prefix=f"p{i}_")
        p = m.make_params()
        p[f"p{i}_center"].set(
            value=c, min=max(x.min(), c - shift_limit), max=min(x.max(), c + shift_limit)
        )
        # Cap the width so a component cannot turn into a pseudo-baseline.
        p[f"p{i}_sigma"].set(value=min(w / 2, span / 4), min=step / 2, max=span / 4)
        # For a Lorentzian, area = height * pi * sigma; close enough as a start for the others.
        p[f"p{i}_amplitude"].set(value=max(h, 1e-3) * np.pi * w / 2, min=0)
        params.update(p)
        model = model + m

    return model.fit(yn, params, x=x)


def deconvolute(
    spectrum: Spectrum,
    n_peaks: int | None = None,
    line_shape: str = "lorentzian",
    baseline: bool = True,
    baseline_lam: float = 1e7,
    baseline_p: float = 1e-5,
    prominence: float = 0.02,
    shoulder_prominence: float | None = 0.1,
    max_center_shift: float | None = None,
    min_area_fraction: float = 0.005,
) -> DeconvolutionResult:
    """Fit a sum of line shapes (plus a constant offset) to ``spectrum``.

    Parameters
    ----------
    spectrum : Spectrum
        Usually a window around the region of interest (see ``Spectrum.window``).
    n_peaks : int, optional
        Number of components. If omitted, it is taken from peak detection and
        components that end up with less than ``min_area_fraction`` of the total
        area are dropped (followed by a refit).
    line_shape : {"lorentzian", "gaussian", "voigt", "pseudovoigt"}
    baseline : bool
        Subtract an asymmetric-least-squares baseline before fitting.
    baseline_lam, baseline_p : float
        Parameters of :func:`baseline_als`.
    prominence : float
        Relative prominence threshold used for peak detection.
    shoulder_prominence : float or None
        Sensitivity of shoulder detection (see :func:`detect_peaks`); None disables it.
    max_center_shift : float, optional
        How far (ppm) each center may move from its initial guess. Defaults to
        the full window.
    min_area_fraction : float
        Pruning threshold used in automatic mode.
    """
    if line_shape not in LINE_SHAPES:
        raise ValueError(f"line_shape must be one of {sorted(LINE_SHAPES)}")

    x = spectrum.ppm
    base = baseline_als(spectrum.intensity, baseline_lam, baseline_p) if baseline else np.zeros_like(x)
    y = spectrum.intensity - base

    # Work with a normalised signal so parameter scales are well conditioned.
    scale = float(np.max(np.abs(y))) or 1.0
    yn = y / scale

    guesses = _initial_guesses(x, yn, n_peaks, prominence, shoulder_prominence)
    shift_limit = max_center_shift if max_center_shift is not None else x.max() - x.min()
    fit = _fit_components(x, yn, guesses, line_shape, shift_limit)

    if n_peaks is None and len(guesses) > 1:
        p = fit.params
        areas = np.array([p[f"p{i}_amplitude"].value for i in range(1, len(guesses) + 1)])
        keep = areas >= min_area_fraction * areas.sum()
        if not keep.all():
            guesses = [
                (p[f"p{i}_center"].value, p[f"p{i}_fwhm"].value, p[f"p{i}_height"].value)
                for i in np.flatnonzero(keep) + 1
            ]
            fit = _fit_components(x, yn, guesses, line_shape, shift_limit)

    components = {
        k: v * scale for k, v in fit.eval_components(x=x).items() if not k.startswith("bg_")
    }

    return DeconvolutionResult(
        spectrum=spectrum,
        baseline=base,
        fit=fit,
        line_shape=line_shape,
        n_peaks=len(guesses),
        scale=scale,
        components=components,
    )
