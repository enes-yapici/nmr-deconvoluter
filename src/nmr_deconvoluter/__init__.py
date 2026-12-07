"""Peak deconvolution for 1D NMR spectra."""

__version__ = "0.1.0"

from .baseline import baseline_als
from .fitting import DeconvolutionResult, deconvolute, detect_peaks
from .io import Spectrum, load_csv, load_spectra

__all__ = [
    "DeconvolutionResult",
    "Spectrum",
    "baseline_als",
    "deconvolute",
    "detect_peaks",
    "load_csv",
    "load_spectra",
]
