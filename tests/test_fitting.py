import numpy as np
import pandas as pd
import pytest

from nmr_deconvoluter import Spectrum, baseline_als, deconvolute, detect_peaks, load_spectra
from nmr_deconvoluter.cli import main


def lorentzian(x, center, fwhm, area):
    g = fwhm / 2
    return area / np.pi * g / ((x - center) ** 2 + g**2)


TRUE_PEAKS = [(4.78, 0.03, 10.0), (4.72, 0.04, 6.0), (4.66, 0.035, 4.0)]


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(1)
    x = np.linspace(4.2, 5.2, 2000)
    y = sum(lorentzian(x, *p) for p in TRUE_PEAKS) + 1.0 + rng.normal(0, 0.2, x.size)
    return Spectrum(x, y, "synthetic")


def test_recovers_known_peaks(synthetic):
    result = deconvolute(synthetic, n_peaks=3, baseline=False)
    table = result.peak_table()
    assert result.r_squared > 0.99
    # Table is sorted by descending ppm, as are TRUE_PEAKS.
    for (_, row), (c, w, a) in zip(table.iterrows(), TRUE_PEAKS):
        assert row.center_ppm == pytest.approx(c, abs=0.003)
        assert row.fwhm_ppm == pytest.approx(w, rel=0.1)
        assert row.area == pytest.approx(a, rel=0.1)
    assert table.area_percent.sum() == pytest.approx(100)


def test_automatic_peak_count(synthetic):
    result = deconvolute(synthetic, baseline=False)
    assert result.n_peaks == 3
    idx, _ = detect_peaks(synthetic.ppm, synthetic.intensity)
    assert len(idx) == 3


def test_scale_invariance(synthetic):
    big = Spectrum(synthetic.ppm, synthetic.intensity * 1e4)
    a = deconvolute(synthetic, n_peaks=3, baseline=False).peak_table()
    b = deconvolute(big, n_peaks=3, baseline=False).peak_table()
    np.testing.assert_allclose(b.area, a.area * 1e4, rtol=1e-3)


def test_baseline_als_follows_slope():
    x = np.linspace(0, 1, 500)
    base = 2 + 3 * x
    y = base + lorentzian(x, 0.5, 0.02, 1.0)
    est = baseline_als(y)
    assert np.max(np.abs(est - base)) < 0.1


def test_descending_axis_is_normalised():
    s = Spectrum([3.0, 2.0, 1.0], [1.0, 2.0, 3.0])
    assert list(s.ppm) == [1.0, 2.0, 3.0]
    assert list(s.intensity) == [3.0, 2.0, 1.0]


def test_cli_end_to_end(tmp_path, synthetic):
    csv = tmp_path / "data.csv"
    pd.DataFrame({"Chemical Shift (ppm)": synthetic.ppm, "t0": synthetic.intensity}).to_csv(csv, index=False)
    out = tmp_path / "out"
    assert main([str(csv), "-n", "3", "--no-baseline", "-o", str(out)]) == 0
    peaks = pd.read_csv(out / "peaks.csv")
    assert len(peaks) == 3
    assert (out / "t0.png").exists()
    assert len(load_spectra(csv)) == 1
