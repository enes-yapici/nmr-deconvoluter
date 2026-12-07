"""Generate a small synthetic NMR data set so the tool can be tried without real data.

Three overlapping Lorentzians on a sloped baseline with noise. The relative
intensity of the components changes over time, mimicking a reaction monitored
by NMR. Writes ``examples/example_spectra.csv``.

    python examples/make_example_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd


def lorentzian(x, center, fwhm, area):
    g = fwhm / 2
    return area / np.pi * g / ((x - center) ** 2 + g**2)


def main() -> None:
    rng = np.random.default_rng(0)
    ppm = np.linspace(3.5, 6.0, 2500)
    data = {"Chemical shift (ppm)": ppm}
    for t in [0, 30, 60, 90, 120]:
        k = t / 120
        y = (
            lorentzian(ppm, 4.78, 0.030, 10.0 * (1 - 0.6 * k))
            + lorentzian(ppm, 4.72, 0.040, 6.0)
            + lorentzian(ppm, 4.66, 0.035, 2.0 + 5.0 * k)
            + 2.0 + 0.8 * (ppm - 4.7)          # sloped baseline
            + rng.normal(0, 0.5, ppm.size)      # noise
        )
        data[f"{t} min"] = y
    out = Path(__file__).with_name("example_spectra.csv")
    pd.DataFrame(data).to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
