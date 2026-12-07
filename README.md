# NMR Deconvoluter

Separate overlapping peaks in 1D NMR spectra by fitting a sum of line shapes
(Lorentzian, Gaussian, Voigt or pseudo-Voigt). Spectra are read from CSV
files, so the tool works with exports from MestReNova, TopSpin, Delta and
similar software. It handles a whole time series (e.g. reaction monitoring)
in a single run.

![Example fit](docs/example_fit.png)

## Features

- **Baseline correction** with asymmetric least squares (Eilers & Boelens, 2005)
- **Automatic peak detection**, including *shoulders* (overlapping peaks with
  no local maximum), found from the second derivative
- **Manual component count** (`--n-peaks`) for broad, unresolved signals
- **Peak table** with center, FWHM, height, area, relative area (%) and
  standard errors, for every spectrum in the file
- **Plots** with individual components and residuals
- Usable as a **command-line tool** or as a **Python library**

## Installation

```bash
git clone https://github.com/<your-username>/nmr-deconvoluter.git
cd nmr-deconvoluter
python -m venv .venv && source .venv/bin/activate
pip install .
```

Requires Python ≥ 3.9.

## Input format

A CSV file with one chemical-shift column and one or more intensity columns:

```csv
Chemical shift (ppm),t0,10 min,30 min
-26.4287,-0.00078,0.00071,-0.00203
...
```

The chemical-shift column is detected automatically (a header containing
`ppm` or `shift`, otherwise the first column). The axis may be ascending or
descending.

## Quick start

Generate a synthetic data set (three overlapping peaks whose ratio changes
over time) and deconvolute it:

```bash
python examples/make_example_data.py
nmr-deconvolute examples/example_spectra.csv -o results
```

```
       0 min: 3 peaks, R² = 0.99979
      30 min: 3 peaks, R² = 0.99979
      ...
Peak table written to results/peaks.csv
```

`results/` contains `peaks.csv` and one PNG per spectrum.

## Command-line usage

```bash
# Fit every column, window = ±0.5 ppm around the tallest point
nmr-deconvolute data.csv

# Only some columns, a specific region, 4 Voigt components
nmr-deconvolute data.csv -c "t0" -c "60 min" --center 4.70 --width 0.3 -n 4 --shape voigt

# Show plots interactively instead of only saving them
nmr-deconvolute data.csv -c "210 min" --show
```

| Option | Default | Description |
|---|---|---|
| `-c, --column` | all | Intensity column to fit (repeatable) |
| `--center` | tallest point | Center of the fitting window (ppm) |
| `--width` | `0.5` | Half-width of the fitting window (ppm) |
| `-n, --n-peaks` | auto | Number of components |
| `--shape` | `lorentzian` | `lorentzian`, `gaussian`, `voigt`, `pseudovoigt` |
| `--prominence` | `0.02` | Minimum peak prominence, relative to the maximum |
| `--shoulder-sensitivity` | `0.1` | Lower values detect more shoulders; `0` disables |
| `--no-baseline` | | Skip baseline correction |
| `--baseline-lam`, `--baseline-p` | `1e7`, `1e-5` | ALS smoothness and asymmetry |
| `-o, --output` | `results` | Output directory |
| `--no-plots` / `--show` | | Skip saving plots / display them |

Run `nmr-deconvolute --help` for the full list.

### Choosing the number of components

Automatic detection only adds a component where the data shows a peak or a
clear shoulder. A broad signal that hides several contributions (e.g. an
exchange-broadened water/H₂O₂ resonance) may be fitted with a single line and
a low R². In that case set `--n-peaks` explicitly and check the residual plot.
More components always lower the residual, so choose the smallest number that
leaves no structure in the residuals and gives physically sensible widths.

## Python API

```python
from nmr_deconvoluter import load_spectra, deconvolute
from nmr_deconvoluter.plotting import plot_result

spectra = load_spectra("data.csv", columns=["t0", "60 min"])
for spec in spectra:
    region = spec.window(center=4.70, half_width=0.3)
    result = deconvolute(region, n_peaks=3, line_shape="lorentzian")
    print(result.peak_table())
    plot_result(result).savefig(f"{spec.label}.png")
```

`result.fit` is the underlying [lmfit](https://lmfit.github.io/lmfit-py/)
`ModelResult`, so `result.fit.fit_report()` gives the full statistics.

## Output columns (`peaks.csv`)

| Column | Meaning |
|---|---|
| `spectrum` | Source column name |
| `peak` | Peak number, from high to low ppm |
| `center_ppm`, `center_err` | Peak position and its standard error |
| `fwhm_ppm` | Full width at half maximum |
| `height` | Peak height |
| `area`, `area_err` | Integrated area and its standard error |
| `area_percent` | Share of the total fitted area in that spectrum |
| `r_squared` | Goodness of fit for that spectrum |

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT, see [LICENSE](LICENSE).
