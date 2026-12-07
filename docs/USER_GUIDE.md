# DRTtools 2.1.6 user guide

The [2.1.6 user manual (PDF)](DRTtools_2.1.6_User_Manual.pdf) is a LaTeX
edition of the original manual, updated for this release.
Its [LaTeX sources](latex/README.md) are included for rebuilding and editing.

This guide covers the GUI and the public functions of DRTtools 2.1.6: what
they compute, their options, and how to read the results. `help <function>`
gives the full field lists. [`CHANGELOG.md`](../CHANGELOG.md) lists what
changed from the legacy DRTtools and from 2.0.10.

1. [The GUI](#1-the-gui)
2. [Model, units and data import](#2-model-units-and-data-import)
3. [Options of the public functions](#3-options-of-the-public-functions)
4. [The relaxation-time grid](#4-the-relaxation-time-grid)
5. [Kernels and shape](#5-kernels-and-shape)
6. [Penalties, λ and automatic selection](#6-penalties-λ-and-automatic-selection)
7. [Weighting and the noise estimate](#7-weighting-and-the-noise-estimate)
8. [Bayesian credible bands](#8-bayesian-credible-bands)
9. [The Bayesian Hilbert transform and its scores](#9-the-bayesian-hilbert-transform-and-its-scores)
10. [Gaussian peaks](#10-gaussian-peaks)
11. [The six DRT display types](#11-the-six-drt-display-types)
12. [Export format](#12-export-format)
13. [Grid edges, extrapolation and low-frequency tails](#13-grid-edges-extrapolation-and-low-frequency-tails)
14. [Warnings and errors](#14-warnings-and-errors)
15. [Reproducing legacy and 2.0.10 results](#15-reproducing-legacy-and-2010-results)
16. [DRTtools and pyDRTtools](#16-drttools-and-pydrttools)
17. [Limitations](#17-limitations)

Requirements: MATLAB R2026a or later and the Optimization Toolbox
(`optimoptions`, `fminunc`, `fmincon`). Run `setup_drttools` once per
session; it adds the DRTtools folder and `src/` to the path, warns
(`DRTtools:OldMatlab`) on older releases, and errors with
`DRTtools:MissingToolbox` when the Optimization Toolbox is not licensed or
when `optimoptions`, `fminunc` or `fmincon` is not found (a license test
alone can pass on an installation without the toolbox). The message says
which of the two, or both, and names the missing functions. Only `fit_bht`
(`fminunc`) and `fit_gaussian_peaks` (`fmincon`) need the toolbox; they
check it themselves (`check_optimization_toolbox`) and raise the same error
instead of `MATLAB:UndefinedFunction`. The path is added before the check,
so `fit_drt`, `select_lambda_cv`, `sample_drt_posterior`, the import and the
exports work without the toolbox, and so does the GUI except its BHT and
peak fits (section 1).

Two example scripts run from any folder. [`examples/quickstart.m`](../examples/quickstart.m)
fits, samples, tests and exports the synthetic two-RC sample.
[`examples/workflow_tutorial.m`](../examples/workflow_tutorial.m) is a
scripted workflow on the measured `LIB_data.txt`: a shared settings block,
`select_lambda_cv` with the requested and applied rule and its fallback
(section 6.3), `check_tau_grid` and a fit on the grid extended by
`tau_extension` at the same λ (sections 4 and 13), λ and the selection rule
in the plot titles, `fit_gaussian_peaks` (section 10), and a short Bayesian
run (`total_draws = 4000`) with its credible level, R̂ and ESS and a
`progress_fn` (sections 3.10 and 8). It writes only to `tempdir` and shows
the warnings of these data on purpose (pinned peak, flagged grid, selection
fallback, open low-frequency tail, low tail support).

---

## 1. The GUI

Start it with `DRTtools` from the DRTtools folder (it calls `setup_drttools`
itself). Without the Optimization Toolbox the window opens all the same; the
status line begins "Optimization Toolbox unavailable: the BHT and peak fits
cannot run; the simple and Bayesian fits work." (its tooltip has the whole
`DRTtools:MissingToolbox` message), and Hilbert Transform → Start and Peak
Fit → Start show that message in their error dialog. The window title gives the version, e.g. "DRTtools 2.1.6", read from
the `VERSION` file. The window has a settings column on the left and a plot
card on the right. Calling `DRTtools` again while the window is open only
brings it to the front: the data, the result, the settings and the window
size stay as they are, and a run that is busy goes on.

The settings column is 9.9 cm wide, or as wide as its longest menu entry
needs in the fonts of the machine; the start-up window is wider by the same
amount. The window can be resized and maximized, also during a run. The
settings column keeps its width and stays at the top left; the view tabs and
the plot card take the rest of the window. Fonts and controls keep their size, and the
plot keeps its margins. The window opens at its smallest size: a smaller
window is set back to it.

![The GUI after a simple fit](images/drttools_gui.png)

### 1.1 Import

**Settings → Data File → Import** reads a `.txt`, `.csv` or `.mat` file with
`read_eis_file` (section 2.2) and sorts it with `validate_eis`. The file is
only read, never written. The status line reports the file name, the number
of points, the frequency range and any rows dropped for a non-positive
frequency; an unreadable file opens an "Import Error" dialog and keeps the
previous data. After an import the data views (EIS Data, Magnitude, Phase,
Re Part, Im Part) work at once.

**Settings → Imaginary Column**, the row below Data File, says how the third
column of the file is signed; it sets `imaginary_convention` of
`read_eis_file`:

| Entry | `imaginary_convention` | Third column |
|---|---|---|
| Auto (from header), the default | `'auto'` | taken from the header ("Z''", "-Z''", "-Im(Z)", ...) or the MAT variable; signed Z″ when the file names none |
| Z'' (signed) | `'signed_Z_double_prime'` | Z″ as measured, negative for capacitive data |
| -Z'' (positive Nyquist convention) | `'negative_Z_double_prime'` | −Z″, positive for capacitive data |

Choose the entry before the import, or afterwards: a new choice imports the
loaded file again with it and, as any import, clears the result. A file
without a header that stores −Z″ reads with Auto as Z″ of the wrong sign
(the Nyquist arc lies below the axis), and the status line of the import
adds "Most imaginary values are positive: if the file stores -Z'', choose
"-Z'' (positive Nyquist convention)" in Imaginary Column." whenever more than
half of the non-zero imaginary values are positive (the data are imported
all the same); choosing "-Z'' (positive Nyquist convention)" corrects it. An entry that contradicts the header (e.g. "Z''
(signed)" for a header `-Z''`) opens the "Import Error" dialog with
`DRTtools:ImportConventionConflict`, and the menu, the data and the result
stay as they were. The convention used is written to the export header as
`imaginary_convention` (section 12.1).

### 1.2 Settings card

| Control | Choices | Option it sets |
|---|---|---|
| Imaginary Column | Auto (from header), Z'' (signed), -Z'' (positive Nyquist convention) | `imaginary_convention` of `read_eis_file` (section 2.2) |
| DRT Type | six display types (section 11) | display only, and the exported type |
| Discretization | Gaussian, C0 Matern, C2 Matern, C4 Matern, C6 Matern, Inverse quadratic, Piecewise linear | `rbf_type` |
| Fitted Data | Combined Re-Im Data, Re Data, Im Data | `data_used` |
| Inductance | Fitting w/o Inductance, Fitting with Inductance, Discard Inductive Data | `inductance`; "Discard" removes the inductive high-frequency end with `discard_inductive_rows` and fits without L; the status line gives the points in use ("Using 23 of the 31 imported frequencies, ... Discarded 8 inductive row(s).") and the count lowered as in section 1.4; a discard that would leave fewer than ten points is refused with a dialog and changes nothing (the menu goes back) |
| Derivative Order | 0th-order, 1st-order, 2nd-order (as the basis allows) | `penalty_type` |
| Regularization (λ) | positive number, default 1E-3 | `lambda` |
| Bayesian Samples | 4000 to 40000, default 20000 | `total_draws` of the Bayesian run |

**RBF Options:** Shape Control (FWHM Coefficient or Shape Factor) and Shape
Value (default 0.5) set `shape_control` and `coeff_value` (section 5).

The Derivative Order list follows the basis: C0 Matérn has no 2nd order. The
0th order is offered but is never the default. λ and the shape value must be
positive; a bad entry is refused with a dialog and the previous value is
restored. Every number field of the window (λ, Shape Value, Bayesian
Samples, Peak Count and the Custom τ fields) takes only a plain decimal
number: an optional sign, digits with an optional decimal point and an
optional exponent, such as 0.001, 1e-3, +5e-4 or .5. Any other text is
refused in the same way: text with a comma (0,5 or 20,000, not read as 5 or
20000), complex text (2+1i, 1e3i), hexadecimal or binary text (0x10, not
read as 16), inf and nan. A field that the program fills shows a rounded
text (λ after an automatic selection, the Custom τ fields); as long as that
text is not changed it stands for the exact value in use, so pressing Enter
in the field changes nothing and keeps the result.

### 1.3 Selection mode and τ-grid row

The first row of the plot card holds the **status line** and the **selection
mode**:

- **Manual:** λ and the derivative order are taken from the Settings card.
- **Automatic: min CV** and **Automatic: one-SE CV:** the simple-DRT Start
  first runs `select_lambda_cv` (5 interleaved folds, ρ =
  `logspace(-4,2,13)`), choosing λ and the penalty order among the 1st and
  2nd orders the basis allows, then fits with the chosen values. The basis
  and shape stay as you set them. While an automatic mode is on, the λ and
  Derivative Order controls are locked and show the selected values; these
  remain the manual values when you switch back. The Bayesian run uses the λ
  and order shown; only the rerun of **τ grid: extend & refit** selects them
  again first (section 1.4). Section 16 compares these modes with the λ selectors of
  pyDRTtools.

The status line then reads, for example, "Automatic selected: Gaussian,
2nd-order L2, shape 0.5; lambda 0.0123 (rho 0.1), one-SE CV, 5 folds." A
choice at the end of the ρ grid adds "BOUNDARY" and the DRT plot is titled
"[automatic selection: lambda at search boundary]".

When **Automatic: min CV** finds its minimum on the smallest ρ, the mean CV
score keeps falling towards less smoothing, as on spectra with an inductive
high-frequency end or an open low-frequency tail, and the minimum does not
fix λ. The run then uses the one-SE choice of the same scores when its ρ is
larger (section 6.3): the status line reads "minimum-mean CV at the lower
end of the search, one-SE choice used" in place of "minimum-mean CV" and
"BOUNDARY", the plot is titled "[automatic selection: CV minimum at the
lower end of the search; one-SE choice used]", and the λ and Derivative
Order controls show the λ and order in use. On `data_1.csv` of the
pyDRTtools tutorial, and on LIB_data, LIB_data_2 and zarc_data of the
samples, min CV gives the λ of one-SE CV in this way.

The second row is the **τ grid**: τ = 1/f (legacy, default), τ = 1/(2πf) or
Custom range (section 4). The min, max and points/decade fields show the
resolved grid and are editable only for Custom range. The Custom proposal is
the legacy window [1/f_max, 1/f_min] rounded outward to whole decades, at the
density of the data. Importing a file resets the range to the proposal for
that file, so a range typed for one spectrum (for example [1e-7, 100] s) never
carries over silently to the next. The text at the right gives the margins of the grid past the
measured window ("margin: fast -0.80, slow +0.80 dec" for τ = 1/f), in the
alert colour when a margin is negative: processes in that part of the
measured band cannot be located, and their peaks are drawn at the grid end
or merge into a neighbour (section 13.2). The same
grid policy is used by the simple, Bayesian and BHT runs. An invalid range
(max ≤ min, non-positive values, fewer than 1 point per decade, or more
than 2000 nodes) is refused with an "Invalid Relaxation-Time Grid" dialog,
and the fields show the previous range again. The proposal keeps to 2000
nodes: on very dense data its density is lowered to fit.

### 1.4 Run

| Button | What it does |
|---|---|
| Simple DRT → Start | `fit_drt` with the settings (after `select_lambda_cv` in an automatic mode) |
| Bayesian DRT → Start | `fit_drt`, then `sample_drt_posterior` with the Bayesian Samples count, seed 0 and a 99 % band |
| Hilbert Transform → Start | `fit_bht` with the basis, shape, grid and derivative order, always with L (`inductance = true`, section 9.1) (1st or 2nd; with 0th-order the run stops with "The Hilbert transform needs penalty_type '1st-order L2' or '2nd-order L2'") |
| Peak Fit → Start | `fit_gaussian_peaks` on the current simple DRT, with Peak Count peaks (1 to `max_gaussian_peak_count`) |

An import, or Discard Inductive Data, that allows fewer peaks than the Peak
Count shows lowers the count to the new maximum and says so in the status
line ("Peak Count lowered to 7 (at most N/3 peaks for 21 frequencies)").
Going back to all the points does not raise it again. A count typed outside
the range is refused, and the previous count is restored, or the nearest
allowed value if the previous one is no longer allowed.

During a run the Import and Start buttons, the settings and the exports are
disabled, and a third row shows the progress ("Automatic selection:
candidate 3/26, fold 2/5, 4 s elapsed"), "Running..." and a **Cancel**
button. Cancel stops the automatic selection, the Bayesian sampling or the
BHT at its next progress report (about every 1/20 of the run); the previous
result is kept. Between runs the same place shows **τ grid: extend & refit**
when the result has a DRT peak pinned to the end of the τ grid or a flagged
grid-support check, that is, when `diagnostics.suggested_grid` is set
(sections 4.3 and 13.3), and also when only the grid of the automatic λ
search lacked support (the `suggested_grid` of `sel.grid_diagnostics`).
The button switches the τ-grid row to that custom range and runs the same
analysis again. In an automatic mode the simple, Bayesian and peak runs
select λ and the penalty order again on the new grid, by the same rule and
with the same check of the search grid; the Bayesian run does so before it
samples, in the same run with one progress row and one Cancel (since 2.1.5;
before, it sampled at the λ selected on the old grid, which is too large on
the extended one, section 13.5). Its status line then begins "Bayesian DRT.
Automatic selected: ..." and its export header has the selection lines of a
simple run. A cancel, in the selection or in the sampling, publishes
nothing and leaves the λ shown as it was. In manual mode the λ field is
used as it stands. The Bayesian Start button itself never selects λ: in an
automatic mode it samples at the λ and order shown, those of the last
automatic simple run (section 1.3). When the λ, penalty order, settings and
data are still those of that run, the Bayesian result keeps its selection,
and the export header has its selection lines (`selection_rule`, `rho`,
`folds`, ...) and its selection warnings (since 2.1.6; 2.1.5 wrote none).
The new result records the extension
as `extend_on_edge_peak` does (`grid_extended`, `grid_extension`, with
`reason` and, for a DRT fit, `lambda_reselected`), as long as that grid
stays in use; an import clears the record. Only the kind of analysis that
was extended records it: after extending a simple, Bayesian or peak result
the DRT runs on the new grid record it, after extending a BHT the BHT runs.
Another kind of analysis on that grid is a run on a custom grid (since
2.1.5; 2.1.4 gave a BHT the pinned peaks and reason of the DRT fit).
`lambda_reselected` is 1 when the λ of the fit was selected on that grid:
for the automatic simple, peak and extend-button Bayesian runs, and for a
Bayesian run whose λ, penalty order, settings and data are those of the last
automatic selection, made on that grid (2.1.4 wrote 0 for every Bayesian run).

In the automatic modes the grid of the λ search is checked by a `fit_drt`
fit at λ = 1e-3, the `fit_drt` default at which the check was calibrated,
whatever the λ field shows (since 2.1.5). After an automatic run the field
shows the selected λ; 2.1.4 checked at that value, so the same run pressed
twice could give different notes and a different `warnings` header line.
The selected λ does not depend on it.

After a run the status line summarizes it: the basis, penalty, λ and number of
nodes; the draws, the sampler ("HMC sampler", or "rejection sampler,
acceptance 0.47%" with the accepted share of the proposals, since 2.1.6),
the minimum effective sample size and R-hat of a Bayesian run; the BHT
scores; the peak positions; the fit diagnostics after "Check:"; and the last
other `DRTtools:` warning of the run. The "Check:" notes come in this order:

1. "N peak(s) pinned to the grid edge";
2. "grid lacks support on the fast side, R_inf A -> B ohm if extended" for
   a flagged grid check (without the R∞ part when R∞ is not fitted), or,
   when neither applies but the grid of the automatic λ search lacks
   support, "the grid of the lambda search lacks support on the fast side"
   (the side of its pinned peaks and flagged check; 2.1.4 named no side and
   offered no button);
3. " (τ grid: extend & refit)" after the first note when the button is
   offered;
4. on an extended grid: "extended τ grid, lambda reselected" or "lambda not
   reselected", and "N peak(s) at the new grid end";
5. "R_inf traded against fast area (sum X ohm)" (`DRTtools:RinfTradeOff`);
   with an area-specific unit, this note and note 2 name that unit
   ("sum X Ω cm²", since 2.1.6);
6. peaks outside the measured window, a −Z″ apex at the edge of the data,
   an open low-frequency tail, and "noise scale undefined" (section 13).

A BHT result says "a DRT peak is pinned to the grid edge", "grid lacks
support on the fast side" (without R∞, which would be that of the check's
`fit_drt` fit, section 9.1) and "extended τ grid", then per part "real
hyperparameter search not converged" (`DRTtools:BHTNotConverged`) and
"imaginary sigma_n at the search bound" (`DRTtools:BHTHyperparameterBoundary`).
These two are read from the result since 2.1.5: in 2.1.4 the grid-check
warning, raised after them, replaced them as the last warning of the run
and they were not shown. A Bayesian run adds, after its draws, "N HMC
trajectories capped at max_reflections" (`HMCReflectionLimit`), "chains not
mixed (R-hat above 1.05)" (`HMCNotConverged`) and "low tail support, X
effective draws per 0.5% tail" (`LowEffectiveTailSupport`); a peak fit
adds "peak fit N not converged" (`PeakFitNotConverged`) and "no positive
residual after N of M peaks" (`NoPositivePeakResidual`). They are read from
the posterior and the peak report, under the conditions of the export
header's `warnings` line, since 2.1.6: in 2.1.5 only the last of them was
shown. The warnings that these notes state
(`GridEdgePeak`, `GridSupport`, `RinfTradeOff`, `SelectionGridSupport`,
`SelectionAtGridBoundary`, `SelectionFallback`, `OpenLowFrequencyTail`,
`NoiseScaleUndefined`, `BHTNotConverged`, `BHTHyperparameterBoundary`,
`HMCReflectionLimit`, `HMCNotConverged`, `LowEffectiveTailSupport`,
`PeakFitNotConverged`, `NoPositivePeakResidual`) are
not repeated as "Warning:". For C10 of the boundary study (section 13.4) at the start-up
settings the line reads "DRT fit: Gaussian, 1st-order L2, lambda 0.001, 101
nodes. Check: grid lacks support on the fast side, R_inf 2.054 -> 1.956 ohm
if extended (τ grid: extend & refit)." The line shows two lines of text; hover over it for the whole
text. The GUI reports these warnings only in the status line, not in the
Command Window.

Changing any setting clears the result and says so in the status line
("Settings changed"); the result views and exports are disabled until you run
again. A failed run opens a dialog ("DRT Fit Failed", "Bayesian Sampling
Failed", "BHT Fit Failed", "Peak Fit Failed") and keeps the previous result.
Peak Fit works on a simple DRT; without a result it runs the simple fit
first, and after a Bayesian or BHT run it fits nothing and says so in the
status line ("Peak Fit applies to a simple DRT fit, not to the BHT result
shown; run the simple DRT first."; 2.1.5 did nothing).

### 1.5 Views

The tab strip above the plot card selects the view (all drawn by
`drttools_plot`, so scripts can draw the same plots):

| Tab | Shows |
|---|---|
| EIS Data | Nyquist plot (Z′, −Z″) with equal axis scales; the model, or the BHT fits and Hilbert predictions |
| Magnitude, Phase | \|Z\| and arg Z against f |
| Re Part, Im Part | Z′ and −Z″ against f; after a BHT the Hilbert prediction with its ±3σ band |
| Residual-Re, Residual-Im | model − data. A Re-only or Im-only fit shows the cross-prediction of the other part (R∞ or L is not identified there and is labelled so); after a BHT, the Hilbert residual with its band |
| DRT | γ in the selected display type; with the credible band, the BHT means from Z′ and Z″, or the Gaussian peaks |
| EIS Scores | the six BHT scores in % for the real and imaginary parts |

### 1.6 Export

| Button | Writes |
|---|---|
| DRT Results → Export | `export_drt` of the current result in the current display type. A dialog asks for the grid: "Fine (10x)" (the plotted grid) or "Measurement-grid f_char" (τ = 1/(2πf) at the measured frequencies) |
| EIS Fit → Export | `export_fit_eis`: the fitted impedance and residuals, or the BHT predictions and scores |
| Figure → Save | the current plot as `.fig` (opens visible) or an image; only the plot's own legend is copied |

The BHT scores are also printed to the command window.

---

## 2. Model, units and data import

### 2.1 The model

DRTtools fits

    Z(f) = R_inf + i*2*pi*f*L + integral gamma(u) / (1 + i*2*pi*f*exp(u)) du,
    u = ln(tau / 1 s),

where γ(ln τ) ≥ 0 is the DRT in ohm, R∞ the high-frequency resistance and L a
series inductance. The polarization resistance is ∫γ d ln τ. γ is expanded on
basis functions centred at the nodes τ_m of a grid,

    gamma(u) = sum_m x_m * phi(epsilon*(u - ln tau_m)),   x_m >= 0,

so the fit is linear in x = [L; R∞; x_1 … x_N] with x ≥ 0. Units: f in Hz, τ in
s, Z in ohm, Z″ signed (negative for capacitive data).

### 2.2 `read_eis_file`

`[freq, Z, info] = read_eis_file(filename, opts)` returns column vectors in
file order.

- **Text files** (any extension): one point per line. Delimiters: comma,
  semicolon, tab or spaces. A comma is a decimal separator only when it is
  not the delimiter. The data are the rows of at least three numbers at the
  end of the file; every text line before them is a header line, also one
  that starts with a digit (a title `10 mV amplitude`, a date
  `2026-11-19 10:23` or `19.11.2026`, `3-electrode cell, 25 C`). Of the five
  formats (comma; blanks with a decimal point; blanks with a decimal comma;
  semicolon with a decimal comma; semicolon with a decimal point) the one
  that reads the most rows at the end of the file is used. Blank lines,
  lines of delimiters only (`,,`) and comment lines (`#`, `%`, `;`, `//`)
  may appear anywhere. A delimiter at the end of a row (`100,1.5,-0.5,`) is
  ignored. All data rows must have the same number of columns. A
  non-numeric line inside the data, a data row in another format and a row
  with another number of columns (e.g. decimal commas with `, ` between the
  columns) are errors (`DRTtools:MalformedTextInput`) that name the line.
- **Columns by name.** The column-name row is the last non-comment line
  before the data, split with the delimiter of the data (over
  blank-separated data, at its tabs, commas or semicolons if it has them).
  Its names are compared in lower case, without quotes, a trailing unit
  (`(Hz)`, `[Ohm]`, `/ Hz`, `_hz`, `_ohm`, `_ohms`) or a leading sign (`-`,
  `minus`, `negative`). Frequency: `freq`, `frequency`, `f`, `omega`, `ω`,
  `angular_frequency`, `angular frequency`, `observation_frequency`. Z′:
  `real`, `zreal`, `z'`, `z′`, `z_re`, `zre`, `z_prime`, `zprime`, `z_real`,
  `re(z)`, `re z`, `re_z`, `rez`, `mu_z_re`. Z″: `imag`, `imaginary`,
  `zimag`, `z''`, `z"`, `z″`, `z′′`, `z_im`, `zim`, `z_double_prime`,
  `zdoubleprime`, `signed_z_double_prime`, `z_imag`, `z_imaginary`, `im(z)`,
  `im z`, `im_z`, `imz`, `mu_z_im`. A row that names one column of each kind
  selects those three, in any order and among other columns
  (`freq,Zmod,Phase,Zre,Zim`, or `,Freq,Real,Imag` with the index column
  that pandas writes). Otherwise the first three columns are read as
  frequency, Z′, Z″ (extra columns ignored), as they are without a
  column-name row, unless a recognised name contradicts this: a frequency
  name not in column 1, a Z′ name not in column 2, a Z″ name not in column
  3, or one kind named twice (`Zre, freq, X`; `freq, Z_real, -Z'`) is an
  error (`DRTtools:AmbiguousColumns`) that lists the names and their
  columns. `info.columns` gives the three columns read.
- **MAT files**: vectors `freq`, `Z_prime`, `Z_double_prime` (rows or
  columns), optionally text variables `frequency_unit` and
  `imaginary_convention`.
- **Units and sign** (`opts.input_frequency_unit`: `'auto'`, `'Hz'`,
  `'rad/s'`; `opts.imaginary_convention`: `'auto'`,
  `'signed_Z_double_prime'`, `'negative_Z_double_prime'`). `'auto'` reads
  header keywords ("Hz", "rad/s", "Z''", "-Z''", "-Im(Z)") or the MAT
  variables, and otherwise assumes Hz and signed Z″. Z' (one prime)
  names the real part and no convention; Z'' names the imaginary part and
  may be written with two apostrophes, a double quote (`Z"`) or the double
  prime character (`Z″`), so a header such as `freq_Hz, Z', -Z''` reads as
  −Z″. A minus sign also names −Z″ before the other usual names of the
  imaginary column: `-Z_imag`, `-Zimag`, `-Z_im`, `-Zim`, `- Zim`,
  `minus_Z_imag` and a column name that starts with `-imag` (`freq, real,
  -imag`). Without the minus sign, `Z_imag`, `Zim` and `imag` name no
  convention, so signed Z″ applies unless the option says otherwise; the
  hyphen in `Z-imag` is not a minus sign. A lone `-Z'` is not a keyword. An
  option that contradicts the file is
  an error (`DRTtools:ImportConventionConflict`), as are header or comment
  lines that name both conventions. In a DRTtools export, recognised by its
  `# software_version:` line, the comment lines describe the source file
  (section 12.1), so only the column names count there. In the GUI the
  Imaginary Column menu sets `imaginary_convention` (section 1.1).
- **DRTtools exports.** A file with a `# software_version:` line is read
  only if its table is a spectrum: its column-name row begins with
  `observation_frequency_hz`, as an `export_fit_eis` file does, or names the
  frequency, Z′ and Z″ once each. A DRT export (`export_drt`, columns
  `tau_s, gamma_ohm`, …) is an error (`DRTtools:NotASpectrum`) that quotes
  its first column names, instead of reading τ as the frequency and γ as
  the impedance: import the measured data, or a fitted-EIS export.
- **DRT tables** (since 2.1.5). Any other text file whose column-name row
  names each data column with a DRT-table name only, `L`, `R`, `tau` or
  `gamma` (with or without a unit: `tau_s`, `tau (s)`, `τ`, `gamma_ohm`,
  `γ`, `R (Ohm)`), at least one of them `tau` or `gamma`, is refused with
  `DRTtools:NotASpectrum`, which quotes its first column names. This is the
  form of the pyDRTtools DRT export (key-value lines `L,<value>,,`,
  `R,<value>,,`, …, then the columns `L,R,tau,gamma`), which 2.1.4 read with
  L, R and τ as frequency, Z′ and Z″ (`fit_drt` then refused it with
  `DRTtools:DuplicateFrequency`). A column with any other name keeps the
  file a spectrum, read as before: a spectrum may have a τ column beside
  columns whose names DRTtools does not recognise
  (`Freq. (Hz),Re (Ohm),Im (Ohm),Tau (s)` is read by position). So is a
  title line with another number of fields than the data have columns.
- **Frequency unit.** DRTtools reads frequencies in Hz and in rad/s
  (converted to Hz) and refuses any other unit. In the column-name row only
  the frequency column (the column named as the frequency, else the first
  column) names the unit: the unit at the end of its name, in round or
  square brackets, after a slash or after the last underscore. `Hz` or
  `hertz` (`f / Hz`, `Frequency (Hz)`, `freq_Hz`, `frequency [hertz]`) is
  Hz; `rad/s`, `rad s^-1` or `rad s-1` is rad/s, and so are the names
  `omega`, `ω`, `angular frequency` and `angular_frequency` without a unit.
  Any other unit of the frequency column (`freq (kHz)`, `f / mHz`, `MHz`,
  `1/s`, `s^-1`) is an error (`DRTtools:UnsupportedFrequencyUnit`) that
  names the column and the unit: convert the column to Hz first. The units
  and names of the other columns never name the frequency unit. In comment
  lines (and in other
  text lines above the column-name row) "Hz", "hertz", "rad/s" and "angular
  frequency" name the unit (`# frequency unit: rad/s`); the bare word
  "omega" does not. In a header row that has more fields than the data
  have columns, and so names no columns, the keywords and "omega" count
  anywhere in the row. An explicit `input_frequency_unit` that contradicts the header
  is an error (`DRTtools:ImportConventionConflict`); it does not make an
  unknown unit acceptable.
- **Impedance unit** (the same rules as pyDRTtools since 2.1.3). A unit is
  read at the end of a recognized Z′ or Z″ name: in brackets, after a slash,
  or as the suffix `_ohm`, `_ohms` or a prefixed ohm (`Z' / Ohm`,
  `Zreal (mOhm)`, `Z'' [Ohm cm^2]`, `z_im_kohm`). A name that is one as
  written (`Re(Z)`) has no unit, and columns whose names are not recognized
  are not checked. A unit is the ohm (`ohm`, `ohms`, `Omega`, `\Omega`, `Ω`)
  with an optional SI prefix (y z a f p n u/µ m c k/K M G T; `m` and `M` are
  different) and an optional area (`cm^2`, `mm^2`, `m^2`).
  - A prefixed unit is **converted** on import: mΩ values are divided by
    1000, kΩ multiplied by 1000, and mΩ cm² becomes Ω cm² (the area is
    kept).
  - Both columns must give the same unit, or one of them none. Different
    units (`Zreal (mOhm), Zimag (Ohm)`) are an error
    (`DRTtools:ImpedanceUnitMismatch`) that names both columns and units:
    before 2.1.3 such a file was read without a message, with the two parts
    1000 times apart. The message says how to convert: "Convert the values
    of one column to the unit of the other: 1 mΩ = 0.001 Ω, so multiply the
    values of column 2 by 0.001 and label it Ω, or multiply the values of
    column 3 by 1000 and label it mΩ. Deleting the units alone leaves the
    values unconverted." The factor covers areas too (`Ohm m^2` against
    `Ohm cm^2`: 1 Ω m² = 10000 Ω cm²); for a unit with an area against one
    without, it says that no factor converts them. Removing the unit
    labels alone is no remedy: the file would then be read with Z′ 1000
    times too large.
  - A unit that is not one of impedance (`Zimag (V)`, `[a.u.]`,
    `(milliohm)`) is an error (`DRTtools:UnsupportedImpedanceUnit`). Its
    message asks for the unit in a form DRTtools reads (ohm with an optional
    SI prefix and area), or for the values to be converted first; a column
    without a unit is read as ohm, unconverted.
  - `info.impedance_unit` is the unit of the returned values (`Ω`, or
    `Ω cm²`, …), and `info.impedance_unit_source` is the unit of the file
    (`mΩ`, `kΩ cm²`, …; `''` when no column names one, and for a MAT file).
  - The GUI status line says "Impedance converted from mΩ to Ω" after such
    an import, and the exports record both units. With an area-specific
    unit the values are in ohm times the area. Since 2.1.6 the GUI shows
    that unit in the axis labels, the DRT-type menu and the R∞ notes of the
    status line, and the import status says "Impedance in Ω cm² (export
    columns keep the names _ohm)." (2.1.5 labelled the axes ohm and said
    "Results are in Ω cm², although the axes say ohm."). `drttools_plot`
    and `drt_display` take the unit as the option `impedance_unit`
    (section 3.9). Data in ohm show the labels and notes of 2.1.5.
  - **The unit of a DRTtools export** (since 2.1.5). The exports write
    their impedances in `info.impedance_unit` and record it in the line
    `# impedance_unit:` (section 12.1), but name the columns `..._ohm`
    whatever the unit. In a DRTtools export (a file with a
    `# software_version:` line) that has a `# impedance_unit:` line, the
    line gives the unit: the values are in it, the suffix `_ohm` (or
    `_ohms`) of a column name stands for it, and `info.impedance_unit` and
    `info.impedance_unit_source` are both that unit. A fitted export of
    data in mΩ cm² thus reads back in Ω cm², from `.csv` and `.txt` alike;
    before 2.1.5 it read back in Ω. The line `# impedance_unit_source:`
    describes the file the export was made from and converts nothing; the
    unit of that original file is not carried into `info` (it stays in the
    export's header, and a new export names the export as `source_file`).
    The header and the column names cannot disagree silently: a unit
    written otherwise in a Z′ or Z″ column name (`mu_Z_re (mOhm cm^2)`)
    must be the unit of the line, and the source line must give a unit
    with the same area (an export converts a prefix, never an area);
    otherwise the file is refused with `DRTtools:ImpedanceUnitMismatch`. A
    line that is not a unit of impedance is refused with
    `DRTtools:UnsupportedImpedanceUnit`. The units DRTtools writes in the
    line have no prefix; a prefixed unit there would be converted like one
    in a column name. An export without the line (written without
    `import_info`) is read by its column names, in Ω, as before.
- Rows with a non-finite or non-positive frequency (placeholder rows such
  as `NaN,NaN,NaN` or `0,NaN,NaN`) are dropped and listed in
  `info.removed_rows`; Z′ and Z″ must be finite on the rows that remain
  (`DRTtools:InvalidImpedanceColumns`). `info` also has `source`, `frequency_unit`,
  `imaginary_convention`, `columns`, `mostly_positive_imaginary`,
  `impedance_unit` and `impedance_unit_source`; pass it
  to the exports as `import_info`.
- **Sign check.** When more than half of the non-zero values of Z″ are
  positive after the convention is applied, as when a file without a header
  stores −Z″, `info.mostly_positive_imaginary` is true and the warning
  `DRTtools:PositiveImaginaryColumn` says "Most imaginary values are
  positive; DRTtools expects Z'' with capacitive arcs negative. If the file
  stores -Z'', read it with imaginary_convention =
  'negative_Z_double_prime'." The data are returned all the same. Read such
  a file again with `imaginary_convention = 'negative_Z_double_prime'`.

### 2.3 `validate_eis` and `discard_inductive_rows`

Every fit calls `validate_eis`, so data may be in any order. It sorts by
descending frequency and rejects NaN/Inf values or f ≤ 0
(`DRTtools:InvalidEISData`), duplicate frequencies
(`DRTtools:DuplicateFrequency`) and fewer than 10 points
(`DRTtools:TooFewPoints`). The `DuplicateFrequency` message names the
frequency and its rows, at most 10 of them (beyond that the first nine,
the last and the count: `[5 31 32 33 34 35 36 37 38 ... 44] (15 rows)`).
When all points share one frequency it says instead that the frequency
column does not hold the frequencies of a spectrum.

`[freq, Z, n] = discard_inductive_rows(freq, Z)` removes the contiguous run
of Z″ > 0 points that starts at the highest frequency, and nothing else:
inductive loops or noisy Z″ > 0 points at lower frequencies are kept. It
errors if fewer than 10 points would remain.

---

## 3. Options of the public functions

Options are passed as a struct. Missing fields take their defaults; an
unknown field is an error (`DRTtools:UnknownOption`), so a misspelt option
never goes unnoticed. The option names are those of 2.0.10.

The values of three options may also be written as pyDRTtools spells them.
Matching is exact, and results, exports and the GUI always show the DRTtools
value (`fit.rbf_type` is `'Piecewise linear'` whether the call said that or
`'PWL'`). This holds for `fit_drt`, `fit_bht`, `select_lambda_cv` (its
`fit_opts`), `make_tau_grid` (`mode`) and the building blocks that take
`rbf_type` (`drt_kernels`, `compute_epsilon`, `assemble_A`,
`assemble_penalty`, `map_array_to_gamma`). The option names themselves are
not aliased.

| Option | pyDRTtools spelling | DRTtools value |
|---|---|---|
| `rbf_type` | `'PWL'` | `'Piecewise linear'` |
| | `'Inverse Quadratic'` | `'Inverse quadratic'` |
| `penalty_type` | `'0th order'`, `'zeroth order'`, `'0th-order'` | `'0th-order L2'` |
| | `'1st order'`, `'1st-order'` | `'1st-order L2'` |
| | `'2nd order'`, `'2nd-order'` | `'2nd-order L2'` |
| `tau_grid` | `'1/f'` | `'reciprocal_frequency'` |
| | `'1/(2pi f)'`, `'1/(2πf)'` | `'characteristic_time'` |

`'0th-order'`, `'1st-order'` and `'2nd-order'` are the entries of the
Derivative Order menu of both windows, which pyDRTtools accepts as values of
`der_used`. pyDRTtools' `'coefficient identity'` penalty has no DRTtools
counterpart and is refused.

### 3.1 `fit_drt(freq, Z, opts)`

| Option | Default | Meaning |
|---|---|---|
| `data_used` | `'Combined Re-Im Data'` | or `'Re Data'`, `'Im Data'` |
| `inductance` | `false` | fit L (only with Z″ data) |
| `rbf_type` | `'Gaussian'` | basis, section 5 |
| `penalty_type` | `'1st-order L2'` | or `'0th-order L2'`, `'2nd-order L2'`, section 6 |
| `lambda` | `1e-3` | penalty weight, a real scalar ≥ 0 |
| `coeff_value` | `0.5` | FWHM coefficient or shape factor, a real scalar > 0 |
| `shape_control` | `'FWHM Coefficient'` | or `'Shape Factor'` (text) |
| `tau_grid` | `'reciprocal_frequency'` | explicit real nodes in s, or a `make_tau_grid` policy name (text) or struct |
| `weights` | `[]` | relative per-frequency std of Z′ and Z″ (scalar or vector, input order; only their ratios matter), or `'relative'` (std ∝ \|Z\|), section 7 |
| `extend_on_edge_peak` | `false` | refit once, at the same λ, on `diagnostics.suggested_grid` when a peak is pinned to the grid end or the grid check is flagged (section 4.3); in `select_lambda_cv`, extend before the λ search instead (section 6.3) |
| `grid_check` | `true` | refit once on the nodes extended past the data and warn (`DRTtools:GridSupport`) when the fit changes (`check_tau_grid`, section 13.3); the fitted values do not change; true or false, or 1 or 0 |

Numeric options and arguments, here and in the other functions, may be of
any numeric class (`single`, `int32`, …): they are used as double, so
`lambda = single(1e-3)` gives the fit of `double(single(1e-3))`. Complex
values are refused, and so are a `shape_control`, `rbf_type` or policy name
that is not text; the error has the identifier the function uses for a bad
value of that option and names the option.

Main result fields:

| Field | Content |
|---|---|
| `freq`, `Z` | data sorted by descending frequency |
| `tau_basis`, `epsilon` | grid nodes (s, increasing) and shape factor |
| `x`, `active` | coefficients [L; R∞; γ…] and the mask of fitted entries |
| `L`, `R_inf` | fitted values; `NaN` when not fitted (L without `inductance` or for `'Re Data'`; R∞ for `'Im Data'`) |
| `tau_fine`, `gamma_fine` | γ on the display grid: the basis range ± x_pad/ε (at most 3 decades; section 5), 10 points per basis interval |
| `Z_fit`, `residual` | model at `freq`, and `Z_fit - Z` |
| `weights` | the `weights` option: `[]`, `'relative'`, a scalar, or the per-frequency std in the order of `freq` |
| `sigma_noise` | noise standard deviation: in ohm without weights, a multiplier of the given std with weights (section 7) |
| `posterior_precision`, `posterior_mean`, `uncertainty_available` | the Gaussian posterior used by `sample_drt_posterior` |
| `diagnostics` | `margins`, `peaks`, `pinned`, `pinned_side`, `suggested_grid`, `extrapolated`, `apex_hz`, `apex_at_edge`, `extrapolated_fraction`, `extrapolated_area`, `open_tail`, `R_inf_tradeoff` and `grid_check` (always the last field; `[]` with `grid_check = false`) (sections 4.3 and 13) |
| `grid_description` | the `make_tau_grid` description (policy `'explicit'` for given nodes) |
| `grid_extended`, `grid_extension` | `true`, and a struct with `first_grid` (the `grid_description` of the first fit), `first_peaks` (its pinned peaks, K × 2 [τ γ]), `grid` (the custom range used), `reason` (`'pinned_peak'`, `'grid_check'` or `'both'`) and `lambda_reselected` (`false`: the refit keeps the λ of the first fit), when `extend_on_edge_peak` refitted (section 4.3); `false` and `[]` otherwise |
| `software_version`, `created` | provenance |

The fit solves the augmented least-squares problem
`min ||[W*A; sqrt(lambda)*R]*x - [W*b; 0]||^2, x >= 0` (R′R = M) with
MATLAB's active-set solver `lsqnonneg` after scaling the columns to unit norm
and the data to unit norm, so the result is the exact constrained minimum and
does not depend on the unit of the impedance (ohm, milliohm or megaohm give
the same γ and σ up to that unit). W is scaled to a unit mean square of its
diagonal (section 7), so this also holds with weights: `'relative'` weights
give the same γ up to the unit in any unit, and a constant std gives the
unweighted fit. A failed solve is an error
(`DRTtools:FitSolverFailed`), never a silently wrong plot.

#### The grid-support check, `check_tau_grid(fit, opts)`

`check = check_tau_grid(fit)` refits the data of a `fit_drt` result once on
its own nodes extended at both ends (`tau_extension`, section 4.2) and
compares the two fits. Nothing else changes: the same λ, penalty, basis,
`data_used`, inductance and weights, and the shape factor of `fit`
(`shape_control = 'Shape Factor'`, `coeff_value = fit.epsilon`), so the
basis functions keep their width. `fit_drt` runs it by default
(`grid_check = true`) and stores it in `diagnostics.grid_check`; section
13.3 explains the rule. The refit raises no warning, and the warning state
and `lastwarn` are restored.

| Option | Default | Meaning |
|---|---|---|
| `tau_extension` | `[]` | decades to add, a scalar or `[fast, slow]`, each 0 to 5. `[]`: on each side whose grid ends less than one decade past the characteristic window, extend to one decade past both the window and the end node (`max(1, 1 − margin)`); a side already one decade past the window (to 0.01 decade) is not extended. On τ = 1/f this is [1.80, 1.00] |
| `return_fit` | `false` | keep the refit in `check.fit` |

Anything but a `fit_drt` result, or an invalid option, raises
`DRTtools:InvalidGridCheckOptions`.

| Field | Content |
|---|---|
| `needed` | false when no node is added on either side; then nothing is refitted, `flagged` is false and the refit values are NaN |
| `flagged`, `sides`, `reasons` | the verdict; the sides that lack support (row of −1 fast, +1 slow, empty when not flagged); the criteria that fired (`'residual'`, `'R_inf'`) |
| `tau_extension`, `extension_nodes`, `tau_basis` | decades and nodes added per side `[fast, slow]`, and the nodes of the refit |
| `R_inf`, `L` | `[original, extended]`, NaN when not fitted |
| `delta_R_inf`, `R_inf_sd`, `R_inf_score` | R∞ of the refit minus R∞ of `fit` (Ω), the posterior standard deviation of R∞ of the refit, and \|`delta_R_inf`\|/`R_inf_sd` |
| `rss`, `rss_ratio`, `rss_drop_score` | `[original, extended]` weighted residual sum of squares of the fitted rows, `rss(2)/rss(1)`, and `(rss(1) − rss(2))/σ²` with σ the noise scale of `fit` on the weighted rows (NaN when `sigma_noise` is NaN) |
| `area_beyond` | `[fast, slow]` ∫γ d ln τ of the refit beyond the first and the last node of `fit` (Ω) |
| `peaks` | the peak table (section 13.3) |
| `fit` | the refit with `return_fit`, else `[]` |

### 3.2 `make_tau_grid(freq, policy)`

`[tau, description] = make_tau_grid(freq, policy)`; `policy` is a name or a
struct with `mode` and the fields below.

| Field | Default | Meaning |
|---|---|---|
| `mode` | `'reciprocal_frequency'` | `'reciprocal_frequency'`, `'characteristic_time'`, `'custom_range'` |
| `tau_min_s`, `tau_max_s`, `points_per_decade` | `[]` | the custom range: real finite positive scalars, `tau_min_s < tau_max_s`, at least 1 point per decade and at most 2000 nodes |
| `tau_extension` | `0` | `'reciprocal_frequency'` and `'characteristic_time'` only: decades of nodes appended at the mean log spacing, a scalar (both sides) or `[fast, slow]`, each from 0 to 5; the nodes of the policy stay where they are (section 4.2). A nonzero value with `'custom_range'` is an error |
| `rbf_type`, `coeff_value`, `shape_control` | Gaussian, 0.5, FWHM Coefficient | the basis whose FWHM is reported |

`description` has `policy`, `tau_min_s`, `tau_max_s`, `points_per_decade`,
`fast_margin_decades`, `slow_margin_decades`, `fwhm_decades`,
`tau_extension` (`[fast, slow]` as requested, `[0 0]` without) and
`extension_nodes` (nodes added per side). With an extension, the range,
count and margins describe the extended grid. An invalid `tau_extension`
raises `DRTtools:InvalidTauGridPolicy`. When
`fit_drt` or `fit_bht` gets a policy, it fills in its own basis. A custom
range with fewer than 1 point per decade, or one that would have more than
2000 nodes, raises `DRTtools:InvalidTauGridPolicy` ("custom_range would
have 8001 nodes; at most 2000 are allowed. Narrow the range or lower the
points per decade."); the count is checked before the grid is built. An
explicit `tau_grid` vector of `fit_drt` is not limited.

### 3.3 `select_lambda_cv(freq, Z, fit_opts, opts)`

`fit_opts` are `fit_drt` options; λ is not searched with it, but
`fit_opts.lambda` (default 1e-3) is the λ of the base fit that checks the
grid. `fit_opts.extend_on_edge_peak = true` extends the grid before the
search when the base fit suggests it (section 6.3). `opts`:

| Option | Default | Meaning |
|---|---|---|
| `rho_grid` | `logspace(-4,2,13)` | dimensionless candidates ρ = λ/λ_ref, real and > 0 |
| `fold_count` | `5` | an integer K ≥ 2 |
| `folds` | `'interleaved'` | or `'blocked'` (2.0.10) |
| `rule` | `'minimum_mean'` | or `'one_standard_error'` |
| `fallback_on_boundary` | `'auto'` | `'auto'` (or `true`): a `'minimum_mean'` choice on the first ρ is replaced by the `'one_standard_error'` choice when that ρ is larger; `false`: never (section 6.3) |
| `penalty_orders` | order of `fit_opts.penalty_type` | e.g. `[1 2]` to choose the order too |
| `progress_fn` | `[]` | progress and cancel handle, section 3.10 |

Output: `rho`, `lambda`, `lambda_reference`, `penalty_type`, `rule` (as
requested), `rule_applied` (the rule that made the choice), `fallback`
(true when `fallback_on_boundary` replaced the choice), `rho_grid`,
`penalty_orders`, `folds`, `fold_index`, `scores` (K × N_ρ × N_orders),
`mean`, `se`, `boundary`, and `fit_options`, ready for `fit_drt`; then
`fallback_on_boundary` (the resolved option, `'auto'` → true),
`extend_on_edge_peak` (as requested), `grid_extended` (true when the search
ran on the suggested grid), `grid_extension` (`[]`, or `first_grid`,
`first_peaks`, `grid`, `reason` and `lambda_reselected = true`) and
`grid_diagnostics` (the `diagnostics` of the base fit on the requested grid,
the grid check included). The requested settings are `rule`, `rho_grid`,
`penalty_orders`, `folds`, `fallback_on_boundary` and
`extend_on_edge_peak`; the applied ones `rule_applied`, `fallback`, `rho`,
`penalty_type`, `lambda`, `boundary`, `grid_extended` and
`fit_options.tau_grid`. With `extend_on_edge_peak` requested,
`fit_options.extend_on_edge_peak` is `false`, so `fit_drt(freq, Z,
sel.fit_options)` never refits at a λ selected on another grid.

### 3.4 `sample_drt_posterior(fit, opts)`

| Option | Default | Meaning |
|---|---|---|
| `sampler` | `'auto'` | `'auto'`, `'rejection'` or `'hmc'` (section 8.2) |
| `total_draws` | `20000` | transitions over all chains, 4000 to 40000, split evenly |
| `burn_in` | half of `total_draws` | transitions discarded over all chains, split evenly; each chain keeps at least 50; the rejection sampler draws only the retained ones (section 8.2) |
| `chains` | `4` | independent chains, 1 to 8 (section 8.2) |
| `max_reflections` | `10000` | reflections allowed per HMC trajectory, 100 to 1e6; a trajectory that reaches it is a self-transition |
| `interval_probability` | `0.99` | probability inside the band |
| `seed`, `generator` | `0`, `'twister'` | RNG; the caller's RNG state is restored |
| `progress_fn` | `[]` | section 3.10 |

`fit` must be a `fit_drt` result; anything else raises
`DRTtools:InvalidSamplingOptions`.

Output: `tau_fine`, `gamma_mean_fine`, `gamma_lower_fine`,
`gamma_upper_fine`, the same at τ = 1/(2πf) (`*_measurement`), `ess_min`,
`rhat_max`, `acceptance_rate` (retained transitions that moved),
`capped_transitions`, `draws_used`, the selected `sampler`, its
`proposal_acceptance_rate` (section 8.2), and the options used. A second output
returns the retained draws of x, chain after chain.

### 3.5 `fit_bht(freq, Z, opts)`

| Option | Default | Meaning |
|---|---|---|
| `inductance` | `true` | fit L in the imaginary part; true or false, or 1 or 0 (2, the pyDRTtools `induct_used` that discards inductive data, is refused: use `discard_inductive_rows`). The default was `false` before 2.1.3; without L an inductive tail biases the scores (section 9.1) |
| `rbf_type`, `coeff_value`, `shape_control`, `tau_grid` | as `fit_drt` | basis and grid |
| `penalty_type` | `'1st-order L2'` | or `'2nd-order L2'` |
| `max_attempts` | `8` | optimizer starts per part; a positive integer of any numeric class |
| `num_mc_samples` | `50000` | Monte Carlo draws per marginal for the JSD score; a positive integer of any numeric class |
| `seed`, `generator` | `0`, `'twister'` | RNG of the scores: an integer from 0 to 2^32 − 1 and a generator name that `rng` accepts; the caller's state is restored |
| `legacy_prior` | `false` | `true`: the published prior on R∞ and L as well; true or false, or 1 or 0 |
| `published_noise_assignment` | `false` | `true`: the published residual bands; true or false, or 1 or 0 |
| `progress_fn` | `[]` | section 3.10 |
| `extend_on_edge_peak` | `false` | refit once on `diagnostics.suggested_grid` when both parts have a peak pinned at the same end where the arc is open, or the grid check is flagged (section 4.3) |
| `grid_check` | `true` | check the support of the grid with a `fit_drt` fit of the same data on the same nodes and basis (section 9.1); true or false, or 1 or 0 |

Every option is checked before the first fit; any other value raises
`DRTtools:InvalidBHTOptions` with a message that names the option and the
value. Before that, `fit_bht` checks that the Optimization Toolbox is
licensed and that `optimoptions` and `fminunc` are found, and otherwise
raises `DRTtools:MissingToolbox` (Requirements at the top).

Output: the per-part fits `out_dict_real` and `out_dict_imag`, the scores
`out_scores`, the hyperparameters (`sigma_n_re`, `sigma_beta_re`,
`sigma_lambda_re`, … and the equivalent weights `lambda_identity_*`,
`lambda_derivative_*`), `sigma_lambda_at_limit_re` and
`sigma_lambda_at_limit_im` (true when the data do not bound σ_λ from above
and it is put at the upper limit of the search, section 9.1; also the field
`sigma_lambda_at_limit` of each part fit, whose `nmll` is that of the fit
returned and `nmll_starts` that of the starts), the predictions and bands
(`mu_Z_H_re_agm`, `band_re_agm`, `res_H_re`, …), R∞ and L (`mu_R_inf`, `mu_L_0` with
covariances) and the two DRT means (`tau_fine`, `gamma_fine_re`,
`gamma_fine_im`). `diagnostics` holds `margins`, `peaks_re`, `pinned_re`,
`peaks_im`, `pinned_im`, `pinned_side`, `suggested_grid` and, as its last
field, `grid_check` (the check of the `fit_drt` proxy, `[]` with
`grid_check = false`);
`grid_extended` and `grid_extension` (`first_grid`, `first_peaks`, `grid`,
`reason`; no `lambda_reselected`, because the hyperparameters are optimized
again on the new grid) record an extension.

### 3.6 `EIS_score(freq, Z, out_re, out_im, N_MC)`

Computes the scores from the two part fits of `fit_bht` (section 9). It uses
the current RNG stream; `fit_bht` seeds it. A second output returns the
Hilbert predictions, their standard deviations and the residuals.

### 3.7 `fit_gaussian_peaks(tau_fine, gamma_target, peak_count, opts)`

| Option | Default | Meaning |
|---|---|---|
| `freq` | `[]` | measured frequencies: they set the width scale d and cap `peak_count` at `max_gaussian_peak_count(freq)` |
| `max_iterations` | `1e5` | `fmincon` iterations per added peak, a positive integer |
| `verbose` | `false` | print progress |

Output: `p` (3 × n, rows height in Ω, μ = ln(τ/1 s), σ in ln τ, sorted by μ)
and `gamma_fit` on `tau_fine` (section 10). A third output `report`
(since 2.1.5) records the warnings of the fit: `peak_count` (as requested)
and `exitflags` (the `fmincon` exit flag after each added peak); fewer exit
flags than `peak_count` means that the fit stopped early
(`DRTtools:NoPositivePeakResidual`). Pass it to `export_drt` as
`peak_report`. Without the Optimization
Toolbox (`optimoptions`, `fmincon`) it raises `DRTtools:MissingToolbox`
before anything else.

### 3.8 `export_drt(filename, result, mode, opts)` and `export_fit_eis(filename, result, opts)`

`mode` is `'fine'` or `'measurement'`. `opts` of `export_drt`: `drt_type`
(1–6, default 1), `posterior` (a `sample_drt_posterior` output), `peaks`
(a `fit_gaussian_peaks` output), `peak_report` (its third output, with
`peaks`: its warnings go to the header), `selection` (the `select_lambda_cv` output
that chose λ) and `import_info` (from `read_eis_file`). `export_fit_eis`
takes `selection` and `import_info`. Section 12 describes the files.

### 3.9 Plotting and building blocks

- `drttools_plot(result, ax, view, drt_type)` draws a GUI view into any axes.
  `result` has `freq`, `Z` and any of `fit`, `posterior`, `peaks`, `bht`,
  `selection`; `view` is `'nyquist'`, `'magnitude'`, `'phase'`, `'re'`,
  `'im'`, `'residual_re'`, `'residual_im'`, `'drt'`, `'scores'` or `'empty'`.
  The data may be in any order: the measured points are drawn as given, and
  the model, the ±3σ band and the residuals at the frequencies of the fit or
  BHT result (`fit.freq`, `bht.freq`, sorted by descending frequency).
  `freq` and `Z` must be vectors of one length, and the frequencies of a fit
  or BHT result must be the sorted `freq` (relative tolerance 1e-12);
  otherwise `DRTtools:InvalidPlotData`. An invalid view or DRT type is
  refused before the axes are touched, and the hold state of the axes is
  the same after the call as before.
  `drttools_plot(result, ax, view, drt_type, opts)` and
  `drttools_plot(result, ax, view, opts)` take the option `impedance_unit`
  (since 2.1.6): the unit written in the axis labels in place of Ω, the ohm
  or the ohm times an area as `read_eis_file` returns it in
  `info.impedance_unit` (`'Ω cm²'`; `'Ohm cm^2'` and similar spellings are
  read too). Without it the labels use `result.import_info.impedance_unit`
  when `result` has that field, else Ω, so the labels of a result without a
  unit are those of 2.1.5. Only the labels change, never the values; a
  prefixed or other unit (`'mΩ'`, `'V'`) is refused with
  `DRTtools:InvalidOptions` before the axes are touched.
- `drt_display(tau, gamma, type)` converts γ to a display type (section 11);
  the result has the shape of `tau`, and τ and γ vectors of different
  lengths are refused (`DRTtools:InvalidDRTType`).
  `drt_display(tau, gamma, type, opts)` takes the same option
  `impedance_unit`, which changes the labels only.
- `drt_kernels`, `compute_epsilon`, `assemble_A`, `assemble_penalty` and
  `map_array_to_gamma` build the discretized problem; `HMC_exact` samples a
  truncated Gaussian. Use them to set up variants of the fit.
- `check_optimization_toolbox(caller, needed)` raises
  `DRTtools:MissingToolbox` unless the Optimization Toolbox is licensed and
  the functions named in `needed` are found (Requirements at the top).
  `check_optimization_toolbox('probe', probe)` replaces the test by a
  struct of two function handles, `licensed()` and `installed(name)`, until
  it is called again with `[]`; the tests use it to check the missing cases
  without changing the MATLAB path.

### 3.10 Progress and cancel

`select_lambda_cv`, `sample_drt_posterior` and `fit_bht` take `progress_fn`,
empty or a function handle called as `stop = progress_fn(done, total,
message)` about 20 times per run (after each optimizer start for `fit_bht`);
anything else is refused with the function's options error before the run.
Returning `true` stops the run with `DRTtools:OperationCancelled`. The
handle never changes the result.

---

## 4. The relaxation-time grid

### 4.1 Why the grid matters

A spectrum measured from f_min to f_max probes relaxation times in the
**characteristic window** [1/(2πf_max), 1/(2πf_min)]: a Debye element with
time τ has its −Z″ apex at f = 1/(2πτ). The grid of basis nodes is a modelling
choice that is independent of the measured frequencies, but it bounds where a
peak can be placed: with nonnegative coefficients, γ cannot have a maximum
outside the first and last node (section 13). To place a peak near the
edge of the window, choose a grid that reaches past it (Custom range).

### 4.2 Policies

| Policy (GUI entry) | Nodes |
|---|---|
| `'reciprocal_frequency'` (τ = 1/f (legacy), **default**) | τ = 1/f, the legacy DRTtools grid |
| `'characteristic_time'` (τ = 1/(2πf)) | τ = 1/(2πf), no margin |
| `'custom_range'` (Custom range) | log-uniform from `tau_min_s` to `tau_max_s` with about `points_per_decade` nodes per decade; at least 1 per decade and at most 2000 nodes |
| explicit vector | any strictly monotone positive nodes in s, any number |

**Extending a policy grid without moving its nodes.** The field
`tau_extension` of a `'reciprocal_frequency'` or `'characteristic_time'`
policy appends nodes past both ends: a scalar d adds d decades on each side,
`[fast, slow]` sets them separately (each 0 to 5, default 0). The nodes of
the policy stay exactly where they are, and `round(d·ln 10/h)` nodes are
appended at the mean log spacing h of those nodes, so the shape factor ε and
the basis width do not change: only the support does. This is the
`tau_extension` of pyDRTtools 2.4.3. A custom range over the same span would
change the node spacing and so the basis width as well.

```matlab
policy = struct('mode', 'reciprocal_frequency', 'tau_extension', [1.5 1.5]);
fit = fit_drt(freq, Z, struct('tau_grid', policy));
```

On 1 Hz to 100 kHz at 101 points (h = 0.05 decade) this adds 30 nodes per
side. `grid_description.extension_nodes` gives the count, and the margins
describe the extended grid. With `'custom_range'` a nonzero `tau_extension`
is an error (`DRTtools:InvalidTauGridPolicy`); there the range itself sets
the support.

FWHM is the full width at half maximum of one basis function in decades of τ
(section 5). At the default shape (coefficient 0.5) it is two node spacings.
A peak within about two FWHM of a grid end can be held there by the edge
(section 13).

### 4.3 Margins and pinning

`make_tau_grid` and every fit report the margins past the window,

    fast_margin_decades = log10(1/(2*pi*f_max)) - log10(tau_1)
    slow_margin_decades = log10(tau_N) - log10(1/(2*pi*f_min))

A negative margin means that part of the window lies outside the grid. The
legacy grid τ = 1/f has margins of −0.80 (fast) and +0.80 (slow) decade:
its first node 1/f_max is log10(2π) ≈ 0.80 decade slower than the fastest
measurable time 1/(2πf_max). A relaxation between the two is visible in the
data, but its DRT peak is drawn at the first node (**grid pinning**).

`fit_drt` flags a γ peak as `pinned` (`DRTtools:GridEdgePeak`) when its
prominence is at least 5 % of max γ and it lies within 2·FWHM of the first or
last node. On a sparse grid, where 2·FWHM can span most of the grid, the
reach is capped at a quarter of the grid span in ln τ. Smaller maxima are
ripples: `diagnostics.peaks` still lists those down to 1 %, but they are
never flagged. The GUI shows this in the status line, and the τ-grid row
always shows the margins. A custom range one decade past the window on each
side frees such a peak.

The 5 % rule misses weak processes in the gap. A peak of 1 % of max γ, or
mass that merges into the slope of a neighbour, leaves no flagged maximum at
the edge, and the fit is silently wrong (sections 13.3 and 13.4). Since 2.1.4 every
`fit_drt` therefore also runs the **grid-support check**
(`diagnostics.grid_check`, `DRTtools:GridSupport`, section 13.3), which
refits on the extended nodes and needs no peak at the edge.

The fit suggests a wider range (since 2.1.3, Zilong's comment on 2.1.1; the
grid check counts since 2.1.4):
- `diagnostics.pinned_side` says which end each pinned peak is at (−1 fast,
  +1 slow).
- `diagnostics.suggested_grid` is a `custom_range` policy that ends one
  decade past both the window and the current end node on each pinned side
  and on each side of a flagged grid check (`grid_check.sides`), keeps the
  other end, and keeps the node density (rounded to 4 significant digits).
  The density is lowered where needed to keep the range within the 2000
  nodes of `custom_range` (since 2.1.6 also after the rounding of the two
  ends, which could give 2001 nodes on a narrow explicit grid).
  It is `[]` without a pinned peak or flagged check; with `grid_check =
  false` only pinned peaks set it, as in 2.1.3.
- `extend_on_edge_peak = true` refits once on it, at the same λ. The result
  then has `grid_extended = true` and `grid_extension` (`first_grid`,
  `first_peaks`, `grid`, `reason` = `'pinned_peak'`, `'grid_check'` or
  `'both'`, and `lambda_reselected = false`). The `GridEdgePeak`,
  `GridSupport` and `RinfTradeOff` warnings of the first fit are not raised;
  the refit raises its own and carries the grid check of its own grid.
  Nothing happens without a pinned peak or flagged check; there is never a
  second extension. The first fit is then the result and raises its own
  `RinfTradeOff`, `GridSupport` and `GridCheckFailed` warnings (2.1.5
  dropped `GridCheckFailed` there; `grid_check.failed` was set).
- The grid is not changed silently: the option is off by default. A λ
  selected on the first grid is too large on the extended one (section
  13.5), so with automatic selection pass `extend_on_edge_peak = true` to
  `select_lambda_cv` instead: it extends the grid before the search and
  selects λ on the extended grid (section 6.3).
- In the GUI, a result with a pinned peak or a flagged grid check shows
  **τ grid: extend & refit** in the row of the Cancel button. It switches
  the τ-grid row to the suggested custom range (the fields stay editable)
  and runs the same analysis again (simple, Bayesian, BHT or peaks); in an
  automatic mode the simple, Bayesian and peak runs select λ again
  (section 1.4).

Example: a ZARC at τ = 1.5 µs with f_max = 100 kHz. On τ = 1/f its peak is
pinned at 10 µs and R∞ = 8.6 Ω, where the true value is 2 Ω. On the suggested
range the peak is at 1.48 µs and R∞ = 1.1 Ω. In the BHT of the same spectrum
the 1σ residual score of Z′ rises from 0.02 to 1.00.

`fit_bht` checks the DRTs of both parts in the same way. It flags an end
only when both parts have a peak within one node spacing of the end node
and the measured arc is open there: −Z″ at f_max (fast end) or f_min (slow
end) is above 5 % of its maximum. The DRT of one part alone, with its
Gaussian prior and no sign constraint, can ring near an end. None of the
shipped samples is flagged. Since 2.1.4 `fit_bht` also runs the grid-support
check, on a `fit_drt` fit of the same data (section 9.1), and adds the sides
of a flagged check to its `suggested_grid`.

### 4.4 Examples

```matlab
fit = fit_drt(freq, Z);                                        % tau = 1/f (legacy)
fit = fit_drt(freq, Z, struct('tau_grid', 'characteristic_time'));    % tau = 1/(2*pi*f)
policy = struct('mode', 'custom_range', 'tau_min_s', 1e-8, ...
                'tau_max_s', 1e2, 'points_per_decade', 10);
fit = fit_drt(freq, Z, struct('tau_grid', policy));
[tau, g] = make_tau_grid(freq, 'characteristic_time');
fit = fit_drt(freq, Z, struct('tau_grid', tau));               % explicit nodes
```

Denser grids than the data (more than about one node per measured
frequency) add no information; the penalty then decides the shape between
the data.

---

## 5. Kernels and shape

Each basis function is φ(ε·(ln τ − ln τ_m)) with φ(0) = 1:

| `rbf_type` | φ(x) | Penalty orders |
|---|---|---|
| `'Gaussian'` (default) | exp(−x²) | 0, 1, 2 |
| `'C0 Matern'` | exp(−\|x\|) | 0, 1 |
| `'C2 Matern'` | exp(−\|x\|)(1 + \|x\|) | 0, 1, 2 |
| `'C4 Matern'` | exp(−\|x\|)(3 + 3\|x\| + x²)/3 | 0, 1, 2 |
| `'C6 Matern'` | exp(−\|x\|)(15 + 15\|x\| + 6x² + \|x\|³)/15 | 0, 1, 2 |
| `'Inverse quadratic'` | 1/(1 + x²) | 0, 1, 2 |
| `'Piecewise linear'` | hat functions between neighbouring nodes | 0, 1, 2 |

`drt_kernels()` returns this table with the FWHM of each φ and the closed-form
penalty integrals `ip0`, `ip1`, `ip2` (section 6.1). The legacy Inverse quadric (1/√(1+x²)) and Cauchy bases are
not offered: they decay as 1/|x|, so the integral of the real part diverges.

**Display grid.** γ is drawn on `tau_fine`, the basis range widened on each
side by x_pad/ε in ln τ, where the outermost basis functions have decayed,
with 10 points per mean basis interval. x_pad depends on the tail of φ:

| `rbf_type` | x_pad | φ(x_pad) |
|---|---|---|
| `'Gaussian'` | 3 | exp(−9) |
| `'C0 Matern'`, `'C2 Matern'`, `'C4 Matern'`, `'C6 Matern'` | 9, 11.5, 13.3, 14.8 | exp(−9) |
| `'Inverse quadratic'` | √99 ≈ 9.95 | 1e-2 (algebraic tail) |
| `'Piecewise linear'` | 3 | 0 (beyond the last node) |

The widening is capped at 3 decades per side, so a very broad basis (small
ε) does not stretch the plot and export grid without limit. Section 16 gives
the rule of pyDRTtools, which differs.

**Shape.** With `shape_control = 'FWHM Coefficient'` (default),

    epsilon = coeff_value * FWHM_phi / mean(|diff(ln tau_basis)|),

so the FWHM of each basis function in ln τ is the mean node spacing divided
by `coeff_value`: 0.5 gives functions two spacings wide. Smaller values give
wider, smoother functions; larger values narrow ones that can fit sharper
features but leave ripples between nodes. With `'Shape Factor'`, ε =
`coeff_value` directly. `compute_epsilon` returns ε and the FWHM in decades;
ε depends only on the basis nodes, not on the measured frequencies.

**Piecewise linear** coefficients are the nodal values of γ, and γ is their
linear interpolant in ln τ, zero outside the first and last node. ε does not
apply; its FWHM is one node spacing. The forward matrices (`assemble_A`) are
the exact integrals of the hats; RBF columns use a 2000-node Gauss–Legendre
rule.

---

## 6. Penalties, λ and automatic selection

### 6.1 The penalty

The fit minimizes

    || W*(A*x - b) ||^2 + lambda * x'*M*x,   x >= 0,

where M is the L2 norm of the k-th derivative of γ in ln τ,

    x'*M*x = integral (d^k gamma / d(ln tau)^k)^2 d(ln tau),   k = 0, 1, 2

(`'0th-order L2'`, `'1st-order L2'`, `'2nd-order L2'`). The 1st order
penalizes slopes and favours flat γ; the 2nd order penalizes curvature and
favours straight lines in ln τ; the 0th order (ridge on γ) shrinks γ toward
zero and is available but not the default. `assemble_penalty` builds M on any
grid; the L and R∞ rows and columns are zero. For the RBF bases, all three
orders use the closed-form Gram integrals of `drt_kernels`,
ipk(b) = ∫φ⁽ᵏ⁾(z)φ⁽ᵏ⁾(z − b)dz at ε = 1 (so ip1 = −ip0″, ip2 = −ip1″),
scaled as ε^(2k−1)·ipk(ε·|Δln τ|); no quadrature is involved. For piecewise linear the 0th and
1st orders are the exact finite-element matrices; the 2nd order is the
discrete second difference scaled as Σ 2·s_i²/(h_{i−1} + h_i) (s_i: the slope
jump at node i), which converges to ∫γ″² under refinement.

### 6.2 Choosing λ

Too small a λ fits the noise (spiky γ, split peaks); too large a λ merges and
broadens peaks. Because M is normalized the same way for every basis, λ
means the same for every kernel. A useful manual check is to change λ by a
factor of 10 either way and keep only the features that persist. A feature
that does not move with λ is not thereby proven (section 13).

### 6.3 Automatic selection by cross-validation

`select_lambda_cv` searches a dimensionless ρ: λ = ρ·λ_ref, with

    lambda_ref = ||A_w||_F^2 / trace(M),

A_w being the whitened DRT columns of the training rows after the fitted L
and R∞ columns are projected out. ρ balances the data and penalty curvatures,
so the same ρ grid suits any impedance unit, weighting or number of points.
For each fold and candidate, λ_ref is recomputed on the training rows, the
fold is fitted with `fit_drt`, and the score is the mean squared whitened
prediction error on the held-out frequencies (Z′ and Z″ of one frequency are
always held out together). A fit that fails numerically scores Inf; any
other error stops the selection.

- **Folds.** `'interleaved'` (default): fold k holds every K-th frequency,
  so each fold interpolates. `'blocked'`: K contiguous frequency bands, as in
  2.0.10; each fold then extrapolates over a whole band, which inflates the
  standard error.
- **Rules.** `'minimum_mean'` takes the lowest mean score.
  `'one_standard_error'` takes the largest ρ whose mean score is within one
  standard error (std/√K) of the minimum: a smoother DRT that predicts as
  well within the CV noise. Ties go to the larger ρ, then the higher order.
- **Lower-end fallback.** On spectra with an end the model does not
  describe, such as an inductive high-frequency end or an open
  low-frequency tail, the mean score keeps falling as ρ decreases, and
  `'minimum_mean'` lands on the first ρ of the grid whatever its range; the
  DRT then oscillates and a Bayesian run at that λ barely moves. With
  `fallback_on_boundary = 'auto'` (default; `true` means the same) such a
  choice is made again from the same scores by `'one_standard_error'`, and
  that choice, with its penalty order, replaces it when its ρ is larger. No
  fold is refitted. `sel.rule` keeps the requested rule, `sel.rule_applied`
  becomes `'one_standard_error'`, `sel.fallback` is true, and
  `DRTtools:SelectionFallback` names both values of ρ. On `data_1.csv` of
  the pyDRTtools tutorial (Gaussian, orders 1 and 2), ρ = 1e-4 (λ = 7.2e-8)
  becomes ρ = 3.16 (λ = 2.3e-3), both 2nd order. A one-SE choice on the
  first ρ as well (as on a noise-free spectrum the basis represents), a
  choice on the last ρ, an interior minimum and the `'one_standard_error'`
  rule are left as they are; `fallback_on_boundary = false` keeps every
  lower-end choice.
- `DRTtools:SelectionAtGridBoundary` warns when the choice that is kept is
  the first or last ρ; widen `rho_grid` then.
- **The grid is checked before the search** (since 2.1.4). The search runs
  on one fixed grid, and a λ selected on a grid that lacks support is a
  poor λ for an extended grid: on the boundary spectra (section 13.4) the
  λ selected on τ = 1/f and reused on the extended grid gave R∞ = 0.52 Ω
  for C07 (truth 2 Ω) in 2.1.3. `select_lambda_cv` therefore first fits
  `fit_opts` at `fit_opts.lambda` (default 1e-3) with
  `extend_on_edge_peak = false` and the grid check on (unless
  `fit_opts.grid_check = false`); its warnings are not raised (since 2.1.6
  they are not left in `lastwarn` either), and its `diagnostics` are
  returned as `sel.grid_diagnostics`.
  - With `fit_opts.extend_on_edge_peak = true`, when that base fit has a
    pinned peak or a flagged grid check with sides (it sets
    `suggested_grid`, exactly as `fit_drt` decides), the whole search runs
    on `diagnostics.suggested_grid`. `sel.grid_extended` is then true,
    `sel.grid_extension` records the first grid, its pinned peaks, the grid
    searched, the `reason` and `lambda_reselected = true`, and
    `sel.fit_options` holds that grid with `extend_on_edge_peak = false`, so
    `fit_drt(freq, Z, sel.fit_options)` fits on the grid λ was selected for
    and checks it again at the selected λ.
  - Without the option, a pinned peak or a flagged check of the base fit
    raises `DRTtools:SelectionGridSupport` once, naming the side and the
    remedy; it also says when the option was set but no grid is suggested.
    The selection itself is that of 2.1.3.

  The grid decision is taken at `fit_opts.lambda`, because the selected λ
  is not known until the grid is fixed. With `cv_min` (orders 1 and 2) on
  the 13 fast-gap boundary spectra this recovers 11 cases, as many as a
  1.5-decade extension, and C07 gives R∞ = 1.80 Ω.

```matlab
sel = select_lambda_cv(freq, Z, struct('extend_on_edge_peak', true), ...
    struct('penalty_orders', [1 2]));
fit = fit_drt(freq, Z, sel.fit_options);     % extended grid if suggested
```

```matlab
sel = select_lambda_cv(freq, Z, struct('rbf_type', 'Gaussian'), ...
    struct('rule', 'one_standard_error', 'penalty_orders', [1 2]));
fit = fit_drt(freq, Z, sel.fit_options);
```

The kernel, shape, grid, `data_used`, inductance and weights stay fixed; only
λ and optionally the penalty order are searched. Fitting the inductance can
move the choice far: on `data_1.csv` (Gaussian, orders 1 and 2, 5 folds) both
rules give ρ = 3.16 (λ = 2.27e-3, 2nd order; min CV through the fallback)
without L, but ρ = 1e-3 (λ = 7.1e-7, 2nd order) with L fitted, where the DRT
has 7 maxima instead of the 6 at λ = 1e-3 (1st order, the start-up
settings) and a Bayesian run with 20000
draws takes about 30 s and finishes. With L fitted the estimated noise is
five times smaller (1.16e-4 against 5.71e-4 Ω at λ = 1e-3), so the scores
keep much less smoothing; compare such a choice with the result at a manual
λ. Section 16 lists the
pyDRTtools selectors closest to these rules and how they differ.

---

## 7. Weighting and the noise estimate

By default every Z′ and Z″ value has the same weight. `weights` sets the
relative standard deviation of each frequency's Z′ and Z″:

- a scalar or a vector with one value per frequency, in the input order;
- `'relative'`: std = |Z|, so every frequency counts equally in relative
  terms. This keeps a large low-frequency arc or tail from dominating the
  fit of small high-frequency arcs (section 13).

The weights are relative: only their ratios enter the fit. The fit uses
W = diag(1/std) scaled to a unit mean square of its diagonal, that is the
given std times c = sqrt(mean(1./std.^2)). A constant std (a scalar) thus
gives exactly the unweighted fit, per-frequency std multiplied by any
constant give the same fit, and `'relative'` weights give the same γ (up to
the unit) whatever the unit of Z, all at the same λ. Without weights W = I.

The noise standard deviation is estimated from a residual with the
effective degrees of freedom of a regularized fit,

    sigma^2 = ||W*(A*x - b)||^2 / (n - 2*tr(S) + tr(S'*S)),

where S is the smoother of the coefficients off their bound and n the number
of fitted values. At the chosen λ the residual also contains the smoothing
bias of the regularization, which dominates on low-noise spectra (on the
exact `quickstart_two_rc.csv` at λ = 1e-2 it gives 0.505 Ω). `fit_drt`
therefore also fits a nonnegative reference at the negligible
λ_ref = min(λ, 1e-6·Σ A_γ²/tr(M)), where the sum runs over the whitened
DRT columns A_γ only (not the L and R∞ columns, so that the inductance
column 2πf does not lift λ_ref to λ), and reports

    sigma_noise = max(min(sigma(λ), sigma(λ_ref)), 1e-6*rms(b)).

The floor keeps the posterior precision finite on noise-free synthetic data.
λ itself is unchanged in the MAP and in the posterior precision. On noisy data
the two estimates agree (`data_ZARC.csv`: 0.56 Ω); on the exact two-RC
spectrum on [1e-7, 100] s, σ_noise falls from 0.505 to 0.057 Ω. It is in ohm without weights and a dimensionless multiplier
of the given std with weights: the estimate on the scaled rows times c, so
that σ_noise·std is the noise std of each value. With a scalar weight w,
σ_noise is the unweighted σ_noise divided by w. When it is undefined (for example λ = 0 with
as many free coefficients as data), `DRTtools:NoiseScaleUndefined` warns and
`uncertainty_available` is false, so no credible band can be computed.
λ = 0 with a rank-deficient model also warns `DRTtools:FitNotIdentifiable`.

---

## 8. Bayesian credible bands

### 8.1 What the band means

Given σ_noise and λ, the Tikhonov fit is the maximum a posteriori (MAP)
estimate of a Gaussian posterior truncated to x ≥ 0,

    p(x | Z) ~ exp(-(x - m)'*P*(x - m)/2),   P = C'*C / sigma_noise^2,

with C = [W·A; √λ·R], W the scaled weights of section 7 and, with weights,
sigma_noise here the noise of the scaled rows (`fit.sigma_noise`/c), and m
the joint unconstrained mean
(`fit.posterior_mean`). **L and R∞ are fixed at their MAP estimates
`fit.x(1:2)`**; only the DRT coefficients γ are sampled, from the exact
conditional

    p(γ | Z, x_F) ~ exp(-γ'*P_SS*γ/2 + r'*γ),   γ ≥ 0,
    r = P(S,:)*m - P(S,F)*x_F,

where S are the γ entries and F the fitted entries of L and R∞.
`sample_drt_posterior` samples this distribution by independent rejection
sampling or reflected HMC, maps every draw to γ(τ) on the display
grid, and reports the pointwise posterior mean and the pointwise
(1 ∓ p)/2 quantiles (R-5 definition), p = `interval_probability`.

- The band is **pointwise**: at each τ, γ(τ) lies inside with probability p.
  It is not a band that whole curves stay inside.
- L and R∞ are **not sampled**. Basis functions faster than the measured
  window act as a series resistance, so with R∞ sampled the posterior moves
  R∞ into them: on the two-RC spectrum on [1e-7, 100] s, R∞ fell from 4.7 to
  0.35 Ω and the mean DRT gained a 0.8 Ω plateau and 10 Ω of spurious
  polarization. The conditioning uses the exact linear term r above;
  slicing `m(3:end)` would condition on the unconstrained R∞ (7.2 Ω there)
  instead of the MAP (4.69 Ω) and push the band below the MAP peak. The
  returned draws hold L and R∞ constant at their MAP values.
- The band is a **quantile of γ(τ)**, not γ evaluated at coefficient
  quantiles.
- It is **conditional** on the basis, grid, λ, σ_noise and the MAP L and
  R∞. It does not
  include the uncertainty of λ or of the model. Basis functions outside the
  measured window are constrained only by the prior, so the band widens there.

### 8.2 Draws, chains, seed, ESS and R-hat

By default the GUI and `sample_drt_posterior` use `sampler = 'auto'`.
A fixed-seed pilot tries 256 rejection proposals for the fitted posterior.
If at least eight are accepted, the sampler uses rejection for every chain.
Otherwise a second pilot of 16384 proposals estimates the acceptance rate,
and the sampler uses rejection if the run would need at most 2e7 proposals
at that rate, about a minute (since 2.1.5). If neither pilot passes, or the
proposal cannot be constructed, it uses reflected HMC, exactly as before.
The pilot draws are discarded, and their random stream is fixed, so the
choice depends only on the fit and `total_draws`. `post.sampler` records the
selected method.

The second pilot matters where the rejection acceptance is below 8 in 256
(3 %) but not tiny. On the grid that the extend button suggests for the
Boundary-20 case C09 at λ = 1e-3, the acceptance is 0.47 %: 2.1.4 ran HMC,
which ended after about 4 minutes with R̂ 1.16, while rejection draws
20000 in about 10 s with R̂ 1.001. C17 at the λ of minimum-mean CV, on the
default grid, is a second example (HMC 331 s and R̂ 1.10; rejection 3.6 s
and R̂ 1.001). Among the shipped samples, only `quickstart_two_rc` at λ = 0.1
on a grid extended 1.5 decades switches; the others have no hit in either
pilot and keep HMC with the draws of 2.1.4.
Pass `sampler = 'hmc'` or `'rejection'` to select a method directly.

On a sharp spectrum the MAP often has only a few positive coefficients.
Rejection sampling draws those coefficients jointly from their Gaussian
conditional given a proposal for the others. It accepts the whole vector
with the exact density correction and checks positivity. Every accepted
vector is an independent draw of all fitted DRT coefficients. The MAP
partition sets the proposal efficiency. The posterior still includes
coefficients whose MAP value is zero.

Both methods split `total_draws` and `burn_in` evenly over `chains`
(default four), keeping 10000 of 20000 draws by default. Rejection draws
are independent from the first one, so since 2.1.6 the rejection sampler
draws only the `total_draws − burn_in` retained draws instead of drawing
and discarding the burn-in; `total_draws`, `burn_in` and `draws_used` keep
their meaning, and the progress still counts up to `total_draws`. HMC
discards its burn-in as before. HMC starts chain 1 at the MAP
plus 0.1 unconstrained marginal standard deviation and disperses the other
starts. Each HMC trajectory has a random travel time in (0, π/2).
A fixed `seed` and `generator` reproduce the draws. The caller's random
stream is restored on completion or cancellation. Fallback HMC and
explicit HMC use the same production stream.

Rescaling (normalizing) the coefficients would not help HMC on such
spectra. `HMC_exact` already whitens the posterior with its Cholesky factor
(after a diagonal equilibration for round-off), and a positive diagonal
scaling maps γ ≥ 0 onto itself, so the trajectories in the whitened frame are
the same. On the reviewer's single-RC spectrum, rescalings over six decades
changed the bounce count by less than 2 %. What makes HMC slow there is the
geometry: most coefficients sit on γ = 0 and the walls are nearly parallel.
The rejection sampler avoids this by drawing those coefficients from
exponential proposals instead of bouncing off them.

`acceptance_rate` is the fraction of retained transitions that moved.
It is normally 1 for independent rejection draws.
`proposal_acceptance_rate` measures the fraction of envelope proposals
accepted through the last requested draw of each chain. It excludes the
pilot (and, since 2.1.6, there are no burn-in draws to include). HMC
reports NaN for this field.
`max_reflections` and `capped_transitions` apply to HMC.

`rhat_max` is the largest rank-normalized split R̂ (Vehtari et al. 2021) over
the same quantities as `ess_min`: each chain is split in halves, and R̂
compares the variance between the halves with that within them, on the
normal scores of the ranks and of the folded |x − median|. 1.01 or less means
the chains agree. Above 1.05 `DRTtools:HMCNotConverged` warns that the band
is not reliable. `ess_min` combines the chains as in Vehtari et al.: chains
that disagree lower it.

`ess_min` is the smallest effective sample size over the sampled coefficients
and the γ grid nodes that the sampled basis functions reach (nodes where γ is
zero by construction, such as piecewise-linear γ outside `tau_basis`, are
left out). A coefficient that never moved counts as ESS = 1, never as fully
mixed. The band edges rest on the draws in each tail, about
ESS·(1 − p)/2 effective draws; `DRTtools:LowEffectiveTailSupport` warns when
that is below 10. With a 99 % band this needs about 2000 effective draws,
typically 20000 transitions (the default); 4000 transitions suffice for a
95 % band. The warning does not stop the run, but the band edges then carry
a large Monte Carlo error. HMC trajectories that hit a reflection cap are
kept as self-transitions (`DRTtools:HMCReflectionLimit`). Section 16 gives
the chains and draws pyDRTtools uses instead.

The stalled-chain error `DRTtools:HMCChainStuck` stops HMC if more than
half of a chain's first 100 trajectories reach the reflection cap. Many
capped trajectories do not mean that a run fails: on the grids extended
past the data, HMC can cap a quarter of its trajectories and still
converge, slowly (C01 at λ = 0.01: R̂ 1.009 after 20000 draws, about 23
minutes). On the grids that `suggested_grid` gives for C10, C12 and C13 at
λ = 1e-3, neither pilot has a hit, and HMC runs for about 4 to 6 minutes
to R̂ 1.10 to 1.23, as in 2.1.4: no sampler of DRTtools draws a reliable
band of these posteriors at that λ (shorter HMC travel times reduce the
bounces but mix no better). A larger λ helps: at λ = 0.1 on the same grids
the rejection sampler draws in about a second. Both
methods also check that at least five of the first 100 transitions move
and that at least one retained transition moves (for rejection, since
2.1.6, the first 100 retained draws, or all of them when a chain keeps
fewer). Rejection sampling stops
if a chain obtains no draw in 65536 consecutive proposals. A forced method
that stalls can be changed with `sampler` while keeping the fit and λ fixed.

```matlab
post = sample_drt_posterior(fit, struct('total_draws', 20000, 'seed', 1));
fill([post.tau_fine; flipud(post.tau_fine)], ...
     [post.gamma_lower_fine; flipud(post.gamma_upper_fine)], [0.8 0.9 1]);
```

---

## 9. The Bayesian Hilbert transform and its scores

### 9.1 Idea

A DRT model obeys the Kramers–Kronig relations, so a fit of Z′ alone predicts
Z″, and a fit of Z″ alone predicts Z′. `fit_bht` fits each part separately
with a Gaussian prior on γ,

    gamma ~ N(0, W^-1),   W = I/sigma_beta^2 + M/sigma_lambda^2,

and Gaussian noise σ_n. The hyperparameters θ = [σ_n, σ_β, σ_λ] of each part
maximize its marginal likelihood. The real-part fit then gives the Hilbert
prediction Z_H″ = ωL + A_im·γ_re and the imaginary-part fit gives
Z_H′ = R∞ + A_re·γ_im, each with a band from the posterior and the noise.

- **Restricted likelihood.** R∞ and L have a flat prior: the marginal
  likelihood is taken on the orthogonal complement of their columns, so they
  do not bias σ_n, σ_β and σ_λ; pyDRTtools has the same default.
  `legacy_prior = true` puts the published prior I/σ_β² on them too, as the
  legacy DRTtools did. The BHT of pyDRTtools up to 2.3 (`legacy_prior=True`
  of pyDRTtools) needs `legacy_prior`, `inductance` and
  `published_noise_assignment` all true (section 16.2).
- **Posterior on noise-free data** (since 2.1.5). The posterior of each part
  comes from the Cholesky factor of its precision
  H = AᵀA/σ_n² + prior. On noise-free data σ_n can be 1e-8 of the data and
  H singular to working precision: for C20 of the boundary study (section
  13.4) its condition is about 1e18, and 2.1.4 stopped with
  `DRTtools:BHTFitFailed` ("posterior precision is singular"). When the
  Cholesky factorization fails, the posterior is now computed from the QR
  factorization of the stacked system [A/σ_n; prior square root], whose
  condition is the square root of that of H. C20 then completes (its scores
  are low: its slow process lies past the measured band). A fit that the
  Cholesky factorization handles takes the same path as before, so its
  values do not change.
- **A part without signal** (since 2.1.6). When a part is identically zero
  after removing R∞ (real part) or L (imaginary part), as Z″ of a pure
  resistor `Z = 10 + 0i` or Z′ of a pure inductor, the BHT has nothing to fit: the scale of the
  hyperparameter search is log 0, and 2.1.5 stopped with
  `DRTtools:BHTFitFailed` ("No BHT imaginary start reached a finite
  marginal likelihood"). `fit_bht` now raises `DRTtools:BHTNoSignal`,
  naming the part. Only an exactly zero part is caught: a pure R + iωL, or
  a resistor with noise of 1e-9 Ω, still runs as in 2.1.5 (round-off
  leaves the data of the part nonzero).
- **Search.** The hyperparameters are searched as ratios to RMS scales of the
  data and of the DRT columns of the design (independent of the impedance and
  frequency units; the R∞ and L columns do not enter), bounded to ±6 decades,
  from `max_attempts` deterministic Halton starts; the lowest negative log
  marginal likelihood (NMLL) wins. On many spectra the NMLL keeps falling as
  σ_λ grows (the derivative prior switches off) and is flat there to about
  1e-8: the data bound σ_λ from below only, and the starts would stop
  anywhere on this plateau. So a second fit fixes σ_λ at the upper limit of
  the search and optimizes σ_n and σ_β from the best start; if its NMLL is
  not higher, it is the result and `sigma_lambda_at_limit` is true, and the
  identity prior alone regularizes. Otherwise the best start stays.
  `DRTtools:BHTNotConverged` warns about a failed optimum and
  `DRTtools:BHTHyperparameterBoundary` about σ_n or σ_β at a bound or σ_λ at
  the lower one, naming which; σ_λ at the upper limit is a result, not a
  warning.
- L is fitted with `inductance = true`, the default since 2.1.3 and the
  published BHT. Without L the imaginary fit cannot follow an inductive tail
  (Z″ > 0 at high frequency): it puts negative γ at the shortest τ, and the
  Hilbert prediction of Z′ misses the data at both ends of the arc. On two
  ZARCs with L = 0.2 µH (6 of 71 points inductive, 0.3 % noise) the 1σ
  residual score of Z′ is 0.08 without L and 0.85 with it. A run with
  `inductance = false` warns `DRTtools:BHTInductiveDataWithoutL` when the
  highest-frequency points, at least two in a row, have Z″ > 0 and the
  largest exceeds 3 σ_n of the imaginary fit. The GUI always fits L in the
  BHT; its inductance menu applies to the DRT fits, and "Discard Inductive
  Data" still selects the data.
- **Penalty.** `penalty_type` is `'1st-order L2'` (default) or
  `'2nd-order L2'`. The 0th-order penalty is not offered for the BHT: it
  raises `DRTtools:InvalidBHTOptions` with "The Hilbert transform needs
  penalty_type '1st-order L2' or '2nd-order L2'; got '0th-order L2'.", and
  the GUI shows this message in the "BHT Fit Failed" dialog. Section 16
  gives the BHT penalties of pyDRTtools.
- **Grid support** (`grid_check`, default `true`, since 2.1.4). The BHT
  has the same blind spot as the DRT fit (section 13). A weak fast process
  in the 0.8-decade gap of τ = 1/f leaves no peak at the end of either
  DRT, so the edge rule above raises nothing, yet the Hilbert prediction of
  Z′ misses data that obey the Kramers-Kronig relations exactly: on the
  boundary spectra C10 and C12 (0.1 Ω at 2.5 µs beside 10 Ω, 1 Hz to
  100 kHz, noise-free) the 1σ residual score of Z′ is 0.06 and 0.04 on the
  default grid and 1.00 on the extended one, against 1.00 for the controls.
  Such scores read like a KK violation. The check fits the same data with
  `fit_drt` on the same nodes and basis (`rbf_type`, the BHT's ε as
  `'Shape Factor'`) at the `fit_drt` defaults at which the thresholds of
  `check_tau_grid` were calibrated (λ = 1e-3, `'1st-order L2'`, combined
  data, no L), and runs `check_tau_grid` on that fit. The result is
  `diagnostics.grid_check`; its R∞, residuals and peak table are those of
  that `fit_drt` fit, not of the BHT parts. A flagged check raises
  `DRTtools:GridSupport` and adds its sides to `diagnostics.suggested_grid`,
  so `extend_on_edge_peak` and the GUI button refit on it, recording
  `grid_extension.reason`. It flags C06, C09, C10, C12 and C17 on the fast
  side, noise-free and with 0.005 Ω noise, and none of C01, C03, C18 or the
  shipped samples. It adds 0.1 to 0.9 s to a BHT of 0.4 to 13 s and changes
  no BHT value. L is left out of the check because the nonnegative fit
  trades L against fast γ: with L the shipped LIB spectra would be flagged.
  Do not compare BHT scores across grids: on an extended grid the fast γ
  past the data trades with R∞ in Z′, the Hilbert band of Z′ widens, and
  the scores of every spectrum rise, controls and shipped samples included
  (`tools/measure_bht_grid.m` reproduces these numbers).

### 9.2 Scores

All scores lie in [0, 1]; 1 means full agreement with the Kramers–Kronig
relations. Each comes for the real (`_re`) and the imaginary (`_im`) part:

| Score | Definition |
|---|---|
| `s_res` (3 × 1) | fractions of the measured values inside the 1σ, 2σ and 3σ bands of the Hilbert prediction (band edges count as inside) |
| `s_mu` | 1 − ‖μ_DRT − μ_H‖ / (‖μ_DRT‖ + ‖μ_H‖), the agreement of the fitted and the Hilbert-predicted means |
| `s_HD` | 1 − mean Hellinger distance between the fitted and predicted Gaussian marginals |
| `s_JSD` | 1 − mean Jensen–Shannon divergence of the marginals / log 2, by Monte Carlo with `num_mc_samples` draws |

For Gaussian noise, `s_res` should approach 0.68, 0.95 and 0.997. Values far
below, or a structured Hilbert residual, point to drift, nonstationarity or
an instrument artefact. `s_mu` near 1 is easy to reach and mostly flags gross
inconsistency; `s_HD` and `s_JSD` are stricter, because they also compare the
widths. The scores are diagnostics under this model, not probabilities that
the data are valid. Read them together with the residual plots.

**Residual bands.** The band of the real residual uses σ_n of the real fit,
the noise the measured Z′ actually contains (and likewise for Z″). The
published BHT, the legacy code and 2.0.10 used the other part's σ_n; set
`published_noise_assignment = true` to reproduce them.

The scores use a seeded RNG (`seed` 0), so a run is reproducible.

---

## 10. Gaussian peaks

`fit_gaussian_peaks` fits

    gamma(tau) = sum_k h_k * exp(-(ln tau - mu_k)^2 / (2*sigma_k^2))

to a DRT by least squares. Peaks are added one at a time, each starting at the
largest **positive** residual; then all peaks are refitted together by
`fmincon` (SQP with an analytic gradient) with h ≥ 0, μ inside the τ range and
σ ∈ [0.1·d, span of ln τ], d being the mean ln-spacing of the measured
frequencies. If γ has no positive value, `DRTtools:NoPositivePeakResidual`
is an error; if no residual is positive after a later peak, it is a warning
and fewer peaks are returned. A non-converged fit warns
`DRTtools:PeakFitNotConverged`.

- Parameters are physical: height in Ω, τ_peak = exp(μ) in s, σ in ln τ.
  The resistance of peak k is h_k·√(2π)·σ_k.
- `max_gaussian_peak_count(freq)` = min(10, floor(N_freq/3)): each peak has
  three parameters.
- A Gaussian in ln τ is a shape model. Peaks with heavier tails (a ZARC, a
  Havriliak–Negami) are under-collected, so the summed peak resistances can
  differ from ∫γ d ln τ by several percent. Compare the sum with
  `trapz(log(fit.tau_fine), fit.gamma_fine)` and inspect `gamma_fit` before
  using areas quantitatively.
- More peaks always fit better. Use only as many as the DRT shows clearly
  and the credible band supports.
- Section 16 compares this fit with the peak fits of pyDRTtools.

```matlab
p = fit_gaussian_peaks(fit.tau_fine, fit.gamma_fine, 2, struct('freq', freq));
tau_peak = exp(p(2, :));  R_peak = p(1, :).*sqrt(2*pi).*p(3, :);
```

---

## 11. The six DRT display types

γ(ln τ) is a density per unit ln τ, in Ω. The same DRT can be drawn against
τ, the characteristic frequency f_char = 1/(2πτ) or the rate 1/τ, and as γ or
as a density per unit of that variable. The densities carry the Jacobian of
the change of variable:

| Type | x | y | Unit of y |
|---|---|---|---|
| 1 | τ [s] | γ(ln τ) | Ω |
| 2 | f_char = 1/(2πτ) [Hz] | γ(ln τ) | Ω |
| 3 | τ [s] | g_τ = γ/τ | Ω/s |
| 4 | f_char [Hz] | g_f = γ/f_char | Ω/Hz |
| 5 | 1/τ [1/s] | γ(ln τ) | Ω |
| 6 | 1/τ [1/s] | g_1/τ = γ·τ | Ω·s |

so that

    gamma d(ln tau) = g_tau dtau = g_f df_char = g_1/tau d(1/tau)   (in magnitude)

and each integrates to the same polarization resistance. Types 1, 2 and 5 show
the same curve on a relabelled axis (1/τ = 2π·f_char). Types 3, 4 and 6
reshape it: g_τ weights fast processes up and g_1/τ slow ones, so peak heights
are not comparable across types. Peak positions in γ (types 1, 2, 5) are the
ones that match the −Z″ apex of a Debye element.

The GUI menu lists the γ types first (1, 2, 5), then the densities (3, 4, 6).
`drt_display(tau, gamma, type)` and the export use the type numbers of the
table. The table gives the units for data in Ω; for area-specific data
(section 2.2) Ω stands for that unit, which the GUI and
`drt_display(tau, gamma, type, opts)` with `impedance_unit` write in the
labels since 2.1.6 (section 3.9). (The legacy "g vs frequency" type used the wrong Jacobian, and its
"gamma vs frequency" axis was 1/τ labelled as a frequency.)

---

## 12. Export format

Both exports are comma-separated text files. Numbers use `%.17g`, so they read
back to the same doubles. The file is written to a temporary file in the
target folder and then moved over the target; a failed export leaves an
existing file intact and no temporary file behind.

Before anything is written, the export refuses with `DRTtools:ExportFailed`
a file name that is not a nonempty character row or string scalar, a target
that is a folder, and an existing target that is write-protected (it is not
replaced). A missing folder, or a target held open by another program,
fails with the same identifier. `import_info`, `selection` and `posterior`
must have the fields the export reads, otherwise
`DRTtools:InvalidExportOptions` names the struct and the missing fields:

| Struct | Fields read |
|---|---|
| `import_info` | `source`, `frequency_unit`, `imaginary_convention`, `removed_rows` |
| `selection` | `rule`, `rho`, `scores`, `folds`; `fallback` when `rule_applied` is present |
| `posterior` | `seed`, `total_draws`, `burn_in`, `interval_probability`, `ess_min` (and `chains`, `max_reflections`, `rhat_max`, `sampler`, `proposal_acceptance_rate`, `acceptance_rate`, `capped_transitions` when present); `tau_fine` and `gamma_mean_fine`, `gamma_upper_fine`, `gamma_lower_fine` for `'fine'`, or the three `..._measurement` fields for `'measurement'` |

`export_drt` also checks `peak_report` (`peak_count`, `exitflags`), which
needs `peaks`. Fields of your own (such as `discarded_inductive_rows`) are
allowed.

### 12.1 Header

Each file starts with `# key: value` lines:

| Key | Content |
|---|---|
| `software_version`, `created` | DRTtools version, creation time of the result |
| `source_file`, `frequency_unit`, `imaginary_convention`, `removed_rows`, `impedance_unit`, `impedance_unit_source` | from `import_info` (when given); `impedance_unit_source` only when the file named a unit. `impedance_unit` is the unit of every impedance in the file: the columns and header keys whose names end in `_ohm`, and the resistances in `_ohm_per_s`, `_ohm_per_hz` and `_ohm_s` columns, are in it (Ω, or Ω times an area such as Ω cm²) |
| `discarded_inductive_rows` | high-frequency inductive rows left out of the fit (GUI exports, or an `import_info.discarded_inductive_rows` field you add) |
| `data_used`, `inductance` | fitted data and inductance setting |
| `rbf_type`, `shape_control`, `coeff_value`, `epsilon` | basis and shape |
| `penalty_type`, `lambda` | penalty and its weight |
| `selection_rule`, `selection_rule_applied`, `selection_fallback`, `rho`, `fold_count`, `folds` | when λ came from `select_lambda_cv` (`selection`): the requested rule, the rule that made the choice and 1 when the lower-end fallback replaced it (else 0) |
| `sigma_noise`, `weights` | `fit_drt` results: the noise estimate `fit.sigma_noise` (ohm, or a multiplier of the given std when weighted), and the `weights` option as `none`, `relative`, `scalar <value>` or `per-frequency (<N> values)` |
| `tau_grid_policy`, `tau_min_s`, `tau_max_s`, `N_tau` | the τ grid |
| `fast_margin_decades`, `slow_margin_decades` | `diagnostics.margins` (since 2.1.4, as are the keys below up to `grid_check_peaks_at_new_end`) |
| `tau_extension` | `fast, slow` decades, only when the grid policy has a nonzero `tau_extension` |
| `grid_extended` | 1 when the result was refitted on an extended grid (`extend_on_edge_peak` or the GUI button), or when the selection searched on one; else 0 |
| `first_grid_policy`, `first_grid_tau_min_s`, `first_grid_tau_max_s`, `first_grid_N_tau`, `grid_extension_reason`, `lambda_reselected` | only when `grid_extended` is 1: the first grid, the `reason`, and 1 when λ was selected on the extended grid (0 for a `fit_drt` refit at the same λ). For a BHT, whose hyperparameters are optimized again, `lambda_reselected` is `not applicable (BHT hyperparameters)` (2.1.4 wrote 0) |
| `pinned_peaks` | number of pinned peaks (`fit_bht`: of pinned ends) |
| `extrapolated_area_fast_ohm`, `extrapolated_area_slow_ohm` | `diagnostics.extrapolated_area` (not for `fit_bht`) |
| `grid_check` | `not run`, `not needed`, `failed` (the refit failed numerically, `DRTtools:GridCheckFailed`), `ok` or `flagged`. `not needed`: the grid already reaches far enough past the data that the check adds no node and refits nothing (`grid_check.needed` false; 2.1.4 wrote `ok`). When flagged also `grid_check_side` (`fast`, `slow` or `fast and slow`), `grid_check_delta_R_inf_ohm` (`not fitted` without R∞) and `grid_check_rss_ratio` |
| `grid_check_peaks_at_new_end` | rows of the check's peak table with `at_new_end`, when a check ran and was needed |
| `export_grid`, `drt_type` | `fine` or `measurement`, and the display type (DRT export only) |
| `seed`, `total_draws`, `burn_in`, `interval_probability`, `ess_min`, `chains`, `max_reflections`, `rhat_max` | Bayesian sampling (with `posterior`; the last three since 2.1.3) |
| `sampler`, `proposal_acceptance_rate`, `acceptance_rate`, `capped_transitions` | the sampler of `sample_drt_posterior` (with `posterior`, after the keys above, since 2.1.6): `hmc` or `rejection`; accepted / proposed draws of the rejection sampler (`not applicable (HMC)` for HMC); the share of retained transitions that moved; the HMC trajectories that reached `max_reflections` (0 for rejection) |
| `seed`, `num_mc_samples`, `legacy_prior`, `published_noise_assignment`, `s_res_re` … `s_JSD_im` | BHT result |
| `peak_count` | with `peaks` |
| `warnings` | always the last line: the `DRTtools:` warnings of the selection, the fit, the posterior and the peak fit, comma-separated, or `none`. They are derived from the results, under the conditions in which the functions raise them: `SelectionGridSupport`, then `SelectionFallback` or `SelectionAtGridBoundary` (from `selection`); `GridEdgePeak`, `OpenLowFrequencyTail`, `NoiseScaleUndefined`, `RinfTradeOff`, `GridSupport` (`fit_drt`); `BHTHyperparameterBoundary`, `BHTNotConverged`, `BHTInductiveDataWithoutL`, `GridEdgePeak`, `GridSupport` (`fit_bht`, from the exit flags, bounds and noise of its parts); `HMCReflectionLimit`, `HMCNotConverged`, `LowEffectiveTailSupport` (`posterior`: `capped_transitions` > 0, `rhat_max` > 1.05, fewer than 10 effective draws per tail); `PeakFitNotConverged`, `NoPositivePeakResidual` (`peak_report`, the third output of `fit_gaussian_peaks`). The BHT, sampling and peak warnings are listed since 2.1.5; 2.1.4 wrote `none` for them. `FitNotIdentifiable` leaves no trace in the result and is not listed, and peak warnings are listed only when `peak_report` is given (the GUI passes it). `GridCheckFailed` (a refit or a BHT proxy fit of the grid check that failed numerically) is listed for both. Warnings of the import and of `setup_drttools` (`PositiveImaginaryColumn`, `OldMatlab`) are not warnings of a result and are not listed |

The lines of 2.1.3 keep their keys, values and order; the grid lines come
after `N_tau` and before `export_grid`. `frequency_unit` and
`imaginary_convention` describe the source file; the
exported columns are always in Hz with signed Z″, and `read_eis_file` reads
an export by its column names (section 2.2), so an `export_fit_eis` file
reads back as the fitted impedance. `impedance_unit_source` also describes
the source file; `impedance_unit` describes the exported values. The column
names keep the suffix `_ohm` for every unit, so that they stay the same for
the programs that parse them; `read_eis_file` takes the unit of a DRTtools
export from its `impedance_unit` line (section 2.2), so an export of data
in mΩ cm² reads back exactly and in Ω cm² (before 2.1.5: in Ω). Read back
and exported again, it writes `impedance_unit: Ω cm²` and
`impedance_unit_source: Ω cm²`. The column names keep their 2.1.5 names in
2.1.6 too, although the GUI plots now show the area-specific unit: under
`impedance_unit: Ω cm²` every `_ohm` column and key is in Ω cm², and
`L_henry` (section 12.2) is in H cm². An `export_drt` file is not a spectrum;
`read_eis_file` refuses it (`DRTtools:NotASpectrum`).

### 12.2 `export_drt`

After the header come two lines `L_henry, <value>` and `R_inf_ohm, <value>`,
in H and Ω, or in H and Ω times the area of the `impedance_unit` line (H cm²
and Ω cm² for data in Ω cm²; the names stay).
A value that was not fitted is written as `L_henry_not_fitted, 0` or
`R_inf_ohm_not_fitted, 0`. Then a table whose first column is the display
abscissa (`tau_s`, `characteristic_frequency_hz` or `reciprocal_tau_per_s`)
and whose other columns depend on the result; `<y>` is the display ordinate
(`gamma_ohm`, `g_tau_ohm_per_s`, `g_frequency_ohm_per_hz` or
`g_reciprocal_tau_ohm_s`):

| Result | Columns after the abscissa |
|---|---|
| simple fit | `<y>` |
| Bayesian (`posterior`) | `map_<y>`, `posterior_mean_<y>`, `upper_<y>`, `lower_<y>` |
| BHT | `gamma_real_mean_ohm`, `gamma_imaginary_mean_ohm` (or `real_mean_<y>`, `imaginary_mean_<y>`) |
| peaks (`peaks`) | a parameter table `peak_number, peak_height_ohm, mu_ln_tau, sigma_ln_tau, tau_peak_s, characteristic_frequency_peak_hz`, then after `# peak_profiles` the columns `map_<y>`, `peak_<y>_1`, `peak_<y>_2`, … |

**Rows.** `'fine'` writes the display grid as plotted (for a Bayesian
export, the grid of the bands). `'measurement'` writes τ = 1/(2πf) at the
measured frequencies, with γ evaluated exactly from the basis coefficients (no
interpolation), and f_char equal to the measured f.

### 12.3 `export_fit_eis`

One row per measured frequency, by descending frequency. The impedance
columns are in the unit of the `impedance_unit` line (Ω without
`import_info`):

| Result | Columns |
|---|---|
| `fit_drt` | `observation_frequency_hz, mu_Z_re_ohm, mu_Z_im_ohm, Z_re_res_ohm, Z_im_res_ohm` (model and model − data) |
| `fit_bht` | first the score lines `s_res_re, …` to `s_JSD_im, …`; then `observation_frequency_hz, mu_Z_re_ohm, mu_Z_im_ohm` (each part's own fit), `Z_H_re_ohm, Z_H_im_ohm` (each part predicted from the other), `Z_H_re_band_ohm, Z_H_im_band_ohm` (their standard deviations, noise included), `Z_H_re_res_ohm, Z_H_im_res_ohm` (Z_H − Z) |

To read the table of a simple, Bayesian or BHT DRT export back, skip the
header and the L and R∞ lines:

```matlab
n = find(~startsWith(readlines(file), '#'), 1) + 1;
T = readtable(file, 'NumHeaderLines', n, 'VariableNamingRule', 'preserve');
```

---

## 13. Grid edges, extrapolation and low-frequency tails

### 13.1 Why a nonnegative basis cannot peak outside its nodes

Every basis function is radial and decreases away from its node. Below the
first node τ_1 each term of γ = Σ x_m φ(ε(ln τ − ln τ_m)) therefore increases
with ln τ, and with x_m ≥ 0 so does their sum: γ is monotone below τ_1 and,
likewise, above τ_N. Whatever λ and ε are, the largest value of γ lies within
[τ_1, τ_N]. A relaxation faster than τ_1 is drawn as a peak **at** τ_1 (or
on the slope next to it), and the part of its resistance the basis cannot
reach goes into R∞. The piecewise-linear basis is zero outside its nodes and
behaves the same way.

### 13.2 The legacy 0.8-decade gap

The legacy grid places its nodes at τ = 1/f, so τ_1 = 1/f_max. The fastest
time the data resolve is 1/(2πf_max), log10(2π) ≈ 0.80 decade faster. A
process with a time constant in that gap has its −Z″ apex inside the
measured range, yet the legacy DRT puts its peak at the grid floor, up to
0.8 decade too slow, and R∞ absorbs part of its resistance. (The legacy grid
is shifted, not narrowed: it has a 0.8-decade margin at the slow end.) The
forward model of the legacy grid is exact; the defect is only the missing
margin on the fast side.

### 13.3 The checks

The edge-peak rule of section 4.3 needs a maximum of at least 5 % of max γ
near the grid end. A weak process in the gap of section 13.2 does not leave
one: in the boundary study of 2.1.3 (section 13.4) the edge maxima of C10,
C12 and C13 (0.1 Ω at 2.5 µs beside 10 Ω) had 0.7 to 0.9 % of max γ, and
C11 and C17 had no maximum near the edge at all. Six of the 13 fast-gap
spectra raised no warning at λ = 1e-3. Lowering the threshold cannot fix
this, because the missing maximum is the defect itself.

**The grid-support check** (`check_tau_grid`, run by `fit_drt` with
`grid_check = true`, the default) asks instead whether the fit changes when
the grid gets more support. It refits the data once on the same nodes with
nodes appended at their mean log spacing past both ends, at the same λ,
penalty, basis width, weights, data and inductance, and compares the two
fits. By default it extends each side whose grid ends less than one decade
past the characteristic window to one decade past both the window and the
end node: on τ = 1/f, 1.80 decades on the fast side and 1.00 on the slow
side (36 and 20 nodes for 20 points per decade). The slow side is not
extended when the fit reports an open low-frequency tail (`open_tail`,
section 13.7): a DRT cannot represent the tail, and nodes past the data
would only take up its resistance at times the data do not locate. On the
shipped LIB spectra such an extension lowers the residual by 15 to 3200
noise variances, depending on the options, and the extended fit places 47
to 74 % of the polarization resistance past the measured window. `DRTtools:OpenLowFrequencyTail` covers that end, and
the check then tests the fast side alone; `check_tau_grid(fit,
struct('tau_extension', [0 1]))` checks the slow side anyway. The check is
**flagged** when the extension

- lowers the weighted residual sum of squares by more than 10 noise
  variances (`rss_drop_score > 10`) and by more than 1 %
  (`rss_ratio < 0.99`); when the fit has no noise scale (`sigma_noise` NaN,
  e.g. λ = 0), by more than 5 % (`rss_ratio < 0.95`), or
- moves R∞ by more than 3 posterior standard deviations of R∞ of the
  extended fit (`R_inf_score > 3`).

The added basis functions lie outside the measured band, so on adequate
support they can absorb only a few noise variances. The thresholds come from
`tools/calibrate_grid_check.m`: 50 noise realizations (standard deviation
0.001, 0.005 and 0.02 Ω) of the controls C01, C02, C03 and C18 and of the
gap cases C06, C09 and C10, at λ = 1e-3 and 1e-5. In the 1200 control fits
the largest drop was 4.8 noise variances and the largest R∞ score 0.72 (no
false alarm); on the shipped samples the largest drop is 0.078 at default
options (0.87 over 200 unflagged fits with other options). In the 900
gap-case fits the smallest drop was 25.7 (all detected). `sides` lists the
extended sides on which the refit puts at least 10 % of the larger of the
two areas beyond the old end nodes (`area_beyond`).

The calibration is for default options. Over other common settings of the
seven shipped samples (τ = 1/f and τ = 1/(2πf), with and without
inductance, 1st- and 2nd-order penalty, λ = 1e-2 to 1e-5; 224 fits) the
check is flagged in 24 fits: the three LIB spectra with inductance fitted
on τ = 1/f, on the fast side. The edge-peak rule of 2.1.3 already reports a
pinned peak at that end in 21 of them.

A flagged check raises `DRTtools:GridSupport`, which names the side, the R∞
of both fits and the residual ratio. It sets `diagnostics.suggested_grid`
for its sides, so `extend_on_edge_peak` and the GUI button refit on it
(section 4.3). The check never changes the fitted values: with every option
at its default the fit is that of 2.1.3. It costs one extra fit on a longer
grid. Since 2.1.5 that refit computes only the basis columns of the added
nodes: the others are those of the fit, which `assemble_A` reuses, to the
bit. The first fit of a spectrum with the check takes 1.4 to 1.6 times as
long as one without it (2.1.4: 2.2 to 2.5 times; LIB_data, 107
frequencies: 0.49 s against 0.34 s; measured on one machine, MATLAB R2026b,
with the stored columns cleared). A repeated fit of the same data reuses
every column and is faster than in 2.1.4; the check is then the larger part
of it.
`grid_check = false` turns it off. A side that already reaches
one decade past the window is not extended, so a wide custom range is not
refitted at all (`needed` false).

A refit that fails numerically (`DRTtools:FitSolverFailed`, or a matrix
that is not positive definite) no longer stops `fit_drt`, as it did in
2.1.4: the fit stands, `grid_check.failed` is true with the message in
`grid_check.failure`, the grid is not checked (`flagged` false), and
`DRTtools:GridCheckFailed` says so; the export header writes
`grid_check: failed`. Any other error of the refit is raised. In
`fit_bht` a failed proxy fit or refit leaves the BHT as it is, its grid
unchecked (`grid_check.failed` true either way, with the same warning, the
`grid_check: failed` header line and the GUI note).
`check_tau_grid('failed', message)` returns the check of a check that could
not run, as `fit_bht` stores it when its proxy fit fails.

**Peak table.** `grid_check.peaks` pairs the peaks of the fit (those of
`diagnostics.peaks`, prominence ≥ 1 % of max γ) with those of the refit, and
labels each row:

| Label | Meaning |
|---|---|
| `stable` | paired one to one, time within 0.10 decade and area within 20 % |
| `shifted` | paired one to one, the time or the area outside these tolerances (`shift_decades`, `area_ratio` say which) |
| `split` | one peak of the fit paired with two or more of the refit |
| `merged` | two or more peaks of the fit paired with one of the refit |
| `new` | a peak of the refit without a partner; it lies beyond the original nodes, or the fit has no peak |
| `lost` | a peak of the fit without a partner in the refit |

A fit without peaks (γ ≡ 0, as at a very large λ, or no maximum of 1 %
prominence) has nothing to pair: when the fit has none, every peak of the
refit is `new`; when the refit has none, every peak of the fit is `lost`;
when neither has one, the table has no rows. (Until 2.1.5 one side without
peaks stopped `check_tau_grid` with an index error.)

The table is a MATLAB `table`, one row per pair or unpaired peak, sorted by
time, with the variables `label`, `tau_original` [s], `gamma_original` [Ω],
`area_original` [Ω], `tau_extended`, `gamma_extended`, `area_extended`,
`shift_decades` (log10 of `tau_extended/tau_original`), `area_ratio`,
`beyond_nodes` (the refit peak lies outside the original nodes) and
`at_new_end`; NaN marks the side a row does not have. Without a refit
(`needed` false) it has no rows.

Each peak owns the stretch of ln τ between the γ minima towards its
neighbouring peaks (the outer stretches run to ±∞), and its area is ∫γ d ln τ
over that stretch, so the areas of a fit add up to its total. Two peaks are
paired when each apex lies in the other's stretch; a refit peak inside the
old nodes, or an original peak, left over is then paired with the peak whose
stretch holds it. For the refit, maxima down to 0.1 % of max γ are also
listed when they lie within reach of a new grid end, where resistance that
the data do not place gathers. `at_new_end` marks a refit peak within
min(2·FWHM, a quarter of the grid span) of an end that the check added: its
time is not located by the data (section 13.8). On the default grid at
λ = 1e-3, the controls C01, C02, C03 and C18 are `stable`, the peak that C06
draws at the first node is `shifted` to 2.5 µs, and the weak targets of C12
and C13 are `new`.

**The other checks**, on every grid:

| Check | Where | Meaning |
|---|---|---|
| `margins` | the grid past the window on each side, in decades | negative: part of the window lies outside the grid |
| `pinned`, `pinned_side`, `DRTtools:GridEdgePeak` | a γ peak of prominence ≥ 5 % of max γ within min(2·FWHM, a quarter of the grid span in ln τ) of τ_1 or τ_N | the peak may sit on the grid edge rather than at the process (section 4.3) |
| `suggested_grid` | set by pinned peaks and by the sides of a flagged grid check | a custom range one decade past the data on those sides, for `extend_on_edge_peak` and the GUI button |
| `extrapolated` | a γ peak outside [1/(2πf_max), 1/(2πf_min)] | no measured frequency constrains its position |
| `apex_hz`, `apex_at_edge` | the −Z″ maxima, and whether the largest is at f_max or f_min | an apex at the edge means an arc that is not closed |
| `extrapolated_fraction`, `extrapolated_area` | share of ∫γ d ln τ outside the window, and the areas `[fast, slow]` in Ω | resistance placed where there are no data |
| `R_inf_tradeoff`, `DRTtools:RinfTradeOff` | R∞ fitted, γ faster than the window present, and R∞ on its bound 0 or the fast extrapolated area ≥ 25 % of R∞ plus that area | R∞ and the fast γ are not separately determined (section 13.5) |
| `open_tail`, `DRTtools:OpenLowFrequencyTail` | −Z″ still rising towards f_min (the least-squares slope of −Z″ against ln(1/f) over the lowest decade, at least 5 points, above 3 standard errors), or phase below −40° at f_min | diffusion- or blocking-like tail (section 13.7) |

The GUI status line lists them after each fit (section 1.4), the export
header records them (section 12.1), and `result.diagnostics` holds them.

When the check is flagged, refit on a grid that reaches past the data: a
policy with `tau_extension`, `diagnostics.suggested_grid`, or
`extend_on_edge_peak = true`. With automatic λ, let `select_lambda_cv`
extend the grid before the search (section 6.3). Then read the peak table
and section 13.8 before interpreting a peak in the former gap.

### 13.4 λ-stability is not evidence at the grid edge

A peak pinned to the first node stays there for any λ: the constraint, not
the penalty, holds it. A λ sweep therefore shows a pinned peak as perfectly
stable, exactly like a well-resolved one. Stability under λ shows that a
feature is not noise; it says nothing about whether a peak at the grid edge is
in the right place. Check the grid margins, the `pinned` flag and the grid
check instead, and refit on a wider grid: a free peak stays put, a pinned one
moves with the edge.

The converse also holds: the grid limits what λ can achieve, and λ limits
what the grid can achieve. The boundary study of 2.1.3 (Yuhao, 24 November
2026; the spectra and results are in `tests/fixtures/boundary20/`) fits 20
synthetic RC spectra, 1 Hz to 100 kHz, with Z = 2 Ω + Σ R_k/(1 + i2πfτ_k).
In 13 of them (C05–C17) the target sits in the gap of τ = 1/f, mostly at
2.5 µs. A target counts as recovered when exactly one maximum of
prominence ≥ 1 % of R·ε/√π lies in its catchment, within 0.10 decade of the
true time. `tools/run_boundary20.m` reproduces the table from
`native_2.1.4.csv`; the 2.1.3 values are those of `native_2.1.3.csv`.

| Recovered of 13 | τ = 1/f | 1.5-decade extension (`tau_extension`) | τ = 1/(2πf) | `extend_on_edge_peak`, 2.1.3 | `extend_on_edge_peak`, 2.1.4 | λ selected on the extended grid (2.1.4) |
|---|---|---|---|---|---|---|
| λ = 1e-3 | 0 | 7 | 7 | 7 | 7 | — |
| λ = 1e-5 | 0 | 11 | 11 | 8 | 11 | — |
| min CV | 0 | 11 | 11 | 7 | 10 | 11 |
| one-SE CV | 0 | 11 | 11 | 7 | 10 | 11 |

Under CV, the `extend_on_edge_peak` columns reuse the λ selected on τ = 1/f
for the refit; the last column passes `extend_on_edge_peak = true` to
`select_lambda_cv` (section 6.3). On τ = 1/f no target is recovered under
any λ. On an extended grid λ = 1e-3 recovers only 7: C10, C12, C13 and C17
are refitted but drawn at 0.43 to 0.59 times their time, because at that λ
the penalty pulls the weak peak into its neighbour. With every option at
its default, the 2.1.4 results on τ = 1/f, the 1.5-decade extension and
τ = 1/(2πf) equal those of 2.1.3 in every workflow; only the warnings
differ. On τ = 1/f the gap cases warn as follows:

| Gap cases (13) | λ = 1e-3 | λ = 1e-5 | min CV |
|---|---|---|---|
| `GridEdgePeak` (2.1.3 and 2.1.4) | 7 | 8 | 8 |
| `GridSupport` (2.1.4) | 12 | 12 | 12 |
| no warning, 2.1.3 | 6 (C10–C14, C17) | 5 (C10–C14) | 5 (C10–C14) |
| no warning, 2.1.4 | 1 (C11) | 1 (C11) | 1 (C11) |

The grid check also flags C04 at λ = 1e-3 (a target at the first node,
which is pinned) and C19 (a target faster than the band); it flags none of
the controls C01, C02, C03 and C18. C20 (a target slower than the band) has
an open tail, so the check leaves its slow side alone (section 13.3); its
peak is pinned at the slow end and it raises `GridEdgePeak` and
`OpenLowFrequencyTail`, as in 2.1.3. In the CV workflows `select_lambda_cv`
reports these 15 spectra (the 12 gap cases, C04, C19 and C20) with
`DRTtools:SelectionGridSupport` when the option is not set.

### 13.5 The R∞ versus fast-node trade-off

Extending the grid is not free. Basis functions much faster than the window
contribute a nearly constant real part over the measured frequencies, which
is what R∞ does. The data then cannot tell R∞ from the fastest nodes, and the
penalty decides the split: R∞ can come out too small (even zero) with the
missing resistance spread over extrapolated nodes, `extrapolated_fraction`
grows, and the Bayesian chain mixes more slowly at those nodes. Likewise, very
slow nodes act like a series capacitance at low frequency. Hence:

- treat γ outside the window as extrapolation, not as a process;
- report R∞ + (the γ mass beyond the fast edge of the window) when comparing
  high-frequency resistances, and compare R∞ between grids;
- do not extend much more than about two basis widths past the window; this
  is a compromise between pinning and this trade-off.

`DRTtools:RinfTradeOff` (and `diagnostics.R_inf_tradeoff`) reports the
trade-off when R∞ is fitted, the fit has γ faster than the window
(`extrapolated_area(1)` > 1e-6·∫γ), and either R∞ ≤ 1e-6·(R∞ + ∫γ) (on its
bound 0) or `extrapolated_area(1)` ≥ 0.25·(R∞ + `extrapolated_area(1)`).
The message gives R∞, the fast area and their sum, which the data still
fix. On τ = 1/f the γ beyond the fast window end is zero, so it is not
raised there, also when R∞ is fitted as 0 (a spectrum without series
resistance). In the boundary study (truth R∞ = 2 Ω):

| Case, grid, λ | R∞ / Ω | `RinfTradeOff` |
|---|---|---|
| C07 (10 Ω at 1.6 µs), τ = 1/f, λ = 1e-3 | 8.93 | no (`GridSupport`, `GridEdgePeak`) |
| C07, 1.5-decade extension, λ = 1e-3 | 0.80 | yes |
| C07, 1.5-decade extension, λ = 1e-5 | 1.74 | yes |
| C07, min CV on τ = 1/f, λ reused on the extended grid (2.1.3 route) | 0.52 | yes |
| C07, min CV with λ selected on the extended grid | 1.80 | yes |
| C19 (10 Ω at 1 µs, faster than the band), `extend_on_edge_peak`, λ = 1e-3 | 0 | yes |
| C19, `extend_on_edge_peak`, λ = 1e-5 | 1.41 | yes |

The target time and area of C07 are recovered in all extended rows; R∞ is
not. A λ selected on the deficient grid is too large for the extended one
(0.52 Ω against 1.80 Ω), which is why `select_lambda_cv` can now select λ
on the extended grid (section 6.3).

### 13.6 Check peaks against the −Z″ apex

A Debye element with time τ has its −Z″ apex at f = 1/(2πτ), and for a
symmetric distributed arc the apex sits at its centre. `diagnostics.apex_hz`
gives the −Z″ maxima of the data, which need no model. A DRT peak should lie
near 1/(2π·apex) when the arc is well separated. A peak far from every apex,
or an apex at the edge of the data (`apex_at_edge`), means the peak position
is set by the grid or the penalty rather than by the data. Overlapping arcs
shift the apices, so this check is qualitative, but it reliably exposes
pinning.

### 13.7 Diffusion and blocking tails

The DRT model contains resistive-capacitive relaxations only. A semi-infinite
Warburg element (−Z″ rising with slope ½, phase toward −45°) or a blocking
electrode (phase toward −90°) is not a finite DRT. Fitted without care, such a
tail pulls γ mass onto the slowest nodes, and with unweighted least squares its
large impedance dominates the residual, so that small fast arcs can be
smoothed away or shifted. `DRTtools:OpenLowFrequencyTail` warns when the tail
is still open at f_min: the least-squares slope of −Z″ against ln(1/f) over
the lowest decade (at least 5 points) is positive and above 3 standard
errors, so that noise on a closed arc does not trigger it, or the phase is
below −40° at f_min. Options:

- **Truncate** the spectrum at the −Z″ minimum (valley) before the tail, fit
  the remaining arcs, and refit the full spectrum once as a check that the
  fast peaks do not depend on the cut. State the cut in any report.
- **Use relative weighting** (`weights = 'relative'`), so that each frequency
  counts by its relative error and the tail no longer dominates. The fit
  and the λ it needs do not depend on the unit of Z (section 7).
- Do not interpret a large peak at the slow end of the grid, or γ rising into
  the slow edge, as a process: it is the tail.
- Do not extend the grid on the slow side to fit the tail. The grid check
  does not extend that side when `open_tail` is set (section 13.3), so it
  does not report the tail as missing support. A peak pinned at the slow
  end still raises `DRTtools:GridEdgePeak` and sets `suggested_grid`, as in
  2.1.3.

DRTtools 2.1.6 has no Warburg or series-capacitance term; fit such
elements with an equivalent-circuit model where they matter.

### 13.8 What an extended grid does not establish

An extended grid lets the data place a process that the default grid could
not reach. It does not create information that the data lack, and a flagged
check that disappears on the extended grid does not certify the peaks
there. The boundary study (`native_2.1.4.csv`) shows four limits:

- **A weak peak beside a strong one is a matter of λ, not of the grid.** C02
  (0.1 Ω at 100 µs, well inside the grid, beside 10 Ω) is drawn at 0.53 of
  its time at λ = 1e-3 on every grid, with 0.060 Ω of its 0.1 Ω; at
  λ = 1e-5 and under CV it is recovered (0.82 to 0.84) on every grid. The
  grid check is `ok` and its peak `stable`: smoothing bias is not a grid
  defect, and the check does not detect it. C11 (0.01 Ω at 2.5 µs beside
  10 Ω) is not even flagged: the extension improves the fit by less than 10
  noise variances (4.4 at λ = 1e-3, 6.8 at 1e-5), so `GridSupport` stays
  silent and `extend_on_edge_peak` does not refit. Its check table shows
  one `new` row with `at_new_end`. On the 1.5-decade extension its mass
  appears at 0.13 times the true time, at the new grid end.
- **Noise.** C14 (0.1 Ω beside 10 Ω, noise 0.02 Ω, signal-to-noise about
  2.5 at the target's apex) is flagged in every workflow, but no workflow
  recovers it: every extended fit has several maxima in the catchment
  (`multiple`), the most prominent at 0.07 to 0.17 times the true time.
- **Peaks at the new grid end.** A peak within min(2·FWHM, a quarter of the
  span) of an end that the extension added (`at_new_end` in the peak table,
  "N peak(s) at the new grid end" in the status line and in the
  `GridSupport` message) is not located: the data say only that some
  resistance lies beyond the old end. Its time moves with the end.
- **R∞.** On an extended grid R∞ trades against fast γ (section 13.5): the
  sum R∞ + `extrapolated_area(1)` is determined, R∞ alone is not. C07 and
  C19 recover their target time while R∞ is 0 to 1.8 Ω for a truth of 2 Ω.

Processes outside the measured band (C19 faster than f_max, C20 slower than
f_min) are warned about (C19 by the grid check, C20 by its pinned peak and
open tail), and an extended grid may place them, but their time is an
extrapolation: C20 is recovered or displaced depending on λ and grid (0.63
to 1.95 times its time on extended grids).

---

## 14. Warnings and errors

All identifiers start with `DRTtools:`. Warnings never stop a run.

| Identifier | Type | Cause |
|---|---|---|
| `UnknownOption` | error | an option field the function does not know |
| `InvalidOptions` | error | options that are not a scalar struct (or `[]`), a `max_iterations` of `fit_gaussian_peaks` that is not a positive integer, or an `impedance_unit` of `drttools_plot` or `drt_display` (or a `result.import_info.impedance_unit` of `drttools_plot`) that is not the ohm or the ohm times an area (since 2.1.6, section 3.9) |
| `MissingToolbox` | error | `setup_drttools`, `fit_bht` and `fit_gaussian_peaks` (`check_optimization_toolbox`): the Optimization Toolbox is not licensed, or `optimoptions`, `fminunc` or `fmincon` is not found; the message says which, names the missing functions and the functions that need no toolbox (Requirements at the top) |
| `OldMatlab` | warning | `setup_drttools`: MATLAB older than R2026a |
| `FileNotFound`, `NoNumericData`, `MalformedTextInput`, `MissingMatFields`, `MalformedMatFile`, `InvalidImpedanceColumns` | error | the file cannot be read as a spectrum |
| `ImpedanceUnitMismatch` | error | the Z′ and Z″ column names give different impedance units, e.g. `Zreal (mOhm), Zimag (Ohm)`; the message gives the factor between them and which column to multiply by it. In a DRTtools export also: a column unit other than that of the `# impedance_unit:` line, a source line of another area, or two different unit lines (section 2.2) |
| `UnsupportedImpedanceUnit` | error | a Z′ or Z″ column name gives a unit that is not one of impedance, e.g. `Zimag (V)`, or the `# impedance_unit:` line of a DRTtools export is not one (section 2.2) |
| `AmbiguousColumns` | error | the column names contradict the first three columns, or name a kind twice (section 2.2) |
| `UnsupportedFrequencyUnit` | error | the frequency column of the column-name row is in a unit other than Hz and rad/s, e.g. `freq (kHz)` (section 2.2) |
| `NotASpectrum` | error | a DRTtools export whose table is not a spectrum, e.g. an `export_drt` file, or a DRT table such as the pyDRTtools DRT export (columns `L,R,tau,gamma`) (section 2.2) |
| `InvalidFrequencyUnit`, `InvalidImaginaryConvention`, `ImportConventionConflict` | error | bad or contradicting unit and sign options |
| `InvalidEISData`, `DuplicateFrequency`, `TooFewPoints` | error | data checks; `DuplicateFrequency` lists at most 10 rows, and says so when all points share one frequency (section 2.3) |
| `InvalidTauGridPolicy` | error | bad grid policy or range, a `tau_extension` outside 0 to 5 decades or with `'custom_range'`, or a `tau_grid` that is neither nodes, text nor a policy struct |
| `GridEdgePeak` | warning | a γ peak of at least 5 % prominence near the grid edge (sections 4.3, 13.3); in `fit_bht`, a peak at the same end in both parts where the arc is open |
| `GridSupport` | warning | the grid-support check is flagged: refitted on the nodes extended past the data, the fit lowers its weighted residual by more than 10 noise variances and 1 % (5 % without a noise scale) or moves R∞ by more than 3 posterior standard deviations. The message names the side, the R∞ change (not for `'Im Data'`) and the residual ratio, the number of peaks at the new grid end, and the remedies `tau_extension` and `suggested_grid` (section 13.3). In `fit_bht`, the check of a `fit_drt` fit of the same data on the BHT grid (section 9.1) |
| `RinfTradeOff` | warning | R∞ is fitted, the fit has γ faster than the window, and R∞ either sits on its bound 0 (R∞ ≤ 1e-6 of R∞ + ∫γ) or that γ area is at least 25 % of R∞ plus that area: the data fix their sum, which the message gives, not the split (section 13.5) |
| `GridCheckFailed` | warning | the refit of the grid-support check (or the `fit_drt` proxy of `fit_bht`) failed numerically; the fit stands and its grid is not checked (`grid_check.failed`, section 13.3) |
| `SelectionGridSupport` | warning | `select_lambda_cv`: the base fit has a pinned peak or a flagged grid check and the search ran on the requested grid; names the side(s), the base λ and the remedy `extend_on_edge_peak = true` in `fit_opts` (section 6.3) |
| `InvalidGridCheckOptions` | error | `check_tau_grid`: a first argument that is not a `fit_drt` result, or an invalid `tau_extension` or `return_fit` |
| `PositiveImaginaryColumn` | warning | `read_eis_file`: more than half of the non-zero imaginary values are positive after the convention is applied, e.g. a file without a header that stores −Z″; `info.mostly_positive_imaginary` is true and the data are returned all the same; the GUI says it in the status line instead (sections 1.1, 2.2) |
| `OpenLowFrequencyTail` | warning | diffusion- or blocking-like tail: −Z″ rising towards f_min by more than 3 standard errors of its slope over the lowest decade, or phase below −40° at f_min (section 13.7) |
| `InvalidFitOptions`, `InvalidWeights`, `UnexpectedRBF`, `UnexpectedShapeControl`, `InvalidEpsilon`, `InvalidEpsilonGrid`, `InvalidSecondOrderPenalty` | error | fit options and building-block arguments, a complex value or a non-text `rbf_type` or `shape_control` included; the message names the option |
| `FitSolverFailed` | error | `lsqnonneg` failed (iteration limit) |
| `FitNotIdentifiable`, `NoiseScaleUndefined` | warning | λ = 0 or too few degrees of freedom (section 7) |
| `InvalidSelectionOptions`, `InvalidSamplingOptions`, `InvalidBHTOptions` | error | options of `select_lambda_cv`, `sample_drt_posterior`, `fit_bht`, a `progress_fn` that is not a function handle and a `fit` that is not a `fit_drt` result included; `fit_bht` checks every option before it fits and names the option and the value (section 3.5); a `penalty_type` other than 1st or 2nd order has its own message (section 9.1) |
| `SelectionAtGridBoundary` | warning | chosen ρ at the end of `rho_grid` |
| `SelectionFallback` | warning | the minimum-mean choice was the first ρ of `rho_grid`; the larger one-SE choice is used (section 6.3) |
| `SelectionFailed` | error | every CV candidate failed numerically |
| `UncertaintyUnavailable` | error | Bayesian sampling of a fit without a posterior |
| `LowEffectiveTailSupport` | warning | fewer than 10 effective draws per band tail |
| `HMCReflectionLimit` | warning | an HMC trajectory hit the reflection cap |
| `HMCChainStuck` | error | a chain stalled, HMC repeatedly hit its reflection cap (more than half of the first 100 trajectories), or rejection produced no draws within the proposal limit (section 8.2) |
| `RejectionEnvelopeUnavailable` | error | forced rejection sampling could not construct its proposal (section 8.2) |
| `HMCNotConverged` | warning | largest split R̂ across the sampling chains exceeds 1.05 (section 8.2) |
| `RejectionNumericalFailure` | error | a rejection proposal or draw exceeded the floating-point range |
| `HMCInfeasibleDraw` | error | a draw outside the constraints beyond round-off |
| `BHTNotConverged`, `BHTHyperparameterBoundary` | warning | BHT optimizer: no convergence, or σ_n or σ_β at a bound or σ_λ at the lower one (σ_λ at the upper limit sets `sigma_lambda_at_limit` instead, section 9.1) |
| `BHTInductiveDataWithoutL` | warning | `fit_bht` with `inductance = false` on an inductive tail: the highest-frequency points (at least two) have Z″ > 0, the largest above 3 σ_n of the imaginary fit (section 9.1) |
| `BHTFitFailed` | error | no BHT start reached a finite likelihood, or a posterior that neither the Cholesky nor the QR factorization can compute (since 2.1.5 a precision that is singular to working precision, as on noise-free data, is computed by QR, section 9.1) |
| `BHTNoSignal` | error | `fit_bht`: the real or imaginary part is identically zero after removing R∞ (and L), as Z″ of a pure resistor or Z′ of a pure inductor, so the BHT has nothing to fit; the message names the part (since 2.1.6; 2.1.5 raised `BHTFitFailed`, section 9.1) |
| `NoPositivePeakResidual` | error, warning | peak fit: an error if γ has no positive value, so that not even the first peak can start; a warning if no residual is positive after a later peak, and fewer peaks are returned (section 10) |
| `PeakFitNotConverged` | warning | peak fit |
| `InvalidPeakCount`, `InvalidPeakFitData` | error | peak count above `max_gaussian_peak_count`, or bad input |
| `InvalidExportResult`, `InvalidExportMode`, `InvalidDRTType`, `ExportFailed` | error | export; `ExportFailed` also for a file name that is not text, a folder or a write-protected file as target (section 12); `InvalidDRTType` also for τ and γ of different lengths in `drt_display` |
| `InvalidExportOptions` | error | export: an `import_info`, `selection` or `posterior` that lacks a field the export reads; the message names the struct and the fields (section 12) |
| `InvalidDRTCoefficients` | error | `map_array_to_gamma`: coefficients that are not finite and real, or a `tau_eval`, `tau_basis` or `epsilon` that is not real, finite and positive |
| `NoResult` | error | `drttools_plot` view that needs a result |
| `InvalidPlotData` | error | `drttools_plot`: `freq` and `Z` of different lengths, or a fit or BHT result of other data (section 3.9) |
| `OperationCancelled` | error | `progress_fn` returned true |

---

## 15. Reproducing legacy and 2.0.10 results

| To reproduce | Set |
|---|---|
| the legacy grid | the default, `tau_grid = 'reciprocal_frequency'` (GUI: τ = 1/f (legacy)) |
| the 2.0.10 default grid | an explicit grid: `make_tau_grid(freq, 'characteristic_time')` continued by one decade on each side in whole steps of its mean log spacing |
| a legacy λ with C4 / C6 Matérn | multiply it by 9 / 225 (the legacy penalties lacked the normalization of φ) |
| a legacy λ with piecewise linear, 1st order | divide it by the ln-spacing h of the uniform legacy grid |
| the legacy DRTtools BHT prior | `legacy_prior = true` |
| the BHT of pyDRTtools up to 2.3 (`legacy_prior=True` of pyDRTtools) | `legacy_prior = true`, `inductance = true` and `published_noise_assignment = true` together |
| the published BHT residual bands (legacy, 2.0.10) | `published_noise_assignment = true` |
| a BHT of 2.0.10 to 2.1.1 with the default options (or a GUI BHT with "Fitting w/o Inductance") | `inductance = false` |
| the 2.0.10 CV folds | `folds = 'blocked'`, and `fallback_on_boundary = false` for the 2.0.10 choice of `'minimum_mean'` |

The legacy Bayesian bands (conditional on L and R∞, coefficient quantiles)
and the legacy σ estimate are not reproduced: they were wrong.

On an ill-conditioned spectrum the 2.0.10 solver could stop short of the
minimum; 2.1.1 and later reach it (section 3.1). On `LIB_data` the coefficients
therefore differ from 2.0.10 by up to 1e-3 relative, always with a lower
objective, and the cross-validation scores by up to 1 %; the chosen λ is the
same.

---

## 16. DRTtools and pyDRTtools

pyDRTtools is the Python program for the same analysis. This section lists
what the two tools share and where they differ by design. Option names are
those of DRTtools, with the pyDRTtools name in parentheses where it differs.
The numbers are for `data_1.csv` of the pyDRTtools tutorial, Gaussian basis,
FWHM coefficient 0.5, τ = 1/f and λ = 1e-3 unless stated otherwise.

### 16.1 What is the same

- The model, the bases (Gaussian, C0, C2, C4 and C6 Matérn, inverse
  quadratic, piecewise linear), the 0th-, 1st- and 2nd-order L2 penalties,
  the FWHM shape control (`coeff_value`; `coeff`) and the three τ grids
  (τ = 1/f, τ = 1/(2πf), custom range).
- Custom range: at least 1 point per decade and at most 2000 nodes in both
  tools.
- The fit. With the same settings the two tools return the same result:

  | Basis, penalty, inductance | R∞ DRTtools / Ω | R∞ pyDRTtools / Ω |
  |---|---|---|
  | Gaussian, 0th, without L | 0.1113779918 | 0.1113779918 |
  | Gaussian, 1st, without L | 0.1113760435 | 0.1113760435 |
  | Gaussian, 2nd, without L | 0.1113754359 | 0.1113754359 |
  | Gaussian, 1st, with L (L = 6.3574e-7 H in both) | 0.1105044695 | 0.1105044695 |
  | C2 Matérn, 1st, without L | 0.1113764122 | 0.1113764122 |
  | Inverse quadratic, 1st, without L | 0.1109998939 | 0.1109998939 |
  | Piecewise linear, 1st, without L | 0.1113765029 | 0.1113765029 |

  R∞ agrees to 1e-9 Ω or better in all seven cases.
- The noise estimate, to the digits shown: 5.71e-4 Ω without inductance
  and 1.16e-4 Ω with it, in both.
- The settings of the two windows at start-up: Gaussian, FWHM coefficient
  0.5, 1st-order penalty, manual λ = 1e-3 (pyDRTtools: `custom`), fit without
  inductance, 99 % credible band.
- The peak fit at its default ("Combined fit" in pyDRTtools): the first
  peak starts on the largest maximum of the DRT and each further one where
  the positive residual is largest; the peaks are refitted together; at
  most min(10, floor(N_freq/3)) peaks.
- The edge-peak warning: a maximum with a prominence of at least 5 % of
  max γ within 2·FWHM of the basis of a grid end, at most a quarter of the
  grid span in ln τ (sections 4.3, 13.3).
- The BHT hyperparameter search: both tools report a σ_λ that the data do
  not bound from above at the upper limit of the search, under the name
  `sigma_lambda_at_limit` (section 9.1).
- Option values: each tool accepts the other's spelling (`'Piecewise
  linear'` and `'PWL'`, `'1st-order L2'` and `'1st order'`,
  `'reciprocal_frequency'` and `'1/f'`, section 4.2), and both accept the
  entries of the Derivative Order menu, `'0th-order'`, `'1st-order'` and
  `'2nd-order'`.
- A mostly positive imaginary column: both tools import it and warn that
  most imaginary values are positive (DRTtools:
  `DRTtools:PositiveImaginaryColumn` and the status line, sections 1.1 and
  2.2).
- The axis of the EIS scores reads "Score / %" in both.

### 16.2 What differs by design

| Topic | DRTtools | pyDRTtools |
|---|---|---|
| Option names | `lambda`, `coeff_value`, `inductance` (`true`/`false` or 1/0; 2 is refused, since `induct_used = 2` discards inductive data: use `discard_inductive_rows`), `penalty_type`, `tau_grid` | `reg_param`, `coeff`, `induct_used` (0, 1, 2), `der_used`, `tau_mode` and `tau_grid` |
| API defaults | `inductance = false` (`true` for `fit_bht`), `lambda = 1e-3` | `induct_used = 1` (0 for the BHT), `cv_type = "mGCV"`; `reg_param = 1e-3` is used only with `cv_type = "custom"` |
| Choosing λ | Manual, Automatic: min CV, Automatic: one-SE CV; 5 interleaved folds over ρ = λ/λ_ref from 1e-4 to 1e2 (section 6.3) | `custom`, `GCV`, `mGCV`, `rGCV`, `LC`, `re-im`, `kf`, `blocked-kf-1se`, over λ from 1e-8 to 1e2 |
| Nearest pairs | Automatic: min CV (`rule = 'minimum_mean'`) | `kf`: also 5 interleaved folds, on a λ grid refined around the minimum |
| | Automatic: one-SE CV (`rule = 'one_standard_error'`): interleaved folds, threshold std/√K | `blocked-kf-1se`: contiguous frequency blocks with guard gaps, averaged over 10 layouts, at least 40 frequencies. Not the same rule: on `data_1.csv` at 1st order DRTtools gives λ = 1.1e-2 without L and 3.5e-5 with L, pyDRTtools 2.5e-3 and 1.6e-4 |
| A choice at the lower end of the search | a min CV choice is replaced by the one-SE choice when that is larger (`fallback_on_boundary = 'auto'`) | a `GCV`, `mGCV`, `rGCV` or `kf` choice is replaced by the `blocked-kf-1se` choice when that is larger (`fallback_on_boundary = "auto"`) |
| Penalty order under automatic selection | chosen together with λ among the 1st and 2nd orders the basis allows; both controls are locked | never changed by a selector |
| Bayesian sampling | four chains (since 2.1.3), 20000 draws in all by default, half discarded, with split R̂; exact rejection sampling on sharp spectra (`sampler = 'auto'`), exact HMC with random travel time otherwise | four chains of 750 draws by default, half discarded, with R-hat |
| Credible level | 99 % in the GUI; any `interval_probability` in the API (default 0.99) | 95 % or 99 % in the GUI; any level in the API (default 0.99) |
| Hilbert transform (BHT) penalties | 1st and 2nd order (section 9.1) | 0th, 1st and 2nd order |
| BHT prior on R∞ and L | flat by default, as in pyDRTtools (same scores: s_HD 0.5833 and 0.5867 in both on a ZARC spectrum with L, 41 points). `legacy_prior = true` alone gives 0.5842 and 0.5867; the `legacy_prior=True` of pyDRTtools is `legacy_prior`, `inductance` and `published_noise_assignment` all true (s_HD 0.7034 and 0.6203, L = 6.475e-6 H in both) | `legacy_prior=True` restores the BHT of pyDRTtools up to 2.3: the published prior, L fitted and the published noise assignment |
| Range of the plotted and exported DRT | the basis range plus x_pad/ε, the distance at which the outermost basis function has decayed, at most 3 decades per side (section 5; Gaussian on `data_1.csv`: 6.6e-4 to 303 s) | the same, but never less than half a decade per side (3.2e-4 to 632 s) |
| Peak fit | the peaks are refitted together after each added peak (section 10) | "Combined fit" (default) refits them together once all are placed, and seeds each further peak on the largest local maximum of the residual; "Separate peaks" fits each on its own and can take the maxima of the DRT in order of frequency |
| Inductive data | "Discard Inductive Data" in the GUI, `discard_inductive_rows` in the API (the run of Z″ > 0 at the high-frequency end) | "Discard Inductive Data" in the GUI, `induct_used = 2` in the API (the run of Z″ ≥ 0) |
| Weights | `weights`: none, `'relative'`, a scalar, or one standard deviation per frequency (section 7) | a known noise level `sigma_n`: a scalar, or a (real, imaginary) pair that weights the two parts |
| Only in DRTtools | the DRT Type menu: γ(ln τ) or g against τ, f or 1/τ (section 11) | |
| Only in DRTtools | the grid-support check (`grid_check`, `DRTtools:GridSupport`) with its peak table, and the R∞ trade-off warning (section 13.3) | |
| Only in pyDRTtools | | markers of the measured window on the DRT plot; a field for a known noise level; the GUI field "τ grid extension / decades" (DRTtools has the same `tau_extension` as a field of a grid policy since 2.1.4, section 4.2, but no GUI field); an envelope suggestion for λ; the command line and batch runs |

### 16.3 Reading a file header

- **Columns by name.** Both tools find the frequency, Z′ and Z″ columns by
  their names in the header row, in any order and among other columns
  (section 2.2); DRTtools knows the names of pyDRTtools and also those of
  its own samples and exports and `omega` and `angular_frequency`. When the
  header does not name all three, pyDRTtools refuses the file; DRTtools
  reads the first three columns, unless a recognised name contradicts that
  (`DRTtools:AmbiguousColumns`).
- **−Z″ from a minus sign.** Both tools read the imaginary column as −Z″
  when its name in the header starts with a minus sign: `-Z''`, `-Im(Z)`,
  `-Z_imag`, `-Zimag`, `-Z_im`, `-Zim`, `- Zim`, `-imag`, `minus_Z_imag`
  and `negative_Z_double_prime`, also with a unit (`-Z'' (Ohm)`) and next to
  a real part named `Z'`. pyDRTtools also takes the minus sign − (U+2212) and
  "negative" before any of its names of the imaginary column (`−Z''`,
  `negative_Z_imag`); DRTtools reads these two as signed Z″. DRTtools finds
  the keywords in any header or comment line before the data (section 2.2),
  pyDRTtools only in the names of the header row. Without a sign (`Z''`,
  `Z_imag`, `Zim`, `imag`) both read signed Z″.
- **Frequency unit.** DRTtools reads Hz and rad/s and refuses any other
  unit of the frequency column (`freq (kHz)`, `f / mHz`:
  `DRTtools:UnsupportedFrequencyUnit`), as pyDRTtools refuses what is not
  Hz. DRTtools takes the unit from the frequency column of the header row
  (`f / Hz`, `omega`, `angular frequency (rad/s)`) and from "Hz", "hertz",
  "rad/s" and "angular frequency" in comment lines, and converts rad/s to
  Hz; the units of the impedance columns (`Z' / Omega`) do not count for
  the frequency (section 2.2). The impedance units follow the same rules in
  both since 2.1.3: a prefixed unit is converted to ohm (an area is kept),
  and different units or a unit that is not one of impedance are refused. pyDRTtools reads Hz only: a frequency column named omega
  or in rad/s is refused with a message.
- **An explicit −Z″ against a plain "Z''" header.** DRTtools takes `Z''` as
  naming signed Z″ and refuses `imaginary_convention =
  'negative_Z_double_prime'` (in the GUI: Imaginary Column "-Z'' (positive
  Nyquist convention)") with `DRTtools:ImportConventionConflict`; pyDRTtools
  applies `imaginary="-Zpp"` whatever the column is named. Against a −Z″
  header both refuse the signed choice, and with `Z_imag`, `Zim` or `imag`
  both apply either choice.
- **MAT files.** Only DRTtools reads `.mat` files (section 2.2); pyDRTtools
  reads `.csv` and `.txt`.
- **Files exchanged between the two programs.** Use the three-column
  exchange file, a header row that names the frequency with its unit, Z′
  and the signed Z″ with the impedance unit, then one row per frequency:

      freq (Hz), Zreal (Ohm cm^2), Zimag (Ohm cm^2)

  (or `(Ohm)`, `(mOhm)`, …). The verification report of 28 November 2026
  read such files in both programs with every value and the unit intact
  (DRTtools 2.1.3 and pyDRTtools 2.4.3, 16 readbacks), and DRTtools reads it
  with `info.impedance_unit` Ω cm² (`tests/fixtures/verification_report/`).
  The native fitted exports of each program are not an exchange format:
  - DRTtools reads the native pyDRTtools fitted export (`freq, mu_Z_re,
    mu_Z_im, Z_re_res, Z_im_res` after key-value lines) by its column
    names, in Ω. pyDRTtools keeps the impedance unit of that export in the
    companion file `<name>.metadata.json` (`"impedance_unit"`), not in the
    CSV, and DRTtools does not read the companion file: an export of data
    in Ω cm² reads with `info.impedance_unit` Ω, although the values are in
    Ω cm². The values are right; only the unit label is lost. DRTtools
    reads the one file it is given: a companion file is a second source of
    truth that can describe another export (the report shows a pyDRTtools
    overwrite that left the CSV and its JSON describing different fits).
    Write the exchange file from pyDRTtools instead.
  - pyDRTtools 2.4.3 refuses the fitted exports of DRTtools (report, page
    4).
  - The DRT export of pyDRTtools (key-value lines, then `L,R,tau,gamma`) is
    not a spectrum; DRTtools refuses it with `DRTtools:NotASpectrum`
    (section 2.2), as it refuses its own `export_drt` files.

---

## 17. Limitations

- γ ≥ 0 is enforced through nonnegative coefficients on nonnegative basis
  functions; negative DRTs (inductive loops) cannot be represented.
- The credible bands use a plug-in σ_noise and a fixed λ; they do not include
  the uncertainty of the hyperparameters or of the model. R̂ and ESS come
  from four chains by default; R̂ near 1 is necessary for convergence, not
  proof of it.
- Rejection efficiency depends on the fitted posterior. If the pilot selects
  HMC, sampling time can still depend strongly on the reflection count (section 8.2).
  On a grid extended past the data at a small λ, neither sampler may work
  (C10, C12 and C13 of the boundary study at λ = 1e-3: HMC for minutes, R̂
  above 1.05); a larger λ helps.
- The BHT scores are diagnostics under the DRT model with Gaussian noise, not
  pass/fail tests.
- Automatic selection searches λ (and the penalty order) only, on a finite ρ
  grid; the basis and shape are your choice. The grid is checked once,
  at `fit_opts.lambda`, before the search (section 6.3).
- The default grid is still τ = 1/f, which cannot place a process between
  1/(2πf_max) and 1/f_max. The grid-support check warns about it; it does
  not change the grid. It detects a process by the improvement of the fit,
  so a process too weak to improve it beyond the noise is not flagged
  (C11 of the boundary study, 0.01 Ω beside 10 Ω, section 13.8), and its
  thresholds were calibrated at fixed λ (1e-3 and 1e-5) on synthetic RC
  spectra.
- An extended grid locates a process only when the data constrain it. Mass
  at a new grid end, weak peaks beside strong ones, and R∞ on an extended
  grid remain undetermined (section 13.8).
- No Warburg or series-capacitance terms (section 13.7).
- The GUI is GUIDE-based; `DRTtools.fig` is the legacy binary layout, restyled
  at startup.
