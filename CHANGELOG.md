# Changelog

All notable user-visible changes, newest first.

## [2.1.6] - 2026-12-02

Answers the assessment of DRTtools 2.1.5 of 1 December 2026, as triaged
after its claims were reproduced: items A1 to A5, A7, A9(a)(b), B2, B4 and
B5, and the tests and release steps of C4. It fixes a BHT that stopped with
a misleading message on a part that is identically zero (Z″ of a pure
resistor), a `GridCheckFailed` warning lost with `extend_on_edge_peak`,
base-fit warnings that `select_lambda_cv` left in `lastwarn`, a suggested
grid that could have 2001 nodes, a withdrawn limit in the user guide, and
GUI status lines that hid sampling and peak warnings or dropped the
λ selection behind a Bayesian Start. Bayesian export headers now record the
sampler, plots and the GUI can show an area-specific impedance unit, the
rejection sampler no longer draws a burn-in it then discards, and a
workflow tutorial and tests are added. A8(3), refusing pyDRTtools Bayesian
and BHT DRT tables, stays open: the column names pyDRTtools 2.4.3 writes
could not be verified from public code. A6, B1, B3, C1 to C3 and A8(1)(2)
are deferred to 2.2.

What changes for users: the new error `DRTtools:BHTNoSignal` replaces
`DRTtools:BHTFitFailed` for a BHT part that is identically zero; Bayesian
export headers end with four new keys (`sampler`,
`proposal_acceptance_rate`, `acceptance_rate`, `capped_transitions`)
before `warnings`; the GUI status line names the sampler, shows every
sampling and peak note, and answers Peak Fit after a Bayesian or BHT
result; after an area-specific import the axis labels, the DRT-type menu
and the R∞ notes show that unit, and the import notice is reworded; and
**seeded rejection results differ from 2.1.5 for the same seed** (HMC
results and the choice of `sampler = 'auto'` do not). Inputs that failed
in 2.1.5 (a zero BHT part, a suggested grid over 2000 nodes) now give an
error that names the cause or a grid that builds. The golden files, the
test tolerances and the export column names are unchanged. New options:
`impedance_unit` of `drttools_plot` and `drt_display`; no new public
function. Work on 2.1.6 starts from 2.1.5 (git tag `v2.1.5`).

### Fixed

- `fit_bht` on a part that is identically zero after removing R∞ (and L),
  such as Z″ of a pure resistor `Z = 10 + 0i` or Z′ of a pure inductor,
  stopped with `DRTtools:BHTFitFailed` ("No BHT imaginary start reached a
  finite marginal likelihood"). It now raises the new error
  `DRTtools:BHTNoSignal`, which names the part and gives an example that
  fits it. A pure R + iωL and data
  with any noise run as before.
- `fit_drt(..., 'extend_on_edge_peak', true)` raised no
  `DRTtools:GridCheckFailed` when the grid check failed numerically and
  nothing was refitted (`grid_check.failed` was set and the export header
  said `failed`). The warning is now raised, as without the option.
- `select_lambda_cv` left the silenced warnings of its base fits (for
  example `FitNotIdentifiable` at λ = 0) in `lastwarn`, where the GUI could
  show them as a warning of the run. `lastwarn` is now restored. The
  `SelectionGridSupport` message names `sel.grid_diagnostics.suggested_grid`.
- The suggested grid (`diagnostics.suggested_grid`) of a narrow, dense
  explicit τ grid could have 2001 nodes after its ends were rounded to 4
  significant digits, and `make_tau_grid` refused it. The density is now
  lowered on the rounded range in that case; every suggested grid that
  2.1.5 could build is unchanged.
- User guide, section 14: the `HMCChainStuck` row no longer gives the
  withdrawn "more than 10 when `sampler = 'auto'` chose HMC" limit.
- GUI: the status line of a Bayesian run showed only the last warning, so
  `LowEffectiveTailSupport` hid `HMCNotConverged` and `HMCReflectionLimit`;
  in a peak fit `NoPositivePeakResidual` hid `PeakFitNotConverged`. The
  notes are now read from the posterior and the peak report, under the
  conditions of the export header, and all of them are shown.
- GUI: a Bayesian Start at the λ of the last automatic simple run (same
  settings and data) exported no `selection_*`, `rho` or `folds` lines.
  The result now keeps that selection, and the header has its lines and
  its selection warnings.

### Added

- Bayesian exports: the header records the sampler, with the new keys
  `sampler`, `proposal_acceptance_rate` (`not applicable (HMC)` for HMC),
  `acceptance_rate` and `capped_transitions`, after the 2.1.5 posterior
  keys. Fit and BHT headers are unchanged.
- GUI: the Bayesian status line names the sampler ("HMC sampler", or
  "rejection sampler, acceptance X%").
- GUI: Peak Fit after a Bayesian or BHT result says in the status line that
  the peak fit applies to a simple DRT fit (it did nothing before).
- `drttools_plot` and `drt_display` take the option `impedance_unit`
  (`drttools_plot(result, ax, view, drt_type, opts)` or
  `drttools_plot(result, ax, view, opts)`; `drt_display(tau, gamma, type,
  opts)`): an area-specific unit such as `'Ω cm²'` replaces Ω in the axis
  labels. `drttools_plot` takes it from `result.import_info.impedance_unit`
  when the option is not given. Without a unit the labels are those of
  2.1.5; the values never change.
- `examples/workflow_tutorial.m`: a scripted workflow on the measured
  `LIB_data.txt` (shared settings, λ selection with the requested and
  applied rule, grid check and `tau_extension`, λ in the plot titles,
  Gaussian peaks, a short Bayesian run with `progress_fn`). `test_docs`
  runs it. `examples/quickstart.m` is unchanged.
- Tests: an HMC test that fails when the interior starts or the random
  travel time of `sample_drt_posterior` are undone (`test_bayesian`), and
  the 152-point RC spectrum from 20 Hz to 5 MHz with and without L on both
  named τ grids (`test_fit_drt`).

### Changed

- Version 2.1.6 in `VERSION`, `CITATION.cff`, `Contents.m`, the README, the
  user guide and the LaTeX manual; the manual is rebuilt as
  `docs/DRTtools_2.1.6_User_Manual.pdf`.
- `write_atomic` opens the file with an explicit `'UTF-8'` encoding, the
  default on R2026a+ (no change in the files written).
- GUI: after importing area-specific data (Ω cm², …) the axis labels, the
  densities of the DRT-type menu and the R∞ notes of the status line
  ("R_inf A -> B Ω cm² if extended", "sum X Ω cm²") show that unit instead
  of ohm. The import notice "Results are in Ω cm², although the axes say
  ohm." now reads "Impedance in Ω cm² (export columns keep the names
  _ohm)." Data in ohm look as in 2.1.5. Export column names are unchanged:
  under `# impedance_unit: Ω cm²` the `_ohm` columns are in Ω cm² and
  `L_henry` in H cm², as before.
- `read_eis_file` help: the GUI, and `drttools_plot` when it is given the
  unit, label impedances in `INFO.impedance_unit`; the help said that plots
  label impedances ohm.
- `sample_drt_posterior`: the rejection sampler draws only the retained
  draws (`total_draws − burn_in`, split over the chains) instead of drawing
  and discarding the burn-in; its draws are independent from the first
  one. `total_draws`, `burn_in`, `draws_used`, `acceptance_rate` and
  `proposal_acceptance_rate` keep their meaning, and the progress still
  runs to `total_draws`. Seeded rejection results differ from 2.1.5 (as
  2.1.5 differed from 2.1.4); HMC results, and the sampler that
  `sampler = 'auto'` chooses, are unchanged. With the default
  20000 draws, the median of three runs of `sample_drt_posterior` went
  from 12.1 s to 8.6 s on Boundary-20 C09 (suggested grid, λ = 1e-3) and
  from 4.5 s to 4.0 s on C17 (λ of minimum-mean CV); the pilots, the bands
  and the diagnostics take the rest.

## [2.1.5] - 2026-11-30

Answers the verification report of DRTtools 2.1.3 and pyDRTtools 2.4.3 (28
November 2026). Four of its findings concern DRTtools: a fitted export of
area-specific data read back in Ω instead of Ω cm², the message for
impedance columns in different units suggested a remedy that leaves Z′ 1000
times too large, `setup_drttools` passed on an installation where the
Optimization Toolbox was licensed but its functions were missing (the BHT
and the peak fit then stopped with `MATLAB:UndefinedFunction`), and a
pyDRTtools DRT table was read as a spectrum of 415 points at one
frequency. It also fixes the GUI and export-header points left open by the
review of 2.1.4: status notes and extension records that could be wrong or
change between identical runs, and three header lines (`grid_check`,
`lambda_reselected` of a BHT, `warnings`) that did not say what happened;
and its numerical points: a BHT that stopped on noise-free data, a grid
check without a fallback, a default fit slowed 2.2 to 2.5 times by the
check (now 1.4 to 1.6 for the first fit of a spectrum), and Bayesian runs
that took minutes without converging where the rejection sampler would
have drawn in seconds (the default sampler now finds it with a second
pilot). In an automatic mode the Bayesian rerun of "τ grid: extend &
refit" now selects λ on the new grid before it samples, and
`check_tau_grid` no longer stops with an index error when one of its two
fits has no peak. An independent audit of 1 December 2026 found two
defects in the first version of these changes (an early stop of the
default sampler that ended runs that converge, and a DRT-table rule that
refused some real spectra); both are corrected here, with the statements
that described them.

The import, the messages, the start-up check, the unit metadata, the GUI
status notes and the header values named below change. **Every value that
2.1.4 and 2.1.5 both compute with the same sampler is the same, bit for
bit**: fits, selections, BHT scores, HMC and rejection draws, exported
values (checked by the audit on the shipped samples, the Boundary-20
spectra and the verification fixtures). The differences: the default
sampler (`sampler = 'auto'`) now uses rejection where its second pilot
finds it affordable and 2.1.4 used HMC, so those posterior draws differ
(see Numerics); the λ, and so the band, of a Bayesian "extend & refit" in
an automatic mode; C20's BHT, an error in 2.1.4; and a pyDRTtools DRT
table, which 2.1.4 read as a spectrum. The golden files and the export
column names are unchanged. New function `check_optimization_toolbox`;
`fit_gaussian_peaks` has a third output and `export_drt` the option
`peak_report`. 2.1.5 is also a cleaned copy of 2.1.4 (see Changed).

### Fixed

GUI and export header (open points of the 2.1.4 review):

- **A Bayesian run after an automatic "extend & refit" was labelled
  "lambda not reselected"**, in the status line and as
  `lambda_reselected: 0` in the export header, although it fits at the λ
  selected on the extended grid. The GUI now keeps the settings under which
  λ was last selected; a Bayesian run whose λ, penalty order, settings, grid
  and data are those of that selection is recorded as reselected. A λ
  changed by hand, or other data, is not.
- **The same automatic run pressed twice could give different status notes
  and a different `warnings` header line**, with the same fit. The grid of
  the λ search was checked at the λ field, which shows the previous
  selection after an automatic run. It is now checked at λ = 1e-3, the
  `fit_drt` default at which the check was calibrated; the selected λ does
  not depend on it.
- **"The grid of the lambda search lacks support" named no side, no remedy
  and offered no button.** It now names the side of the pinned peaks and
  the flagged check of the search's base fit, and the
  **τ grid: extend & refit** button appears with that fit's suggested grid.
- **A BHT convergence warning was dropped from the status line when the
  grid check was also flagged**: the status line showed the last warning of
  the run, and the grid-check warning comes last. The BHT notes now state
  `BHTNotConverged` ("real hyperparameter search not converged") and
  `BHTHyperparameterBoundary` ("imaginary sigma_n at the search bound") from
  the exit flags and bounds that the result records.
- **The record of an extension went stale.** After extending a DRT fit, a
  BHT on the same grid was recorded with the DRT fit's pinned peaks and
  reason. The record now belongs to the kind of analysis that was extended
  (DRT or BHT); another kind on that grid is a run on a custom grid.
- **`grid_check: ok` was written when no refit was needed.** When the grid
  already reaches past the data, the check adds no node and refits nothing
  (`grid_check.needed` false); the header now says `grid_check: not needed`.
- **`warnings: none` was written although Bayesian or peak-fit warnings
  were raised.** The line now also lists `HMCReflectionLimit`,
  `HMCNotConverged` and `LowEffectiveTailSupport` (from the posterior:
  `capped_transitions`, `rhat_max`, `ess_min`), `BHTNotConverged`,
  `BHTHyperparameterBoundary` and `BHTInductiveDataWithoutL` (from the BHT
  parts) and `PeakFitNotConverged` and `NoPositivePeakResidual` (from the new
  `peak_report`, which the GUI passes), and `GridCheckFailed`. The line lists
  the warnings of the fit, the selection, the posterior and the peak fit;
  `FitNotIdentifiable` stays unlisted (the result keeps no trace of it),
  and so do the warnings of the import and of `setup_drttools`
  (`PositiveImaginaryColumn`, `OldMatlab`), which are not warnings of a
  result.
- **A Bayesian "extend & refit" in an automatic mode did not select λ
  again.** The button reruns the analysis of the shown result on the
  suggested grid; the simple and peak runs select λ and the penalty order
  there first, but the Bayesian run sampled at the λ in use, the one
  selected on the old grid, which is too large on the extended one (2.1.4,
  "λ and grid are separate decisions"). It now runs the selection of the
  simple run (same rule, the search grid checked at λ = 1e-3, the selected
  values shown in the locked controls and recorded as the last selection)
  and then samples, in one busy state with one progress row and one Cancel;
  a cancel in either part publishes nothing and leaves the λ shown as it
  was. The result records `lambda_reselected` true, keeps the selection in
  `result.selection` (so the export header has the selection lines of a
  simple run), and the status line reads "Bayesian DRT. Automatic selected:
  ... extended τ grid, lambda reselected". The Bayesian Start button itself
  still samples at the λ and order shown, as the user guide (1.3) states
  for the automatic modes; manual mode is unchanged (`DRTtools.m`,
  `bayesian_button_Callback` with the new `automatic_selection`, shared
  with `regularization_button_Callback`).
- **An extended BHT result was written with `lambda_reselected: 0`.** A BHT
  has no λ; the line reads `lambda_reselected: not applicable (BHT
  hyperparameters)`, as the `lambda` line of a BHT does.
- **The GUI screenshot of the manual and the user guide showed 2.1.3.** It
  is regenerated from the 2.1.5 window (the negative fast margin is now
  drawn in the alert colour, as since 2.1.4) by the new
  `docs/latex/figures/make_gui_figure.m`, and the caption says 2.1.5.

Numerics (open points of the 2.1.4 review):

- **`fit_bht` stopped on noise-free data with "posterior precision is
  singular"** (Boundary-20 case C20 at default options). The real part fits
  to σ_n ≈ 2e-8, and the posterior precision H = AᵀA/σ_n² + prior then has a
  condition near 1e18, which its Cholesky factorization does not survive.
  When that factorization fails, the posterior is now computed from the QR
  factorization of the stacked system [A/σ_n; prior square root], whose
  condition is the square root of that of H. C20 completes with each prior
  and penalty order; its scores are low (s_mu 0.61 and 0.44), as for a
  process past the measured band. Fits that the Cholesky factorization
  handles take the same path as before, so no BHT value changes.
- **The grid check had no fallback when its refit failed.** A numerical
  failure of the refit (`DRTtools:FitSolverFailed`, a matrix that is not
  positive definite) stopped `fit_drt` although the fit itself was fine.
  The fit now stands; `grid_check.failed` and `grid_check.failure` record
  the failure, the new warning `DRTtools:GridCheckFailed` says that the grid
  was not checked, the export header writes `grid_check: failed` (and lists
  the warning) and the GUI notes "grid check failed, grid not checked".
  Other errors of the refit are raised as before. In `fit_bht` a failed
  proxy fit or refit leaves the BHT as it is, its grid unchecked
  (`grid_check.failed` true either way; a failed proxy fit gives the new
  `check_tau_grid('failed', message)` struct, where the first version of
  this fix stored `[]`, exported `grid_check: not run` and listed no
  warning). No such failure was observed; the tests force it with a
  stand-in `lsqnonneg`.
- **The grid check made a default fit 2.2 to 2.5 times slower.** Half of a
  fit is the assembly of the forward matrices, and the refit rebuilt every
  column although it keeps all nodes of the fit. `assemble_A` now reuses the
  RBF columns of its previous call for the nodes they share (same
  frequencies, shape factor and kernel); each column is computed on its own,
  so a reused column is the one computed anew, to the bit (checked for every
  RBF kernel). The first fit of a spectrum with the check now takes 1.4 to
  1.6 times as long as one without (LIB_data: 0.49 s against 0.34 s;
  quickstart, ZARC and two Boundary-20 cases alike; measured with the
  stored columns cleared before each fit), and every fitted and checked
  value is unchanged. A repeated fit of the same data reuses all columns,
  so it is faster than in 2.1.4 with or without the check, and the check
  is then the larger part of it (4 to 25 times the fit without it, as the
  audit measured). The piecewise-linear basis is assembled as before.
- **Bayesian sampling could run for minutes without converging where the
  rejection sampler draws in seconds.** `sampler = 'auto'` (the GUI's
  sampler) chose rejection only when a pilot of 256 proposals had at least
  8 hits, and HMC otherwise. On the grid that the extend button suggests
  for C09 at λ = 1e-3 the rejection acceptance is 0.47 %, too low for that
  pilot, so 2.1.4 ran HMC, which capped 1891 of 4000 trajectories and ended
  after about 4 minutes with R-hat 1.16; explicit `sampler = 'rejection'`
  draws 20000 in about 10 s with R-hat 1.001. Likewise C17 at the λ of
  minimum-mean CV (331 s, R-hat 1.10 in 2.1.4; rejection 3.6 s, R-hat
  1.001). When the first pilot fails, `auto` now runs a second pilot of
  16384 proposals and uses rejection if the run would need at most 2e7
  proposals at the rate it finds (about a minute); otherwise it runs HMC
  exactly as 2.1.4, with the same draws. On a sample of switched fits
  (C02, C04, C05, C06, C09, C10, C16, C17 at λ from 1e-3 to 0.1, 4000 and
  20000 draws) the rejection runs took 4 to 44 s with R-hat 1.001 to 1.007.
  Among the shipped samples only quickstart_two_rc at λ = 0.1 on a
  1.5-decade extended grid switches; the others have no hit in either
  pilot and keep HMC. The rejection draws are exact and independent, but
  they are other draws than those of 2.1.4's HMC on these fits.
  The first version of this fix stopped `auto` early when more than 10 of
  the first 100 HMC trajectories reached the reflection limit. The audit
  showed that this also ended runs that converge (C01 at λ = 0.01 on a
  1.5-decade extended grid: R-hat 1.009 at 20000 draws with HMC) and that
  its premise, that the rejection sampler could not draw C09, was wrong; it
  is withdrawn, and `HMC_exact` and the HMC path are those of 2.1.4. On
  the extended grids of C10, C12 and C13 at λ = 1e-3 the rejection
  sampler still has no hit, and HMC runs for minutes without converging
  (R-hat 1.10 to 1.23), as in 2.1.4; that remains open.

Grid check:

- **`check_tau_grid` stopped with `MATLAB:badsubscript` when exactly one of
  its two fits had no peak** (γ ≡ 0, or no maximum of the required
  prominence), for example a fit whose `lambda` was set to 1e300 before the
  check, so that the refit has γ ≡ 0. The peak list of a fit without peaks
  still had one stretch of ln τ (`edges = [-Inf; Inf]`), so the peaks of
  the other fit were assigned to stretch 1 of a fit that has none. A fit
  without peaks now has no stretch (`fit_peaks` in `check_tau_grid.m`), and
  the peak table follows the help: when the refit has no peak every peak of
  the fit is `lost`, when the fit has none every peak of the refit is
  `new`, and when neither has one the table has no rows. Fits with peaks on
  both sides are paired as before. The other users of the peak lists,
  `grid_edge_peaks` (diagnostics.peaks) and `new_end_peaks` and
  `grid_notes` of the GUI, handle an empty list already.

Verification report:

- **Area-specific units are kept when a DRTtools export is read back.**
  `export_drt` and `export_fit_eis` write the impedances in the unit of the
  imported data and record it as `# impedance_unit: Ω cm²`, but name the
  columns `mu_Z_re_ohm, ...` whatever the unit; `read_eis_file` took the
  suffix `_ohm` as the unit and returned `info.impedance_unit` Ω for a fitted
  export of data in mΩ cm² (values right, area lost), from `.csv` and `.txt`
  alike. In a DRTtools export (a `# software_version:` line) the
  `# impedance_unit:` line now gives the unit: the values are in it and the
  suffix `_ohm` stands for it. Such a file reads back exactly and in Ω cm²,
  for the fit and the BHT form of the export; read back, fitted and exported
  again, it writes `impedance_unit: Ω cm²` and `impedance_unit_source: Ω cm²`
  and reads back in Ω cm² again. The column names stay as published (user
  guide 12.1, 12.3), and so do the unit lines of the header; the fix
  changes only the reader.
  - `info.impedance_unit_source` of a reimported export is the unit of its
    values, as for any file that names its unit; the
    `# impedance_unit_source:` line describes the original file and converts
    nothing (the values are not converted a second time).
  - The header and the column names cannot disagree silently: a unit
    written otherwise in a Z′ or Z″ column name of an export
    (`mu_Z_re (mOhm cm^2)`) must be the unit of the line, the source line
    must give a unit of the same area, and two unit lines must agree;
    otherwise `DRTtools:ImpedanceUnitMismatch`. A unit line that is not a
    unit of impedance raises `DRTtools:UnsupportedImpedanceUnit`.
  - An export without the line (written without `import_info`) is read by
    its column names, in Ω, as before.
- **The mixed-unit message no longer suggests deleting the units.** For
  `Zreal (mOhm), Zimag (Ohm)` the `DRTtools:ImpedanceUnitMismatch` message
  ended "Write both columns in one unit, or remove the units from the
  header"; removing the labels alone leaves Z′ 1000 times too large (15000 Ω
  instead of 15 Ω). The file is still refused, and the message now gives the
  factor between the two units and the column to multiply: "1 mΩ = 0.001 Ω,
  so multiply the values of column 2 by 0.001 and label it Ω, or multiply
  the values of column 3 by 1000 and label it mΩ. Deleting the units alone
  leaves the values unconverted." The factor covers areas too
  (1 Ω m² = 10000 Ω cm²); only for a unit with an area against one
  without does the message say that no factor converts them (the first
  version said so for two different areas as well). The
  `DRTtools:UnsupportedImpedanceUnit` message ("... or remove the unit from
  the header") had the same trap for a unit such as `(milliohm)`; it now
  asks for the unit in a form DRTtools reads, or for converted values, and
  says that a column without a unit is read as ohm, unconverted.
- **The Optimization Toolbox functions are checked, not only the license.**
  `setup_drttools` tested `license('test', 'Optimization_Toolbox')` only;
  on the reviewer's installation that returned 1 while `optimoptions`,
  `fminunc` and `fmincon` did not exist. It now also requires those
  functions to be found and raises `DRTtools:MissingToolbox` with a message
  that says whether the toolbox is not licensed, licensed but not installed,
  or both, and names the missing functions. `fit_bht` (`optimoptions`,
  `fminunc`) and `fit_gaussian_peaks` (`optimoptions`, `fmincon`) make the
  same check before anything else and raise the same error instead of
  `MATLAB:UndefinedFunction`. These are the only functions that need the
  toolbox (MATLAB's `requiredFilesAndProducts`): `fit_drt`,
  `select_lambda_cv`, `sample_drt_posterior`, `check_tau_grid`, the import,
  the exports and the plots use base MATLAB (`lsqnonneg`, `fzero`), so they
  still work. `setup_drttools` adds the path before the check, and the GUI
  opens without the toolbox: its status line says that the BHT and peak
  fits cannot run, and their buttons show the message.
- **A pyDRTtools DRT table is refused as not a spectrum.** `read_eis_file`
  read the pyDRTtools DRT export (key-value lines `L,<value>,,`, ...; then
  the columns `L,R,tau,gamma`) with L, R and τ as frequency, Z′ and Z″,
  and `fit_drt` refused the 415 rows of one frequency with
  `DRTtools:DuplicateFrequency` and a list of 415 row numbers. A text file
  whose column-name row names every data column with a DRT-table name only
  (L, R, tau or gamma, with or without a unit), at least one of them tau or
  gamma, now raises `DRTtools:NotASpectrum`, which names its columns, as
  the DRTtools DRT export does. Any other column name keeps the file a
  spectrum, read as before. The first version refused every file whose
  names DRTtools did not recognise as frequency, Z′ or Z″ once one column
  was named tau or gamma, so real spectra such as
  `Freq. (Hz),Re (Ohm),Im (Ohm),Tau (s)` were refused (found by the
  audit).
- **An export saved again in another encoding names the encoding.** A
  DRTtools export that a spreadsheet program saved again in Windows-1252
  has "?" and undecodable bytes where DRTtools wrote "Ω cm²"; it is
  refused (`DRTtools:UnsupportedImpedanceUnit`), and the message now says
  that the file may not be UTF-8 and how to repair it.
- **Shorter `DRTtools:DuplicateFrequency` message.** It lists at most 10
  rows (beyond that the first nine, the last and the count), and when all
  points share one frequency it says that the frequency column does not
  hold the frequencies of a spectrum.

### Added

- **`DRTtools:GridCheckFailed`** (warning) and the fields `failed` and
  `failure` of `check_tau_grid`; the call `check_tau_grid('failed',
  message)`, which returns the check of a check that could not run; the
  header value `grid_check: failed`.
- **Tests** for the corrections after the audit: `test_bayesian`
  (`testAutoUsesRejectionWhenTheSecondPilotAffordsIt`: C09 and C17 by
  rejection, the draws of an explicit `'rejection'`; LIB_data at λ = 0.1 by
  HMC, the draws of an explicit `'hmc'`), `test_import` (the four
  real-spectrum headers of the audit are read; DRT-table names only are
  refused; the factor between two areas), `test_export` (an export saved in
  Windows-1252), `test_grid_check` (a failed BHT proxy fit is exported as
  `grid_check: failed`, with the warning and the GUI note; no
  `grid_check_peaks_at_new_end` line for a failed check).
- **Tests** for the two follow-ups: `test_gui_smoke`
  (`testBayesianExtendInAutomaticModeReselectsLambda`: C17, the λ of the
  Bayesian rerun equals that of `select_lambda_cv` on the extended grid;
  `testCancelBayesianExtendKeepsTheLambda`: a cancel in the selection and
  in the sampling) and `test_peak_stability` (the reproduction, a fit with
  peaks against a refit without and the reverse, and no peak on either
  side).
- **Tests** for the numerical fixes: `test_bht` (C20 completes with each
  prior and penalty order), `test_grid_check` (a forced refit failure in
  `fit_drt` and `fit_bht`; other refit errors are raised), `test_forward`
  (reused columns equal fresh ones for every RBF kernel) and
  `test_gui_smoke` (the note of a failed check).
- **`[p, gamma_fit, report] = fit_gaussian_peaks(...)`**: `report` has
  `peak_count` (as requested) and `exitflags` (one per added peak), the
  record of `PeakFitNotConverged` and `NoPositivePeakResidual`.
  **`export_drt` option `peak_report`** takes it (with `peaks`) and lists
  those warnings in the header; an incomplete report, or one without
  `peaks`, raises `DRTtools:InvalidExportOptions`.
- **`docs/latex/figures/make_gui_figure.m`** writes the GUI screenshot of
  the manual and the user guide.
- **Tests** for the GUI and header fixes: `test_gui_smoke` (an automatic run
  pressed twice, the Bayesian run after an automatic extend, the extension
  record per kind of analysis, the note and button of the search grid, the
  BHT convergence notes) and `test_export` (`not needed`, the warnings of
  sampling, peak fit and BHT parts).
- **`check_optimization_toolbox(caller, needed)`** raises
  `DRTtools:MissingToolbox` unless the Optimization Toolbox is licensed and
  the named functions are found. Its test is a probe of two function
  handles that `check_optimization_toolbox('probe', probe)` replaces, so
  the tests check the missing cases without changing the MATLAB path.
- **Tests** for each fix: `test_export` (CSV and TXT round trips of fit and
  BHT exports in Ω cm², re-export, the 2.1.3 export of the report, plain-ohm
  exports, header and column names that disagree), `test_import` (the
  conversion factor in the mismatch message, the unsupported-unit message,
  DRT tables, the pyDRTtools fitted export and the three-column exchange
  file, the duplicate-frequency message), `test_bht`, `test_peaks` and
  `test_docs` (missing toolbox), and `test_gui_smoke` (the mixed-unit import
  dialog; the window, the simple fit and the BHT and peak buttons without
  the toolbox). New fixtures from the report's evidence in
  `tests/fixtures/verification_report/`.

### Changed

- **Documentation.** The user guide (Requirements, sections 1, 1.3, 1.4,
  2.2, 2.3, 3.5, 3.7, 3.8, 3.9, 4.3, 12, 13.3, 14 and 16.3), the README,
  `Contents.m`, the help of `check_tau_grid`, `export_header`, `check_export_structs`,
  `read_eis_file`, `validate_eis`, `setup_drttools`, `fit_bht`,
  `fit_gaussian_peaks`, `export_drt` and `export_fit_eis`, and the LaTeX
  manual describe the changes. Section 16.3 names the three-column header
  `freq (Hz), Zreal (Ohm cm^2), Zimag (Ohm cm^2)` as the format to exchange
  spectra with pyDRTtools, and states that DRTtools reads a pyDRTtools
  fitted export in Ω because it does not read the companion
  `.metadata.json` that holds its unit.
- **Changed tests.** Two tests of `test_export` now assert the new header
  values: `testBhtResultStillExports` (`grid_check: not needed` for a BHT on
  the extended grid of the goldens, which 2.1.4 wrote as `ok`) and
  `testBhtGridCheckLines` (`lambda_reselected: not applicable (BHT
  hyperparameters)`, 2.1.4: `0`). `test_peak_stability/testPeakTableVariables`
  lists the new fields `failed` and `failure` of the grid check.
  `test_docs/testNoTrackedFileIsExecutable` passes outside a git checkout
  (no file is tracked there) instead of being incomplete, which made
  `run_all_tests` fail in every unpacked release archive (found by the
  audit). `test_import/testDrtTableIsNotASpectrum` asserts the narrower
  DRT-table rule. `tests/helpers/boundary20_score.m` uses
  `isscalar`, the one message of the code analyzer in the tree.
- **Release date** 30 November 2026 (`CITATION.cff`, `Contents.m`, the
  manual's title page, which still gave the 2.1.3 date).
- **Version numbering.** `VERSION`, `CITATION.cff`, `Contents.m`, the
  README, the user guide and the LaTeX manual say 2.1.5. The manual is
  rebuilt as `docs/DRTtools_2.1.5_User_Manual.pdf` and replaces
  `docs/DRTtools_2.1.4_User_Manual.pdf`.
- **Comments.** Comments in `check_tau_grid.m`, `tests/test_boundary20.m`,
  `tests/test_grid_check.m` and `tests/helpers/boundary20_score.m` that
  referred to the development steps and working files of 2.1.4 now
  describe the behaviour itself.
- **`tests/test_docs.m`** again requires the first changelog heading to
  equal `VERSION`, as in 2.1.3.

## [2.1.4] - 2026-11-29

Answers Yuhao's boundary study of 2.1.3 (24 November 2026). On 20 synthetic
spectra it showed that the default grid τ = 1/f loses or displaces fast
processes between 1/(2πf_max) and 1/f_max, a 0.8-decade part of the
measured band where a nonnegative basis cannot place a maximum, and that
the safeguards of 2.1.3 miss the weak ones: six of the 13 fast-gap spectra
raised no warning at λ = 1e-3. Every fit is now checked by a refit on the
same nodes extended past the data, which warns (`DRTtools:GridSupport`)
when the fit changes, needs no peak at the grid end, and offers an
extended grid; `extend_on_edge_peak` acts on it, and `select_lambda_cv` can
select λ on the extended grid. New options: `grid_check` (`fit_drt`,
`fit_bht`), `tau_extension` (grid policies), and `extend_on_edge_peak` in
the `fit_opts` of `select_lambda_cv`; new function `check_tau_grid`; new
warnings `DRTtools:GridSupport`, `DRTtools:RinfTradeOff` and
`DRTtools:SelectionGridSupport`.

**With default options the fitted numbers are unchanged** (`x`,
`gamma_fine`, `Z_fit`, `R_inf`, `L`, `lambda`, `sigma_noise`, and the BHT
scores): the default grid is still τ = 1/f, and no grid is changed unless
asked. **New warnings can appear** on spectra that 2.1.3 fitted silently,
results carry new diagnostics fields, the export header has new lines, and
a fit costs one extra fit on a longer grid for the check, which makes a
default fit 2.2 to 2.5 times slower (0.30 s becomes 0.75 s for 107
frequencies; `grid_check = false` turns it off). No process is moved silently: every refit on another grid is opt-in
and recorded in the result.

On the 13 fast-gap spectra the recovered targets (time within 0.10 decade)
are, at λ = 1e-5: 0 on τ = 1/f, 8 with `extend_on_edge_peak` in 2.1.3 and
11 in 2.1.4; with min-CV λ: 0 on τ = 1/f, 7 with the 2.1.3 route and 11 with
λ selected on the extended grid (`tests/fixtures/boundary20/`). C11 (0.01 Ω
beside 10 Ω) and C14 (signal-to-noise 2.5) stay unrecovered on every grid.

### Fixed

- **Weak fast processes in the gap of τ = 1/f were lost without a
  warning.** The edge rule of 2.1.3 needs a peak of at least 5 % of max γ
  at the grid end; the weak edge peaks of C10, C12, C13 and C14 have 0.7
  to 1 % of max γ, and C11 and C17 have no maximum near the end. `fit_drt` now runs the grid-support check
  by default (see Added) and raises `DRTtools:GridSupport` on all of them
  but C11, at λ = 1e-3 and 1e-5, and, at default options, on none of the
  controls or shipped samples. The check does not change the fit.
- **`extend_on_edge_peak` also acts on a flagged grid check.** A flagged
  `diagnostics.grid_check` now sets `diagnostics.suggested_grid` for its
  sides (together with the sides of pinned peaks), so
  `extend_on_edge_peak = true` also refits the cases without a pinned
  peak. `grid_extension.reason` says what led to the refit:
  `'pinned_peak'`, `'grid_check'` or `'both'`. On the Boundary-20 gap
  cases at λ = 1e-5 the option now recovers 11 of 13 (2.1.3: 8), the same
  cases as the 1.5-decade extension; at λ = 1e-3 it stays at 7, limited by
  λ. The refit carries the check of its own grid. With `grid_check = false`
  only a pinned peak leads to a refit, as in 2.1.3.
- **λ and grid are separate decisions in `select_lambda_cv`.** 2.1.3
  refused `extend_on_edge_peak` there and recommended reusing the λ
  selected on the deficient grid for the refit; that λ is too large on the
  extended grid. Now `fit_opts.extend_on_edge_peak = true` checks the grid
  on the base fit (pinned peak or flagged grid check, at `fit_opts.lambda`)
  and, when an extension is suggested, runs the whole search on
  `diagnostics.suggested_grid`. `sel.fit_options` then holds that grid and
  `extend_on_edge_peak = false`, so `fit_drt(freq, Z, sel.fit_options)`
  fits on the grid λ was selected for. On the Boundary-20 gap cases with
  `cv_min` this recovers 11 of 13 (λ reused with `extend_on_edge_peak` in
  `fit_drt`: 10; 2.1.3: 7), and C07 gives R∞ = 1.80 Ω (truth 2 Ω; λ reused in 2.1.3:
  0.52 Ω). New `sel` fields: `fallback_on_boundary`,
  `extend_on_edge_peak`, `grid_extended`, `grid_extension` (as in
  `fit_drt`) and `grid_diagnostics` (the diagnostics of the base fit, grid
  check included, which 2.1.3 discarded). Without the option a pinned peak
  or flagged check of the base fit raises `DRTtools:SelectionGridSupport`
  once, naming the remedy; the base fit's own `GridEdgePeak`,
  `GridSupport` and `RinfTradeOff` are not raised. Without the option
  `sel.rho`, `sel.lambda` and `sel.penalty_type` are those of 2.1.3.
- **The BHT had the same blind spot.** `fit_bht` has the option
  `grid_check` (default `true`). The 2.1.3 edge rule of the BHT misses weak
  fast processes, and on the Boundary-20 spectra C10 and C12 (0.1 Ω at
  2.5 µs beside 10 Ω) the default grid gives s_res of Z′ 0.06 and 0.04 for
  data that obey the Kramers-Kronig relations exactly (1.00 on the
  extended grid), without a warning. The check fits the same data with
  `fit_drt` on the same nodes and basis, at the `fit_drt` defaults
  (λ = 1e-3, 1st-order penalty, no L) at which `check_tau_grid` was
  calibrated, and runs `check_tau_grid` on it. It is stored in
  `diagnostics.grid_check`. When flagged it raises `DRTtools:GridSupport`
  and adds its sides to `diagnostics.suggested_grid`, so
  `extend_on_edge_peak` and the GUI button refit on it.
  `grid_extension.reason` is recorded as in `fit_drt`. It flags C06, C09,
  C10, C12 and C17 on the fast side, and none of C01, C03, C18 or the
  shipped samples. The check adds 0.1 to 0.9 s to a BHT of 0.4 to 13 s and
  changes no BHT value. A second BHT on the extended grid is not used as the
  test: there the Hilbert band of Z′ widens and the scores rise for every
  spectrum, controls and shipped samples included. With L in the proxy the
  shipped LIB spectra would be flagged. `tools/measure_bht_grid.m`
  reproduces the measurement.

### Added

- **Grid-support check.** `check_tau_grid(fit)` refits a `fit_drt` result
  once on its own nodes extended past the data (one decade past both the
  end node and the characteristic window on each side that ends less than
  one decade past the window), at the same λ, penalty, weights and basis
  width, and compares the two fits. `fit_drt` runs it by default (new
  option `grid_check`, default `true`), stores it in
  `diagnostics.grid_check` and warns with `DRTtools:GridSupport` when the
  extension lowers the weighted residual by more than 10 noise variances
  (and by more than 1 %) or moves R∞ by more than 3 of its posterior
  standard deviations on the extended grid. Unlike the edge-peak rule it
  needs no visible peak at the grid end: on the default grid it flags every
  fast-gap case of the Boundary-20 review but C11 (0.01 Ω beside 10 Ω),
  including the silent C10, C12, C13, C14 and C17. With default options no
  control and no shipped sample is flagged. The slow side is not extended
  when the fit reports an open low-frequency tail (`diagnostics.open_tail`,
  `DRTtools:OpenLowFrequencyTail`): a DRT cannot represent the tail, and
  nodes past the data would only take up its resistance where the data do
  not locate it (on the shipped LIB spectra 47 to 74 % of the polarization
  resistance). That warning covers the slow end, as in 2.1.3, so the slow
  case C20 and the LIB spectra are not flagged on that side; an explicit
  `tau_extension` in `check_tau_grid` still checks it. With inductance
  fitted on τ = 1/f the three LIB spectra are flagged on the fast side (at
  λ = 1e-2 to 1e-5, 1st- and 2nd-order penalty), where 2.1.3 already raises
  `DRTtools:GridEdgePeak` in 21 of these 24 fits. In 1200 noisy fits of the
  controls (noise SD 0.001 to 0.02 Ω, λ = 1e-3 and 1e-5) it gave no false
  alarm, and it detected the fast process of C06, C09 and C10 in all 900
  noisy fits (`tools/calibrate_grid_check.m`). The fit itself is unchanged: with every
  option at its default the fitted numbers are those of 2.1.3, and the
  check costs one extra fit. `select_lambda_cv` runs it on its base fit
  (see Fixed).
- **Peak table of the grid check.** `diagnostics.grid_check.peaks` pairs
  the peaks of the fit (those of `diagnostics.peaks`) with the peaks of the
  refit on the extended grid and labels each row `stable` (time within
  0.10 decade, area within 20 %), `shifted`, `split`, `merged`, `new` (a
  peak beyond the original nodes) or `lost`, with the times, heights and
  areas (∫γ d ln τ between the neighbouring minima) of both fits. A peak of
  the refit within reach of a new grid end is marked `at_new_end`: the data
  do not locate it. On the Boundary-20 spectra the controls are `stable`,
  the peak that C06 draws at the first node is `shifted` to the true
  2.5 µs, and the weak processes of C10, C12 and C13 appear as `new`; C11
  shows mass at the new end.
- **Node-preserving grid extension.** A `make_tau_grid` policy (and so the
  `tau_grid` option of `fit_drt` and `fit_bht`) takes `tau_extension`, a
  scalar or `[fast, slow]` in decades (0 to 5, default 0), for the
  `reciprocal_frequency` and `characteristic_time` grids. The nodes stay
  exactly where they are and nodes are appended at the mean log spacing,
  so the shape factor ε and the basis width do not change: only the
  support does, as with `tau_extension` in pyDRTtools 2.4.3. Example:
  `struct('mode', 'reciprocal_frequency', 'tau_extension', [1.5 1.5])`.
  The grid description gains `tau_extension` and `extension_nodes` (nodes
  added per side). With `custom_range` a nonzero value is an error
  (`DRTtools:InvalidTauGridPolicy`). Without it every grid and fit is that
  of 2.1.3.
- **Extrapolated areas.** `diagnostics.extrapolated_area` is `[fast, slow]`,
  the γ area outside the characteristic window on each side, in Ω, next to
  `extrapolated_fraction`.
- **R∞ trade-off warning.** `DRTtools:RinfTradeOff` (and
  `diagnostics.R_inf_tradeoff`) when R∞ is fitted, the fit has γ faster
  than the window, and R∞ either sits on its bound 0 or that γ area is at
  least a quarter of R∞ plus that area. R∞ and the fast extrapolated mass
  are then not separately determined; their sum is, and the message gives
  it. It fires for C19 refitted on the extended grid (R∞ = 0) and for C07
  on the 1.5-decade extension at λ = 1e-3 (R∞ = 0.80 Ω, truth 2 Ω). On the
  default grid, which has no node faster than 1/f_max, there is no fast γ
  to trade with and it is not raised, also when R∞ is fitted as 0 (a
  spectrum without series resistance).
- **Grid support in the export header.** `export_drt` and `export_fit_eis`
  write, after `N_tau`: `fast_margin_decades` and `slow_margin_decades`;
  `tau_extension` (when used); `grid_extended` and, for an extended grid,
  `first_grid_policy`, `first_grid_tau_min_s`, `first_grid_tau_max_s`,
  `first_grid_N_tau`, `grid_extension_reason` and `lambda_reselected` (from
  the fit's `grid_extension`, or from the selection when it searched on an
  extended grid); `pinned_peaks`; `extrapolated_area_fast_ohm` and
  `extrapolated_area_slow_ohm`; `grid_check` (`not run`, `ok` or
  `flagged`, with `grid_check_side`, `grid_check_delta_R_inf_ohm` and
  `grid_check_rss_ratio` when flagged) and `grid_check_peaks_at_new_end`.
  The last header line, `warnings`, lists the DRTtools warnings that the
  selection and the fit raised (from their diagnostics), or `none`. Every
  2.1.3 line keeps its key, value and order. A `fit_bht` result has no
  extrapolated areas; its `grid_check` line is that of its own check (see
  Fixed), and `warnings` lists `GridEdgePeak` and `GridSupport`.
- **Boundary test fixtures.** The reviewer's 20 synthetic RC spectra
  (24 November 2026; Z = 2 Ω + Σ R_k/(1 + i2πfτ_k), 1 Hz to 100 kHz) and
  the results of 2.1.3 on them are in `tests/fixtures/boundary20/`.
  `tests/test_boundary20.m` fixes the 2.1.3 behaviour on them: the
  classification of every case at λ = 1e-3 and 1e-5 on τ = 1/f and on the
  same nodes extended by 1.5 decades, the edge flags, the gap cases that
  raise no `DRTtools:GridEdgePeak` (C10–C14 and C17 at λ = 1e-3) and, in
  the slow suite, the cross-validated λ; later tests assert what 2.1.4
  changes. `tools/run_boundary20.m` runs all 20 spectra through the
  workflows of the review and writes `native_2.1.4.csv`, with the columns
  of `native_2.1.3.csv` and the new diagnostics, so the two releases can be
  compared row by row. The scoring rule needs the true parameters and is a
  test oracle, not a toolbox feature.

### Changed

- **`grid_extension.lambda_reselected`.** `fit_drt` records `false` when
  it extends the grid itself (λ kept from the first fit);
  `select_lambda_cv` records `true`.
- **GUI: grid notes in the status line.** With the start-up settings
  (λ = 1e-3, τ = 1/f) the "Check:" part of the status line now reports a
  flagged grid check: "grid lacks support on the fast side, R_inf A -> B
  ohm if extended (τ grid: extend & refit)", and the extend button appears,
  also when no peak is pinned (C10, C12, C13, C14, C17). A result on the
  grid the button set says "extended τ grid, lambda reselected" (automatic
  modes, which select λ again on the new grid) or "lambda not reselected",
  and names peaks at the new grid end and an R∞ trade-off. The result then
  records the extension in `grid_extended` and `grid_extension`, as
  `extend_on_edge_peak` does, so the export header has it too. Warnings
  that the Check part states (`GridSupport`, `RinfTradeOff`,
  `SelectionGridSupport`, `SelectionAtGridBoundary`,
  `NoiseScaleUndefined`, besides those of 2.1.3) are no longer repeated as
  "Warning:". The τ-grid margin note is drawn in the alert colour when a
  margin is negative, and its tooltip says that processes in that part of
  the measured band cannot be located. Start-up settings, layout and
  `DRTtools.fig` are unchanged. A BHT result says "grid lacks support on
  the fast side" when its grid check is flagged; the pinned-peak note now
  appears only for a pinned peak.
- **Version numbering and documentation.** `VERSION`, `CITATION.cff`,
  `Contents.m`, the README, the user guide and the LaTeX manual say 2.1.4.
  The user guide describes the grid-support check, the peak labels, the
  R∞ trade-off and what an extended grid does not establish (sections 4.3,
  6.3 and 13). The manual is rebuilt as
  `docs/DRTtools_2.1.4_User_Manual.pdf` and replaces
  `docs/DRTtools_2.1.3_User_Manual.pdf`.

## [2.1.3] - 2026-11-22

Answers the review of 2.1.1. Three problems are fixed: impedance columns in
different units were read without a message, the BHT ignored inductive tails
by default, and Bayesian sampling had no convergence check and stalled on
sharp spectra. The impedance units now follow the pyDRTtools policy, and a
τ grid can be extended when a peak is pinned to its end. New options:
`sampler`, `chains` and `max_reflections` (`sample_drt_posterior`) and
`extend_on_edge_peak` (`fit_drt`, `fit_bht`); `fit_bht` now defaults to
`inductance = true`. Otherwise results, options and file formats are
unchanged from 2.1.1; there was no public 2.1.2.

### Fixed

- **Sharp spectra can use independent posterior draws.** The GUI and
  `sample_drt_posterior` now try an exact rejection sampler for the
  nonnegative DRT coefficients. On the noise-free single RC at λ = 1e-3 and
  1e-2 it samples the full posterior at the original λ, where reflected HMC
  stopped at the default cap. Automatic selection uses rejection if a
  fixed 256-proposal pilot accepts at least eight draws. Other fits use
  the existing HMC sampler. Set `sampler` to `'hmc'` or `'rejection'`
  to choose explicitly. `post.sampler` identifies the selected method and
  `post.proposal_acceptance_rate` reports rejection efficiency. The HMC
  behavior and measurements below describe explicit HMC mode.
- **Impedance columns in different units are refused.** `read_eis_file`
  read the unit of the frequency column but stripped the units of the Z′
  and Z″ column names. A file with `Zreal (mOhm), Zimag (Ohm)` was read
  without a message as 15000 − 10i where the spectrum is 15 − 10i, and
  fitted to R∞ = 5195 instead of 4.95. Such a file now raises
  `DRTtools:ImpedanceUnitMismatch`, which names both columns and units.
- **Impedance units follow the pyDRTtools policy: a prefixed unit is
  converted to ohm.** Units are read at the end of recognized Z′ and Z″
  names, as pyDRTtools reads them: the ohm (`ohm`, `ohms`, `Omega`,
  `\Omega`, `Ω`) with an optional SI prefix (y to T, `K` read as k) and an
  optional area (`cm^2`, `mm^2`, `m^2`).
  - A prefixed unit is converted on import (mΩ ÷ 1000, kΩ × 1000;
    mΩ cm² → Ω cm², the area is kept). The same spectrum written in Ω or
    in mΩ now gives the same γ.
  - A unit that is not one of impedance (`Zimag (V)`) raises the new
    `DRTtools:UnsupportedImpedanceUnit`.
  - New fields: `info.impedance_unit` (the unit of the values, `Ω` or
    `Ω cm²`) and `info.impedance_unit_source` (the unit of the file, `''`
    without one).
  - The export header records both, and the GUI status line says
    "Impedance converted from mΩ to Ω".
  - Files without units, or in Ω, read as before.
- **The BHT fits L by default.** `fit_bht` had `inductance = false` by
  default, and the GUI passed its inductance menu, "Fitting w/o
  Inductance" by default. On a spectrum with an inductive tail (Z″ > 0 at
  high frequency), the imaginary fit then put negative γ at the shortest τ,
  and the Hilbert prediction of Z′ missed the data at both ends of the arc.
  On two ZARCs with L = 0.2 µH (6 of 71 points inductive, 0.3 % noise),
  the 1σ residual score of Z′ was 0.08; it is 0.85 with L. A reviewer saw
  the same drop, from about 70 % in the BHT of pyDRTtools up to 2.3 (which
  always fitted L) to about 5 %. `inductance` now defaults to `true`, as in
  the published BHT, and the GUI always fits L in the BHT (the inductance
  menu applies to the DRT fits; "Discard Inductive Data" still selects the
  data). A run with `inductance = false` warns
  `DRTtools:BHTInductiveDataWithoutL` when the highest-frequency points (at
  least two) have Z″ > 0 and the largest exceeds 3 σ_n of the imaginary
  fit. To reproduce 2.1.1 BHT results, pass `inductance = false`.
- **Bayesian sampling runs four chains and reports R-hat.**
  `sample_drt_posterior` ran one chain from the MAP with a fixed travel
  time π/2 and reported only its ESS, which cannot show non-convergence.
  On a reviewer's single-RC, noise-free spectrum (Gaussian, FWHM 0.5,
  λ = 1e-3) every one of the first 100 trajectories hit the
  10000-reflection cap. Now:
  - The draws come from `chains` = 4 chains (option, 1 to 8).
    `total_draws` and `burn_in` are split evenly over them, so the
    defaults still keep 10000 of 20000 transitions.
  - The chains start strictly inside γ ≥ 0, at the MAP raised by 0.1
    marginal standard deviation, and at overdispersed points for chains
    2 to 4. The MAP lies on many walls, where the trajectories bounce most.
  - Each trajectory runs for a random time in (0, π/2), drawn
    independently of the state (new `random_time` argument of
    `HMC_exact`), which leaves the posterior unchanged. On that spectrum
    this halves the reflections and lets chains move that the fixed time
    left stuck.
  - `post.rhat_max` is the largest rank-normalized split R̂ (Vehtari et
    al. 2021). Above 1.05 `DRTtools:HMCNotConverged` warns that the band
    is not reliable. `ess_min` now combines the chains, and new fields
    `chains`, `acceptance_rate`, `capped_transitions` and
    `max_reflections` are returned. The export header and the GUI status
    line give the chains and R̂.
  - `max_reflections` (default 10000) is an option.
  - `DRTtools:HMCChainStuck` is now raised when more than half of the
    first 100 trajectories of a chain reach the cap, or fewer than 5 move
    it, rather than only when none moves. Such chains hardly mix, and
    each capped transition costs the full cap (4 minutes for 4000
    transitions and R̂ = 2.3 on that spectrum). Its message no longer
    suggests cross-validation, which picks a smaller λ there.

  Normalizing the coefficients was considered and does not help: `HMC_exact`
  already whitens the posterior, and a positive diagonal scaling maps
  γ ≥ 0 onto itself (bounce counts changed by less than 2 % over six decades
  of scaling). Bands differ from 2.1.1 within Monte Carlo error because the
  random stream is used differently.

### Added

- **Extend the τ grid when a peak is pinned to its end** (Zilong's comment
  on 2.1.1). Peaks are never moved silently:
  - `fit_drt` diagnostics now give `pinned_side` and `suggested_grid`: a
    custom range one decade past both the window and the end node on the
    pinned side, at the same node density.
  - The new option `extend_on_edge_peak` (default false) refits once on it
    and reports `grid_extended` and `grid_extension`. `select_lambda_cv`
    refuses the option, because its search runs on one fixed grid.
  - In the GUI, the button **τ grid: extend & refit** appears where Cancel
    sits during runs, when the shown result has a pinned peak, and reruns
    the same analysis on that range.
  - `fit_bht` checks its DRTs against the grid ends for the first time. It
    flags an end only when both parts have a peak at the end node and the
    measured arc is still open there (−Z″ above 5 % of its maximum at that
    end of the data). The DRT of one part alone can ring near an end, and
    none of the shipped samples is flagged. It offers the same
    `suggested_grid` and `extend_on_edge_peak`.
  - Example: a ZARC at τ = 1.5 µs measured up to 100 kHz is pinned at
    10 µs on τ = 1/f, with R∞ = 8.6 Ω (true value 2 Ω). On the suggested
    range the peak is at 1.48 µs and R∞ = 1.1 Ω, and the BHT residual score
    of Z′ rises from 0.02 to 1.00.

### Changed

- **Version numbering.** `VERSION`, `CITATION.cff`, `Contents.m`, the
  README, the user guide and the LaTeX manual now all say 2.1.3. The manual
  is rebuilt as `docs/DRTtools_2.1.3_User_Manual.pdf` and replaces
  `docs/DRTtools_2.1.1_User_Manual.pdf`.
- **User guide cross-references.** The Imaginary Column row of the
  settings table now points to section 2.2 (where `imaginary_convention`
  is documented), and the pyDRTtools spelling `'1/f'` points to section
  4.2 (grid policies).

### Removed

- **A personal path in `DRTtools.fig`.** The figure stored the local path
  of the beta build it was saved from as its `FileName`. `openfig`
  replaces this value with the actual path on opening, so it had no
  function. It is blanked in place, without re-saving the figure in a newer
  MATLAB: the 61 graphics objects keep identical properties.
- Stale GUIDE names in `DRTtools.m`: `import1_OpeningFcn` and
  `import1_OutputFcn`, left over from an old file name, are now
  `DRTtools_OpeningFcn` and `DRTtools_OutputFcn`. An unreachable default
  argument in the layout helper `place_row_control` is removed.

## [2.1.1] - 2026-11-21

Maintenance release. The options are unchanged from 2.1.0 except for the
new `fallback_on_boundary` of `select_lambda_cv` and the pyDRTtools
spellings now accepted for some option values, and the GUI window can now
be resized; the display grid of the non-Gaussian bases, the 0th-order
penalty and the HMC diagnostics are corrected.

### Fixed

- **Results no longer depend on the impedance unit, and spectra of 1e8 Ω
  fit.** The nonnegative Tikhonov solve behind `fit_drt`,
  `select_lambda_cv`, the noise estimate, the posterior and the GUI used
  `lsqlin` (interior point) with absolute tolerances. The same spectrum in
  ohm and in milliohm could give different results (a battery spectrum of
  about 1 mΩ: γ 3.7 % apart), and spectra above
  about 5e7 Ω (e.g. coatings) failed with `DRTtools:FitSolverFailed`. The
  solve now uses the active-set `lsqnonneg` on data scaled to unit norm,
  polished by a QR solve on its free set. γ and σ now scale with the unit to
  about 1e-14 from µΩ to GΩ, and `select_lambda_cv` chooses the same ρ. On
  the ill-conditioned `LIB_data` the coefficients move by up to 1e-3
  relative (the CV scores by up to 1 %) because the solve now reaches the
  minimum: every LIB fit has a lower objective than before. The chosen λ
  does not change. `lsqlin` is no longer used.
- **The Gaussian peaks no longer depend on the impedance unit.**
  `fit_gaussian_peaks` used fmincon with absolute tolerances on γ itself.
  When max γ was below about 2e-4 Ω, as for large-format battery cells,
  the fit stopped early: the same spectrum scaled by 1e-6 gave heights 27 %
  and widths 39 % off. The peaks are now fitted to γ divided by its
  maximum and the heights scaled back, so heights scale with the unit and
  centres and widths stay the same to about 1e-13 from 1e-8 to 1e6 times
  the spectrum. On the bundled `LIB_data` the peaks move by at most 2e-9
  relative.
- **`select_lambda_cv` chooses the same ρ for small impedances.** Mean
  scores within a tolerance of the lowest count as tied, and the larger ρ
  wins. The tolerance was absolute, 64·eps·max(1, best) = 1.4e-14 Ω² for
  scores below 1, so when the scores (squared impedances) fell below about
  1e-14 Ω², several candidates tied and a smoother ρ was chosen. On a
  two-arc spectrum of 90 Ω (0.5 % noise, 1st and 2nd order), the same
  spectrum scaled by 1e-6 gave ρ = 0.1 and scaled by 1e-9 ρ = 100, against
  0.00316 in Ω; scaled to 0.5 mΩ, it gave ρ = 0.001 in Ω and 0.000316 in
  mΩ (1st order). The tolerance is now relative, 64·eps·best, so the
  choice, λ and the order are the same from 1e-9 to 1e6 times the spectrum;
  the one-standard-error rule still adds the standard error of the best
  candidate.
- **A fitted-EIS export reads back with `read_eis_file`.** The export
  header records the unit and sign of the source file (`# frequency_unit:`,
  `# imaginary_convention:`), and `read_eis_file` took these comment lines
  as describing the exported columns, which are always in Hz with signed
  Z″. An export of a −Z″ source read back with the imaginary part of the
  wrong sign, without a message, and an export of a rad/s source could not
  be read ("conflicting frequency unit labels"). In a file with a
  `# software_version:` line (a DRTtools export) `read_eis_file` now takes
  the unit and sign from the column names only; other files are read as
  before.
- **The number fields of the window refuse a decimal comma.** They were
  read with `str2double`, which takes a comma as a thousands separator:
  "1,5e-3" in Regularization gave λ = 0.015 and "0,5" in Shape Value gave
  5, without a message. λ, Shape Value, Bayesian Samples, Peak Count and
  the Custom τ fields now refuse text with a comma (so "20,000" in
  Bayesian Samples too) and any value that is not a finite number, with
  the dialog of the field, which now asks for a number written with a
  decimal point, e.g. 0.001 or 1e-3; the previous value is restored.
  "inf" in a Custom τ field gave the raw MATLAB message "Requested array
  exceeds the maximum possible variable size"; it now gives the same
  dialog. Every value accepted before without a comma is accepted as
  before.
- **The number fields refuse complex and hexadecimal text, and Enter in an
  untouched field changes nothing.** The fields still took whatever
  `str2double` converts: "2+1i" in Regularization gave λ = 2+1i (the run
  then failed with a raw message), "0x10" gave λ = 16, and "0.5+1i" in
  Shape Value threw `DRTtools:InvalidEpsilon` into the Command Window and
  left "0.5+1i" in the field while 0.5 stayed in use; Peak Count and
  Bayesian Samples kept "3+2i" and "5000+1i" until a run refused them. And
  a field that the program fills shows a rounded text: after an automatic
  selection on `zarc_data.txt`, λ = 0.017785771709537029 showed as
  "0.01779", and Enter in that untouched field set λ to 0.01779 and
  cleared the result; a refused entry restored the previous value rounded
  by `num2str`. Every number field now reads only a plain decimal number
  (optional sign, digits with an optional decimal point, optional
  exponent); complex, hexadecimal and binary text, "inf" and "nan" get the
  dialog of the field and the previous text back, like a comma. λ, Shape
  Value and the Custom τ fields remember the text they show and the exact
  value it stands for: while that text is unchanged the value in use stays
  exactly and the result is kept. No callback of a number field lets an
  error reach the Command Window.
- **An import lowers a Peak Count that the new spectrum does not allow.**
  The count, at most min(10, floor(N/3)) for N frequencies, was checked
  only when typed and before a Peak Fit. With 10 peaks set on a spectrum of
  107 frequencies, importing one of 21 (at most 7) kept 10, and every Peak
  Fit opened "Invalid Peak Number" until the count was retyped. The import
  now lowers the count to the new maximum and adds "Peak Count lowered to
  7 (at most N/3 peaks for 21 frequencies)" to the status line. A count
  the new spectrum allows is kept, and a failed import changes nothing.
- **Discard Inductive Data lowers the Peak Count too, and the status line
  says how many points are in use.** The discard changes the number of
  points as an import does, but it did not check the count. With 10 peaks
  set on a spectrum of 31 frequencies, 8 of them inductive, the discard
  left 23 (at most 7 peaks) and kept 10, every Peak Fit opened "Invalid
  Peak Number", and retyping a wrong count restored the 10 that was no
  longer allowed; the status line still read "31 frequencies". A discard
  that was refused (12 points, 11 of them inductive) set the menu back but
  cleared the fit as if a setting had changed. The menu now lowers the
  count to the new maximum and writes "Using 23 of the 31 imported
  frequencies, ... Discarded 8 inductive row(s). Peak Count lowered to 7
  (at most N/3 peaks for 23 frequencies)."; going back to an entry without
  discard writes "Using all 31 imported frequencies" and keeps the count.
  A refused discard changes nothing: the menu goes back to its previous
  entry, and the data, the fit, its plot and the status line stay. A
  refused count restores the previous one only if that is still allowed,
  otherwise the nearest allowed value.
- **Invalid arguments give a DRTtools error that names them.** Some reached
  a raw MATLAB error instead:
  - `make_tau_grid` custom range: `tau_min_s`, `tau_max_s` and
    `points_per_decade` must each be a real finite positive scalar, else
    `DRTtools:InvalidTauGridPolicy` names the field (`tau_max_s = Inf` gave
    "Requested array exceeds the maximum possible variable size").
  - `fit_drt` `inductance`: true or false, or 1 or 0. NaN and other numbers
    raise `DRTtools:InvalidFitOptions`. 2 was taken as "fit L", while
    pyDRTtools `induct_used = 2` discards the inductive data; it is now
    refused with a message that points to `discard_inductive_rows`.
  - `fit_drt` and `fit_bht` `tau_grid = []`: an explicit grid with fewer
    than two nodes raises `DRTtools:InvalidEpsilonGrid` naming `tau_grid`;
    an empty grid is not the default.
  - `EIS_score` `N_MC`: a positive integer, else
    `DRTtools:InvalidBHTScoreInput` names it.
  - `validate_eis`: frequencies within 1e-12 relative of each other are
    duplicates (`DRTtools:DuplicateFrequency` with the rows), as exact
    duplicates are. They used to pass and the fit then failed with
    `DRTtools:InvalidEpsilonGrid`, which says nothing about the data.
- **The display grid follows the basis.** `tau_fine` used to extend the
  basis range by 3/ε in ln τ for every basis, where the Gaussian has decayed
  to exp(−9) but the heavier tails have not, so γ was cut off at the grid
  ends (the C0 Matérn is still at exp(−3) of its peak there, the Inverse
  quadratic at 0.1). The padding is now x_pad/ε on each side, with
  φ(x_pad) = exp(−9) for the exponential bases (x_pad = 9, 11.5, 13.3 and
  14.8 for C0, C2, C4 and C6 Matérn) and φ(x_pad) = 1e-2 for the algebraic
  Inverse quadratic (x_pad = √99), capped at 3 decades per side. The
  Gaussian keeps ±3/ε and piecewise linear is unchanged. `fit_drt`,
  `fit_bht` and the Bayesian bands use the same grid.
- **A frozen HMC chain is an error, not a zero-width band.** When λ is tiny
  or the basis too broad, every HMC trajectory can hit the reflection cap so
  the chain never leaves the MAP. `sample_drt_posterior` used to return a
  band collapsed onto the MAP with `ess_min` = number of draws; it now stops
  with `DRTtools:HMCChainStuck` when none of the first 100 transitions, or
  none of the retained ones, moves the chain. The message names λ, the
  basis and ε and suggests a larger λ (or automatic selection) or a narrower
  basis. The GUI shows it in an error dialog.
- **`ess_min` no longer counts frozen rows as fully mixed.** A coefficient
  that never moved has ESS = 1 (it was N). Grid nodes the sampled basis
  functions do not reach (piecewise linear outside `tau_basis`, Gaussian
  tails below eps of the peak) are left out of `ess_min` instead.
- **The noise estimate no longer depends on fitting the inductance.** The
  low-bias reference fit uses λ_ref = min(λ, 1e-6·Σ A²/tr(M)). The sum ran
  over all columns of A, so with `inductance = true` the column 2πf
  dominated it, λ_ref came out equal to λ, the reference fit was skipped and
  `sigma_noise` kept the smoothing bias; the Bayesian band, which scales
  with it, came out too wide. The sum now runs over the DRT columns only,
  as in `select_lambda_cv`. On the measured spectrum `data_1.csv` of the
  pyDRTtools tutorial at λ = 1e-3 (Gaussian, 1st order) with L fitted,
  `sigma_noise` falls from 1.697e-4 to 1.166e-4 Ω and the widest 99 % band
  from 1.19e-2 to 8.2e-3 Ω. Without L the R∞ column no longer enters the
  sum either, which moves `sigma_noise` only slightly (5.714e-4 to
  5.711e-4 Ω). The MAP (L, R∞, γ) does not change.
- **A header "Z', -Z''" imports.** `read_eis_file` took the real-part label
  Z' (one prime) for the signed imaginary keyword, so a header such as
  `freq_Hz, Z', -Z''` named both conventions and stopped with
  `DRTtools:ImportConventionConflict` whatever `imaginary_convention` was
  set to. Only Z'' (two apostrophes, `Z"` or `Z″`), "imag", "Im(Z)" and
  "Z_double_prime" now name the imaginary column; Z' names the real part,
  and `-Z'` is no longer read as −Z″. Such a file now reads as −Z″, the same
  as with `Z_real` in place of `Z'`.
- **A minus sign before Z_imag, Zim or imag names −Z″.** `read_eis_file`
  knew `-Z''`, `-Zimag`, `-Im(Z)` and `-Im Z` but not the minus sign before
  the other usual names of the imaginary column, so a file with a header
  such as `freq, Z_real, -Z_imag`, `freq, Zre, -Zim`, `freq, Z_re, -Z_im`,
  `freq, Zre, - Zim`, `freq, real, -imag` or `freq, Z_real, minus_Z_imag`
  was read as signed Z″ without a message, and every Z″ had the wrong sign.
  These headers now read as −Z″, and an explicit
  `imaginary_convention = 'signed_Z_double_prime'` with them raises
  `DRTtools:ImportConventionConflict`. `Z_imag`, `Zim` and `imag` without a
  minus sign still name no convention, and the hyphen in `Z-imag` is not a
  minus sign.
- **Calling `DRTtools` again keeps one set of controls.** A second call
  finds the open window and used to run its start-up code again, which put
  another copy of the Imaginary Column row and of the selection, τ-grid and
  progress rows of the plot card on top of the first (15 controls per call),
  dropped the imported data, the result and its plot, and set the basis,
  lambda, the shape value, the sample count and the τ grid back to their
  defaults; the callbacks then read one copy of a row while the window
  showed the other. A second call now only brings the window to the front:
  data, result, plot, the entries of every menu and field, the view and the
  window size stay as they are, and a run that is busy goes on.
- **GUI: no menu entry of the settings column is cut off.** The menus of the
  settings column were 5.9 cm wide whatever the fonts of the machine. Fonts
  are set in points, so the width of an entry in centimetres depends on the
  machine: on Windows 11 at 150 % display scaling (96 pixels per inch,
  Helvetica 10.5 pt) the entry "-Z'' (positive Nyquist convention)" of the
  Imaginary Column menu is 202.7 px wide and needs 226.7 px with the arrow
  button, and the menu had 223.0 px, so the entry lost its last 3.7 px. The
  column now takes its width from its entries: the menus are 5.9 cm wide or
  as wide as the longest entry plus 0.85 cm for the arrow button needs
  (6.21 cm on that machine), and the cards, the start-up window and the
  smallest window size grow by the same amount (0.31 cm there). Where
  5.9 cm suffices nothing moves: the column stays 9.9 cm. The view tabs and
  the plot card keep their start-up size; fonts, entries and control heights
  do not change.
- **The BHT with `legacy_prior` and `inductance` no longer depends on the
  frequency axis.** `fit_bht` searches σ_β and σ_λ as ratios to an RMS
  scale of the data over the design. With `legacy_prior` the design held
  the column 2π·f of L too, which dominated it, so the six-decade search
  window lay several decades too low on a fast frequency axis: the fit
  explained nothing (σ_n equal to the RMS of the data, γ zero, no warning,
  exitflag 1). On a 50 Ω CPE arc with 1 µH (31 points from 10 kHz to
  10 mHz) the same Z on the frequency axis ×1e-3, ×1 and ×1e3 gave s_HD_im
  0.5995, 0.5960 and 0.0000, and the bundled `zarc_data.txt` (up to 1 MHz)
  gave s_mu, s_HD and s_JSD 0.0000. The design and prior scales now come
  from the DRT columns alone, as in the default restricted likelihood; the
  prior, the likelihood and the posterior are unchanged. The three axes now
  give the same scores and L to 1e-4 (s_HD_im 0.5995), and `zarc_data.txt`
  gives s_mu 0.9971/0.9910. The default (`legacy_prior = false`) is
  unchanged.
- **`fit_bht` checks its options before it fits, and `max_attempts =
  int32(2)` returns.** The flags and counts were checked in one combined
  test that let through what `fit_drt` refuses. `inductance = 2` and `0.5`
  were taken as true, and `legacy_prior = 2` too, although it entered the
  posterior as a factor 2 on the prior while the likelihood used 1 (R∞
  2.4e-5 relative off `legacy_prior = true`). NaN and text failed inside
  MATLAB (`MATLAB:nologicalnan`, `MATLAB:UnableToConvert`), `max_attempts
  = Inf` with `MATLAB:nonaninf`, and `num_mc_samples = Inf`, `seed = -1`
  and `generator = 'foo'` only after both parts were fitted, with
  `DRTtools:InvalidBHTScoreInput` or an `rng` error. `max_attempts =
  int32(2)` never returned (killed after 600 s; 0.3 s with 2): floor of an
  integer class rounds 1/2 to 1, so the Halton starts looped forever. Now
  every option is checked before the first fit and refused with
  `DRTtools:InvalidBHTOptions` and a message that names the option and the
  value: `inductance`, `legacy_prior` and `published_noise_assignment` take
  true or false, or 1 or 0 (`inductance = 2` gets the same pointer to
  `discard_inductive_rows` as in `fit_drt`); `max_attempts` and
  `num_mc_samples` a positive integer of any numeric class; `seed` an
  integer from 0 to 2^32 − 1; `generator` a name that `rng` accepts.
  `max_attempts = int32(2)` gives the result of 2.
- **Numeric arguments of another class or shape give the double result or
  a DRTtools error that names the argument.** `validate_eis` converted the
  frequencies and the impedance to double, but the other numeric options
  and arguments were only tested with `isnumeric`. `lambda = single(1e-3)`
  and `coeff_value = single(0.5)` in `fit_drt` failed inside the solver
  (`MATLAB:lsqnonneg:NonDoubleInput`), `lambda = int32(1)` with
  `MATLAB:math:mustBeFloat` and `lambda = 1i` with
  `MATLAB:lsqnonneg:ComplexCorD`. In `select_lambda_cv`, a single
  `rho_grid` made every fold fail inside a `try`/`catch` and was reported
  as `DRTtools:SelectionFailed` ("check the data"), `fold_count =
  int32(5)` failed with `MATLAB:mixedClasses` and `progress_fn = 'abc'`
  with `MATLAB:badsubscript`. `sample_drt_posterior(struct())` failed with
  `MATLAB:nonExistentField`, `shape_control = []` with
  `MATLAB:badSwitchExpression` and `tau_grid = true` with
  `MATLAB:invalidConversion`. Two functions returned a wrong result without
  a message: `map_array_to_gamma` with a negative `tau_eval` returned a
  complex γ (|Im| up to 3.4e57), and `drt_display` with a column τ and a
  row γ of 774 values returned a 774 × 774 matrix. Now numeric options and
  arguments that pass their range check are used as double, and complex
  values are refused: `lambda`, `coeff_value` and an explicit `tau_grid`
  (`fit_drt`, `fit_bht`), `coeff` (`compute_epsilon`), `rho_grid`,
  `fold_count` and `penalty_orders` (`select_lambda_cv`), `gamma_target`,
  `peak_count` and `max_iterations` (`fit_gaussian_peaks`; `max_iterations`
  must be a positive integer), and the numeric arguments of `assemble_A`,
  `assemble_penalty` and `map_array_to_gamma`. `lambda = single(1e-3)`
  gives the fit of `double(single(1e-3))` bit for bit, and a single
  `rho_grid` or `fold_count = int32(5)` the selection of the double value.
  `progress_fn` must be empty or a function handle (`fit_bht`,
  `select_lambda_cv`, `sample_drt_posterior`); `shape_control`, `rbf_type`
  and a `tau_grid` policy must be text; `sample_drt_posterior` needs a
  `fit_drt` result (`DRTtools:InvalidSamplingOptions`).
  `map_array_to_gamma` refuses a `tau_eval` or `tau_basis` that is not
  real, finite and positive (`DRTtools:InvalidDRTCoefficients`), and
  `drt_display` returns γ in the shape of τ when the two are vectors of one
  length, and refuses vectors of different lengths
  (`DRTtools:InvalidDRTType`). Each refusal uses the identifier the
  function already had for a bad value of that option, and its message
  names the argument. The `try`/`catch` around the fold solves of
  `select_lambda_cv` and around `fminunc` in `fit_bht` now keep only a
  numerical failure (an objective that is not finite at the start, a
  matrix that is not positive definite) as a failed candidate and raise
  every other error. Results for arguments that were accepted before do
  not change.
- **`read_eis_file` reads the columns that the header names.** It took the
  first three numeric columns as frequency, Z′ and Z″ whatever the header
  called them, without a message. The 21-point `quickstart_two_rc` spectrum
  (first point 10 kHz, 5.001266 − 0.159781i Ω) read with the header
  `freq,imag,real` as 21 points with Z′ and Z″ swapped (first point
  −0.159781 + 5.001266i Ω); with `freq,Zmod,Phase,Zre,Zim` as |Z| and the
  phase (5.003818 − 1.829875i); and with the pandas index column
  `,Freq,Real,Imag` as 20 points with the row index as frequency (first
  point 1 Hz, 5623.413252 + 5.004004i). Now the column-name row (the last
  non-comment line before the data) is split with the delimiter of the data
  and its names are compared in lower case, without quotes, a trailing unit
  (`(Hz)`, `[Ohm]`, `/ Hz`, `_hz`, `_ohm`) or a leading sign (`-`, `minus`,
  `negative`). A row that names one column each of frequency, Z′ and Z″
  selects those columns in any order and among any others, as in
  pyDRTtools; the three files above now read exactly as the sample. A row
  that names fewer reads the first three columns as before, unless a name
  contradicts them (e.g. `Zre, freq, X`, or Z′ named twice), which raises
  `DRTtools:AmbiguousColumns` with the names and their columns. Files
  without a column-name row, all bundled samples and the DRTtools exports
  read as before. `info.columns` gives the three columns read.
- **`read_eis_file` takes the frequency unit from the frequency column and
  refuses a unit it does not know.** It looked for the unit keywords in
  every header and comment line, and "omega" was one of them, so the ohm
  unit of the impedance columns made the frequencies rad/s: the
  `quickstart_two_rc` spectrum (first point 10 kHz) read with the header
  `f, Z'/Omega, Z''/Omega` or `Frequency, Z' (\Omega cm^2), Z'' (\Omega
  cm^2)` started at 1591.55 Hz, and `f/Hz, Z'/Omega, Z''/Omega` raised
  `DRTtools:ImportConventionConflict` ("Hz and rad/s"). Only Hz and rad/s
  were known, so `freq (kHz)`, `freq / mHz` and `f / MHz` were read as Hz,
  a factor 1000 or 1e6 off, without a message. Now only the frequency
  column of the column-name row names the unit (its unit in brackets, after
  a slash or after the last underscore): Hz or hertz is Hz; rad/s, rad s^-1
  or rad s-1, or the names `omega` and `angular frequency` without a unit,
  is rad/s; any other unit (kHz, mHz, MHz, 1/s, ...) raises
  `DRTtools:UnsupportedFrequencyUnit`, which names the column and the unit,
  as pyDRTtools refuses a frequency column that is not in Hz. The units of
  the other columns mean ohm. In comment lines "Hz", "hertz", "rad/s" and
  "angular frequency" still name the unit, the bare word "omega" no longer.
  The three headers above now read as Hz, starting at 10 kHz; files
  without a column-name row, MAT files, all bundled samples and the
  DRTtools exports read as before.
- **`read_eis_file` reads a MAT file exactly whatever the class of its
  vectors.** It joined `freq`, `Z_prime` and `Z_double_prime` before
  converting them to double, and the join gives all three the integer or
  single class of one. With an `int32` `freq` the spectrum `5 + 20/(1 +
  iω·0.002)` Ω read as Z = 5, 5, 5 − 1i, 5 − 1i, ... (largest error
  0.5675 Ω); with a `uint32` `freq` the negative Z″ was clipped to 0 as
  well, so a spectrum in milliohm with integer frequencies became all
  zeros; a `single` `freq` rounded Z to single (error 9.5e-7 Ω). There was
  no message. Each vector is now converted on its own, so Z equals
  `complex(Z_prime, Z_double_prime)` and `freq` its double value for any
  real numeric class. A file that MATLAB cannot read as a MAT file (e.g. a
  text file named `.mat`) raises `DRTtools:MalformedMatFile` with the file
  name and MATLAB's message instead of `MATLAB:whos:notValidMatFile`. The
  bundled MAT samples read as before.
- **`read_eis_file` refuses a DRT export instead of reading τ as the
  frequency.** It recognised a DRTtools export by its `# software_version:`
  line but read any table of three or more columns as frequency, Z′ and Z″,
  so the DRT export chosen in place of the data in the Import dialog gave a
  spectrum that could be fitted: for the `quickstart_two_rc` fit (λ = 1e-3),
  the Bayesian export read as 274 points from f = 1.256e-5 Hz (τ) with
  Z = 7.178e-22 + 6.152e-6i Ω (γ columns), and the BHT export likewise
  (Z = 6.818e-5 − 3.956e-5i Ω). The simple export, with two columns, was
  refused only by `DRTtools:MalformedTextInput` with a message about the
  number format. In a file with a `# software_version:` line the
  column-name row must now begin with `observation_frequency_hz`, as in a
  fitted-EIS export, or name the frequency, Z′ and Z″ once each; otherwise
  `DRTtools:NotASpectrum` says that the file is the export of a DRT, quotes
  its first column names and asks for the measured data or a fitted-EIS
  export, and the GUI shows it in the Import Error dialog and keeps the
  data and the result. Every `export_drt` file (simple, Bayesian, BHT,
  peaks; fine or measurement rows; any display type) is refused; the
  `export_fit_eis` files of a fit and of a BHT result and all other files
  read as before.
- **`read_eis_file` reads files with title lines, trailing delimiters,
  empty rows and placeholder rows.** It took every line that starts like a
  number for a data line and required every token of it to be a number, and
  it checked that Z′ and Z″ are finite before it dropped the rows with a
  bad frequency. The 21 points of `quickstart_two_rc` with a comma or a
  semicolon at the end of each row, with the empty rows `,,` after the data,
  after a title `10 mV amplitude` or after a date line
  `2026-11-19 10:23 EIS run 3` above the column names were refused with
  `DRTtools:MalformedTextInput` (the date line made the column-name row
  "line 2 inside the data block"); with a placeholder row `NaN,NaN,NaN` before
  or `0,NaN,NaN` after the data they were refused with
  `DRTtools:InvalidImpedanceColumns`, although rows with a non-positive
  frequency are documented to be dropped. Written with decimal commas and
  `, ` between the columns, they were read without a message as 17 points
  of nonsense (Z = 5 + 1.27e13i Ω, the last four rows dropped). The data
  block is now, for each of the five formats, the rows of at least three
  numbers at the end of the file; the format with the longest block wins,
  and the text lines before it are header lines even if they start with a
  digit (`19.11.2026`, `3-electrode cell, 25 C`). An empty last field is
  dropped, a line of delimiters only is skipped like a blank line, and all
  data rows must have the same number of columns, otherwise
  `DRTtools:MalformedTextInput` names the first line that differs and both
  counts (so the decimal-comma file is refused). Rows with a non-finite or
  non-positive frequency are dropped and listed in `info.removed_rows`
  first, and Z′ and Z″ must be finite on the rows that remain. All seven
  files above read the 21 points (placeholder rows listed as removed rows 1
  and 22); the bundled samples, and every file that read before with the
  same number of columns in each row, read as before.
- **`drttools_plot` draws the model and the residuals at their own
  frequencies, whatever the order of the data.** `fit_drt` and `fit_bht`
  sort the data by descending frequency, so `Z_fit`, `residual` and the BHT
  series are in that order, but `drttools_plot` drew them against
  `result.freq` as given. For `quickstart_two_rc` in ascending order (λ =
  1e-3) the model line of the `re` view was up to 28.33 Ω from the model at
  the same frequency (5.574 Ω in `im`), and the `residual_re` points up to
  0.5856 Ω from the residual at their frequency, where the largest residual
  is 0.79 Ω. The window sorts on import and was not affected; scripts were.
  A constant spectrum with a fit failed in the Nyquist view with
  `MATLAB:hg:shaped_arrays:TickPredicate` (also from the EIS Data tab of
  the window), because the span of data and model was of round-off size,
  not zero. After an invalid DRT type the axes were left cleared with hold
  on. Every series of a fit, a BHT result or a posterior is now drawn
  against the frequencies of that result and the measured points against
  `result.freq` with `result.Z` as given; the difference above is 0. Before
  the axes are cleared, `freq` and `Z` must be vectors of one length and
  the frequencies of a fit or BHT result must be the sorted `freq` (relative
  tolerance 1e-12), otherwise `DRTtools:InvalidPlotData`; an invalid view or
  DRT type is refused with the axes untouched, and the hold state of the
  axes is restored on every exit. A Nyquist span below 1e-9 of the largest
  |Z| counts as zero, so a constant spectrum draws in every view.
- **The exports refuse a target they cannot honour and incomplete option
  structs, and leave nothing behind.** `export_drt` and `export_fit_eis`
  write a temporary file next to the target and move it over the target
  with the force flag. A write-protected file was replaced (its first line
  became `# software_version: 2.1.1`); a folder as target gave no error
  and left a temporary `tp….tmp` file in the folder; the file name 123 gave
  no error and wrote a file named `{` (char(123)) in the current folder.
  An `import_info` with only `source` or a `posterior` with only
  `tau_fine` failed with `MATLAB:nonExistentField` (`Unrecognized field
  name "frequency_unit"`, `"seed"`). Now, before anything is written, a
  file name that is not a nonempty character row or string scalar, a
  folder and an existing write-protected file are refused with
  `DRTtools:ExportFailed` (the message says that the file is
  write-protected), and an `import_info`, `selection` or `posterior`
  without a field the export reads with `DRTtools:InvalidExportOptions`,
  which names the struct and the missing fields; extra fields are allowed.
  The existing file stays untouched and no temporary file is left. A
  target in a missing folder or held open by another program fails as
  before, and exports with complete structs are byte-identical.

### Changed

- **Noise on a closed arc no longer raises the open-tail warning.**
  `fit_drt` set `diagnostics.open_tail` and warned with
  `DRTtools:OpenLowFrequencyTail` (also in the GUI status line) when −Z″
  rose over the three lowest frequencies. Three values that are only noise
  are in rising order one time in six. On a closed ZARC (R∞ = 10 Ω,
  R = 50 Ω, τ = 0.01 s, φ = 0.8, 81 points from 1 MHz to 10 mHz, −Z″ at the
  three lowest frequencies 0.188, 0.157 and 0.130 Ω), 100 seeded spectra
  with noise of 0.05, 0.17 and 0.56 Ω (the last two are the σ_noise of the
  bundled `zarc_data` and `data_ZARC`) gave the warning in 5, 13 and 18
  fits. The rise now has to be significant: the least-squares slope of −Z″
  against ln(1/f) over the lowest decade (at least 5 points) must be
  positive and above 3 times its standard error. The phase rule (below
  −40° at f_min) and the warning text stay. The same 300 spectra now give
  no warning; `LIB_data`, `LIB_data_2` and `data_LIB` (slope 59, 20 and 38
  standard errors) and a Warburg tail are still flagged, `zarc_data` and
  `negami_data` are not.
- **A BHT σ_λ that the data do not bound is reported at the search limit,
  the same for every series resistance.** `fit_bht` kept the best of its 8
  starts. On many spectra the negative log marginal likelihood (NMLL) keeps
  falling as σ_λ grows (the derivative prior switches off) and is flat
  there to 1e-8, so each start stopped somewhere on this plateau and the
  winner was decided by differences of 1e-9. σ_λ, `lambda_derivative_*` and
  the boundary warning were therefore arbitrary, and a series resistance,
  which the restricted likelihood removes exactly, changed them through
  round-off. On one 5 Ω, 20 ms arc (51 points, 0.01 Ω noise), R∞ = 0, 5,
  500 and 5e4 Ω gave σ_λ,re = 8.50e5, 4.40e4, 8.35e5 and 4.44e4, with σ_n,
  σ_β and the scores equal to 5 and 6 digits; `LIB_data` ended at the
  bound with `DRTtools:BHTHyperparameterBoundary`, `data_LIB` on the
  plateau without it (σ_λ,re = 998). After the best start, `fit_bht` now
  fits again with σ_λ fixed at the upper limit of the search and σ_n, σ_β
  free; if this NMLL is not higher, the limit fit is the result and the new
  field `sigma_lambda_at_limit` of the part (`sigma_lambda_at_limit_re`,
  `_im` of the result) is true: the identity prior alone regularizes. The
  four series resistances now give the same θ to 1e-6 (σ_λ,re = 2.74e7)
  and both parts of `LIB_data` and `data_LIB` are at the limit.
  `BHTHyperparameterBoundary` no longer warns for this case; it still warns
  for σ_n or σ_β at a bound or σ_λ at the lower one, and names which. `nmll`
  is that of the fit returned. Both penalty orders and `legacy_prior`
  follow the rule. Spectra that bound σ_λ (`zarc_data`, `data_ZARC`,
  `negami_data`) are unchanged, and the scores of the bundled samples move
  by at most 7e-7.
- **A weighted fit no longer depends on the impedance unit or on a constant
  weight.** With `weights`, `fit_drt` divided the rows by the given standard
  deviations and kept λ, so the data term became dimensionless while the
  penalty stayed in Ω², and λ meant something else in every unit and for
  every constant factor of the weights. On two ZARCs of 90 Ω (71 points,
  0.5 % noise, λ = 1e-3), `weights = 'relative'` gave R_p/s = 82.15, 81.78
  and 0.14 for the spectrum multiplied by 1e-3, 1 and 1e3 (in the last
  the DRT went into R∞/s = 13.79, without a message), and a constant std of
  0.05 Ω, which cannot change a least-squares fit, turned the 5 maxima of
  the unweighted DRT into 9: it was the unweighted fit at λ = 2.5e-6. The
  weights are now relative: the fit scales the given std so that the mean
  square of the weights 1/std is 1. With relative weights the three units
  now give R_p/s = 80.96, R∞/s = 10.05 and 4 maxima; a constant std gives
  exactly the unweighted fit (R_p = 81.39, 5 maxima), and per-frequency std
  times any constant give the same fit. **Weighted fits at a given λ change**;
  unweighted fits are identical. `sigma_noise` stays a dimensionless
  multiplier of the given std (with a scalar weight w, the unweighted value
  divided by w), and `fit.weights` stores the option as given.
  `select_lambda_cv` whitens its rows the same way, so its λ with weights
  changes too (with a scalar weight it is the unweighted λ) and
  `sel.fit_options` still reproduces the selected fit in `fit_drt`.
- **A minimum-mean CV choice on the smallest ρ falls back to the one-SE
  choice.** On spectra with an inductive high-frequency end or an open
  low-frequency tail the mean CV score keeps falling as ρ decreases, so
  `rule = 'minimum_mean'` (GUI: Automatic: min CV) landed on the first ρ of
  the grid, with a DRT that oscillates and a Bayesian run that barely moves.
  The new option `fallback_on_boundary` of `select_lambda_cv`, `'auto'` by
  default (`true` means the same), then makes the choice again from the same
  scores by `'one_standard_error'` and uses it, with its penalty order, when
  its ρ is larger; no fold is refitted. `sel.rule` keeps the requested rule,
  the new fields `sel.rule_applied` and `sel.fallback` record the rule used
  and the fallback, and `DRTtools:SelectionFallback` (naming both ρ)
  replaces `DRTtools:SelectionAtGridBoundary`. A one-SE choice on the first
  ρ as well, a choice on the last ρ, an interior minimum and
  `fallback_on_boundary = false` are unchanged. With the GUI settings
  (Gaussian, orders 1 and 2), λ goes from 7.19e-8 to 2.27e-3 on
  `data_1.csv` of the pyDRTtools tutorial, from 7.19e-8 to 2.27e-2 on
  LIB_data, from 7.02e-8 to 2.22e-3 on LIB_data_2 and from 1.78e-6 to
  1.78e-2 on zarc_data, all 2nd order. The GUI status line reads "minimum-mean
  CV at the lower end of the search, one-SE choice used" in place of
  "BOUNDARY", the plot title says the same, and the export header gains
  `selection_rule_applied` and `selection_fallback`. The
  `DRTtools:HMCChainStuck` message now suggests "a larger lambda (or
  Automatic: one-SE CV)".
- **The GUI window can be resized and maximized.** It was fixed at its
  start-up size (`Resize` off), so the maximize button did nothing and
  `WindowState = 'maximized'` raised an error. The settings column now keeps
  its width and stays at the top left, and the view tabs and the plot card
  take the rest of the window; fonts, control heights and the plot margins
  do not change. The start-up size, where the layout is as before, is the
  smallest: a smaller window is set back to it. A resize during a run moves
  the controls and leaves the run going.
- **The BHT names the penalty it cannot use.** `fit_bht` supports the 1st-
  and 2nd-order penalties only. With `'0th-order L2'` (which the GUI
  derivative menu offers) it raised `DRTtools:InvalidBHTOptions` with a
  message listing six options; it now checks `penalty_type` first and says
  "The Hilbert transform needs penalty_type '1st-order L2' or '2nd-order
  L2'; got '0th-order L2'.", which the "BHT Fit Failed" dialog shows. The
  message for the other options no longer lists `penalty_type`.
- **Edge-peak rule.** `diagnostics.pinned` and `DRTtools:GridEdgePeak` now
  need a prominence of at least 5 % of max γ (was 1 %), and a peak counts as
  near the grid end within min(2·FWHM, a quarter of the grid span in ln τ)
  of the first or last node (was 2·FWHM, strictly within), as in pyDRTtools.
  `diagnostics.peaks` still lists the maxima down to 1 % prominence; those
  below 5 % are never pinned.
- **Export header: noise and weights.** For a `fit_drt` result the header
  has two more lines after the λ lines, `# sigma_noise: <value>` and
  `# weights: none | relative | scalar <value> | per-frequency (<N> values)`.
  `fit_drt` keeps the option in the new result field `weights` (a
  per-frequency vector in the sorted order of `freq`).
- **Closed-form 0th-order penalty.** `drt_kernels` gives the L2 Gram
  integral ip0(b) = ∫φ(z)φ(z − b)dz of every RBF in closed form, next to
  ip1 and ip2 (ip1 = −ip0″, ip2 = −ip1″). `assemble_penalty` uses it for
  `'0th-order L2'` instead of adaptive quadrature: the Gram matrix is exact
  to round-off rather than to the quadrature tolerance, and no longer calls
  `integral`.
- **The Custom range has at least one point per decade and at most 2000
  nodes, as in pyDRTtools.** `make_tau_grid` and the Custom fields of the
  τ-grid row took any positive points per decade and any number of nodes.
  From 1e-6 to 100 s, 0.5 points per decade gave a grid of 5 nodes and 0.01
  one of 2, with no error; 1000 per decade gave 8001 nodes, and 1e-300 to
  1e300 s at 1000 per decade 600001. A fit on 1601 nodes takes 3 s, one on
  2801 nodes did not finish in 9 minutes, and a simple fit cannot be
  cancelled. Fewer than 1 point per decade now raises
  `DRTtools:InvalidTauGridPolicy` ("custom_range needs at least 1 point per
  decade; got 0.5."), and so does a grid of more than 2000 nodes
  ("custom_range would have 8001 nodes; at most 2000 are allowed. Narrow the
  range or lower the points per decade."), checked before the grid is
  built. In the window both open the "Invalid Relaxation-Time Grid" dialog
  and the fields show the previous range again; the proposed range lowers
  its density on very dense data to stay within 2000 nodes. 1e-7 to 1e3 s at
  199 per decade (1991 nodes) is accepted. An explicit `tau_grid` vector is
  not limited.
- **DRTtools uses the words of pyDRTtools for the derivative orders, the
  score axis and a mostly positive imaginary column.** `'0th-order'`,
  `'1st-order'` and `'2nd-order'`, the entries of the Derivative Order menu
  of both windows and values of `der_used` in pyDRTtools, raised
  `DRTtools:InvalidFitOptions` as `penalty_type` of `fit_drt` (only `'1st
  order'` and `'1st-order L2'` were accepted); `fit_drt`, `fit_bht` and
  `select_lambda_cv` now read them as `'0th-order L2'`, `'1st-order L2'` and
  `'2nd-order L2'` and give the same results. The EIS Scores view labelled
  its axis "Score (%)"; it now reads "Score / %", as every other axis of both
  tools does. A file without a header that stores −Z″ (`quickstart_two_rc`
  written as f, Z′, −Z″) was read as Z″ of the wrong sign with all 21
  imaginary values positive, and neither `read_eis_file` nor the window said
  anything; pyDRTtools warns. `read_eis_file` now warns with
  `DRTtools:PositiveImaginaryColumn` ("Most imaginary values are positive;
  DRTtools expects Z'' with capacitive arcs negative. If the file stores
  -Z'', read it with imaginary_convention = 'negative_Z_double_prime'.")
  when more than half of the non-zero imaginary values are positive after
  the convention is applied, and sets the new field
  `info.mostly_positive_imaginary`. The window adds to the status line of
  the import "Most imaginary values are positive: if the file stores -Z'',
  choose "-Z'' (positive Nyquist convention)" in Imaginary Column." The data
  are imported all the same; no bundled sample raises the warning.
- `HMC_exact` takes an optional stuck-chain limit (10th argument) and
  returns a third output, `stats`, with the accepted transitions and the
  number of capped trajectories.
- The version is 2.1.1 in `VERSION`, `Contents.m`, `CITATION.cff`, the README,
  the user guide and the LaTeX manual. Fits and exports record
  `software_version: 2.1.1`.
- **Documentation catches up with these changes.** The LaTeX manual now
  describes the Imaginary Column menu and the header keywords for the
  imaginary column, the resizable window, the version in the window title,
  a second call of `DRTtools`, the lower-end fallback of min CV, the
  stuck-chain error, the BHT message for the 0th order, the edge-peak rule,
  the noise estimate with a fitted inductance, and the `sigma_noise`,
  `weights` and selection lines of the export header. The user guide says
  what a second call of `DRTtools` does (section 1) and how fitting the
  inductance moves the automatic choice of λ on `data_1.csv` (section 6.3);
  section 16 adds the "τ grid extension / decades" field of pyDRTtools and a
  subsection 16.3 on how the two tools read a file header (sign of the
  imaginary column, frequency unit, an explicit choice against the header,
  MAT files). In `help fit_drt` the note on the pyDRTtools spellings now
  follows the list of options.
- **The documentation states what the code gives.** The R∞ table of the
  user guide (section 16.1) and the manual compares DRTtools with
  pyDRTtools on `data_1.csv` (`data_LIB.csv`), λ = 1e-3. Its DRTtools column
  predated the `lsqnonneg` solve: five of its seven values (0.1113779914,
  0.1113754358, 0.1113764118, 0.1109998938, 0.1113764971 Ω) were not what
  `fit_drt` gives (0.1113779918, 0.1113754359, 0.1113764122, 0.1109998939,
  0.1113765029 Ω, the values of pyDRTtools), the text claimed only that γ
  agrees within 0.15 % of its maximum, and the noise estimate with L was
  given as 1.17e-4 Ω (also in section 6.3) where `fit_drt` gives 1.164e-4.
  The column now holds the measured values, R∞ agrees to 1e-9 Ω or better
  and the noise estimate to the digits shown (5.71e-4 Ω without L and
  1.16e-4 Ω with it, in both). `help fit_bht`, the user guide (sections 9.1
  and 15) and the 2.1.0 entry of this file promised score parity with
  pyDRTtools for `legacy_prior = true`; on a ZARC spectrum with L (41
  points) the two tools agree at their defaults (s_HD 0.5833 and 0.5867),
  `legacy_prior = true` alone gives 0.5842 and 0.5867, and the
  `legacy_prior=True` of pyDRTtools (s_res_re [0.8537 1 1], s_HD 0.7034 and
  0.6203, L = 6.475e-6 H) needs `legacy_prior`, `inductance` and
  `published_noise_assignment` all true. These places now say so, and
  section 16.2 has a row "BHT prior on R∞ and L". The README said of
  `disp(bht.out_scores)` "scores near 1: KK-consistent data", but the
  quick-start sample gives s_mu 0.9995 and 0.9948, s_HD 0.3695 and 0.2331,
  s_JSD 0.5239 and 0.3354; the comment, and the same one in
  `examples/quickstart.m`, now says that s_mu is near 1 and s_HD and s_JSD
  are stricter. `tests/golden/README.md` said that a second
  run of `make_goldens` reproduces every file bit for bit; that holds on
  the machine that generated them, while another machine (Windows, R2026b)
  gives the forward model within 3e-15, fits within 1.2e-10, selection within 1.3e-9, the BHT within
  9.3e-7 and the Bayesian band edges of the 2.0.10 chain within 2 to 7.5 %;
  it now says so. In `CITATION.cff` the third author of the 2015 article
  (preferred citation) is Chi Chen, not Changyong Chen; the software author
  list is unchanged. `help fit_gaussian_peaks` and section 14 of the user
  guide now say that `DRTtools:NoPositivePeakResidual` is an error when γ
  has no positive value (no first peak) and a warning after a later peak, as
  the code does; section 14 also lists `DRTtools:InvalidOptions`. The note
  on the pyDRTtools spellings in `help fit_bht` follows the list of options,
  and the help of `compute_epsilon` and a comment of `validate_eis` are
  corrected. Unused code goes: the default of `rbf_type` in the private
  `display_tau_grid` and two statements of `select_lambda_cv` that could
  not act; results do not change. `tests/test_docs.m` checks the R∞ table
  against `fit_drt` to 5e-10 Ω and the claim of the README quick start.
- `setup_drttools` adds the DRTtools folder as well as `src/` to the path,
  so `DRTtools` and `help Contents` work from any folder (before, `which
  DRTtools` was empty there and `help Contents` showed a Contents of
  MATLAB); `tests/test_docs.m` checks it.
- The user manual is rebuilt as `docs/DRTtools_2.1.1_User_Manual.pdf` and
  replaces `docs/DRTtools_2.1.0_User_Manual.pdf`.
- The window pictures of the README, the user guide and the manual show the
  2.1.1 window after a simple fit of `quickstart_two_rc.csv`; in the manual's
  Settings figure the Imaginary Column row is B and the rows below it move
  down one letter (C to I).
- **No tracked file is executable any more.** Ten files (`DRTtools.fig`,
  `DRTtools.m`, `LICENSE`, `README.md`, `import file samples/text
  files/LIB_data.txt` and five files of `src/`) were tracked with mode
  100755, a leftover of the legacy copy. Windows has no executable bit, so
  in a checkout with `core.filemode = true` `git status` listed all ten as
  modified (old mode 100755, new mode 100644) and was never clean. All
  tracked files now have mode 100644; their contents are unchanged.
  `tests/test_docs.m` checks that `git ls-files -s` lists no file with mode
  100755.
- `tests/test_fit_drt.m` reads the expected version from `VERSION` instead of
  a hard-coded string.

### Added

- **GUI: Imaginary Column menu.** A row of the Settings card below Data File
  sets `imaginary_convention` of `read_eis_file` for the import: "Auto (from
  header)" (the default, as before), "Z'' (signed)" or "-Z'' (positive
  Nyquist convention)". A file without a header that stores −Z″, which Auto
  reads as Z″ of the wrong sign, can now be imported correctly. A new choice
  imports the loaded file again and clears the result, as any import does;
  if the choice contradicts the file's header, the "Import Error" dialog
  shows `DRTtools:ImportConventionConflict` and the menu, the data and the
  result stay as they were. The convention used is written to the export
  header as before. The settings column is 0.7 cm wider (9.9 cm, or as wide
  as its longest menu entry needs) so that the entries fit, and the window
  opens wider by as much; the plot card keeps its size. The sidebar rows are 0.74 cm apart instead of 0.78 cm, so that the
  start-up height is unchanged.
- **GUI: version in the window title.** The title is "DRTtools 2.1.1", read
  from `VERSION`, instead of "DRTtools".
- **pyDRTtools spellings of option values.** `rbf_type` accepts `'PWL'` and
  `'Inverse Quadratic'`; `penalty_type` accepts `'0th order'` (and
  `'zeroth order'`), `'1st order'` and `'2nd order'`; `tau_grid` and the
  `mode` of `make_tau_grid` accept `'1/f'`, `'1/(2pi f)'` and `'1/(2πf)'`.
  They are taken as `'Piecewise linear'`, `'Inverse quadratic'`,
  `'0th-order L2'`, `'1st-order L2'`, `'2nd-order L2'`,
  `'reciprocal_frequency'` and `'characteristic_time'` by `fit_drt`,
  `fit_bht`, `select_lambda_cv` (in `fit_opts`), `make_tau_grid`,
  `drt_kernels`, `compute_epsilon`, `assemble_A`, `assemble_penalty` and
  `map_array_to_gamma`. Matching is exact, and results store the DRTtools
  value, so exports and the GUI are unchanged. The errors for an unknown
  `rbf_type`, tau-grid policy or BHT `penalty_type` still list the DRTtools
  values and add a sentence naming the pyDRTtools spellings. Option names
  are not aliased, and `'coefficient identity'` is still refused.
- **Documentation: DRTtools and pyDRTtools.** A new section 16 of the user
  guide, also in the LaTeX manual, lists what the two tools share (model,
  bases, penalties, fit results, start-up settings, peak and edge-peak rules,
  option values) and where they differ by design (option names and API
  defaults, λ selection and its lower-end fallback, the penalty order under
  automatic selection, Bayesian chains, credible level, BHT penalties, the
  range of the plotted DRT, peak fits, weights, and the features only one of
  them has). Limitations is now section 17.

### Removed

- `docs/DRTtools_2.1.0_LaTeX_source.zip`, a copy of `docs/latex/`.

## [2.1.0] - 2026-11-15

DRTtools 2.1.0 is the legacy DRTtools code base (1.x) with the scientific
results of 2.0.10 ported onto it in a small form. The legacy GUI layout file
`DRTtools.fig` and the option names are kept. The sections below are:

- **Fixed:** defects of the legacy version.
- **Changed:** deliberate differences from 2.0.10, and interface and GUI
  changes from the legacy version.
- **Added:** what is new against the legacy version.
- **Removed:** files, functions and options that are gone.

[`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) documents the current behaviour.

### Fixed

**Import**

- GUI import no longer writes to the selected `.txt` file. The legacy code
  rewrote it in place twice, which could corrupt the file and broke
  comma-space-delimited data.
- MAT files may store `freq`, `Z_prime` and `Z_double_prime` as row or column
  vectors (row vectors used to give garbage).
- Rows with a non-positive or non-finite frequency are dropped and reported
  (the legacy code removed only f = 0). The data are sorted fully by
  frequency (the legacy code compared only the end points), duplicate
  frequencies are rejected, and import errors are shown in a dialog.
- The "discard" inductance option removes only the contiguous run of Z″ > 0
  points at the high-frequency end. It used to remove every Z″ > 0 point,
  including noisy low-frequency ones. If fewer than 10 points would remain,
  it shows an error and keeps the data.
- The GUI starts on macOS and Linux: it calls `setup_drttools` (the legacy
  code added the Windows-only path `'\src'`).

**Relaxation-time grid and matrices**

- **Grid pinning is reported.** The legacy basis grid τ = 1/f, still the
  default, has its first node 1/f_max log10(2π) ≈ 0.80 decade slower than the
  fastest measurable time 1/(2πf_max). A nonnegative basis cannot place a
  maximum outside its nodes, so a relaxation in that gap is drawn at the grid
  floor, for any λ. The legacy tool did not say so; every fit now reports the
  grid margins and flags peaks at the grid edge (see Added), and a custom τ
  range can reach past the measured window.
- Piecewise-linear forward columns are the exact integrals of the hat
  functions. The legacy code lumped each hat to ½·K(τ_m)·(h_left + h_right),
  which is O(h²) wrong and off by more than 300 % on coarse irregular grids.
- RBF forward columns use a fixed 2000-node Gauss–Legendre rule with
  kernel-specific tail bounds (z = tan θ for the Inverse quadratic tail). The
  legacy code ran one adaptive `integral` per matrix entry, and its Toeplitz
  shortcut applied only to log-uniform square grids. Debye factors are
  evaluated without overflow, so extreme ωτ give finite entries.
- **C4 and C6 Matérn penalties are 9 and 225 times smaller.** The legacy code
  omitted the normalization of φ, so λ did not mean the same for every
  kernel. To reuse a legacy λ with these kernels, multiply it by 9 (C4) or
  225 (C6).
- **Piecewise-linear penalties are exact finite-element matrices.** Order 1
  is Σ(Δγ)²/h, where the legacy code used Σ(Δγ)²/h², so the effective λ
  depended on the grid density. On a uniform legacy grid, a legacy λ
  corresponds to λ/h here.
- ε comes from the mean ln-spacing of the basis nodes, not of the measured
  frequencies, so it is right on custom and extended grids
  (`compute_epsilon`).
- `map_array_to_gamma` evaluates piecewise-linear coefficients as the hat
  interpolant; the legacy function returned only the nodal values.

**DRT fit**

- A failed solve is an error (`DRTtools:FitSolverFailed`). The legacy GUI
  ignored the solver's exit flag and plotted and exported the failure.
- L is not fitted without `inductance` or for `'Re Data'`, and R∞ is not
  fitted for `'Im Data'`: the data cannot identify them. The legacy code
  still exported their values and left the posterior precision singular.
- The noise σ uses the effective degrees of freedom of the regularized fit,
  n − 2·tr(S) + tr(S′S). The legacy `std(res)` was demeaned and used n − 1.
- **The noise σ excludes the regularization bias.** The residual at the
  chosen λ also holds the smoothing bias, which dominates on low-noise
  spectra and inflated every Bayesian band (exact `quickstart_two_rc.csv` at
  λ = 1e-2 on [1e-7, 100] s: σ = 0.505 Ω, 99 % of the RSS bias). `fit_drt`
  now also fits a nonnegative reference at λ_ref = min(λ, 1e-6·ΣA²/tr(M))
  and takes the smaller estimate, floored at 1e-6·rms(b): 0.057 Ω there,
  0.56 Ω unchanged on the noisy `data_ZARC.csv`. λ itself is unchanged in the
  MAP and the posterior precision. σ is never larger than in 2.0.10; it
  matches 2.0.10 where the residual is noise.
- γ is reported on a grid that covers the basis ±3/ε with 10 points per basis
  interval. The legacy grid (±0.5 decade around the data) clipped an extended
  basis.

**Bayesian bands**

- **L and R∞ are fixed at their MAP estimates; only γ is sampled.** 2.0.10
  and earlier 2.1.0 builds sampled L, R∞ and γ jointly. Basis functions
  faster than the measured window act as a series resistance, so the
  posterior moved R∞ into them: on `quickstart_two_rc.csv` on
  [1e-7, 100] s, R∞ fell from 4.7 to 0.35 Ω and the mean DRT showed a
  0.8 Ω fast plateau and 10 Ω of spurious polarization. Joint sampling can
  no longer be selected. The conditioning is exact, given `fit.x(1:2)`
  (r = P(S,:)·m − P(S,F)·x_F); the legacy `mu(3:end)` slice conditioned on
  the unconstrained R∞ (7.2 Ω on that spectrum, against a MAP of 4.69 Ω) and
  put the band below the MAP peak. The returned draws hold L and R∞
  constant. The Bayesian 2.0.10 goldens (joint bands) are no longer the
  reference for the band width.
- **The bands are quantiles of γ(τ).** Each draw is mapped to γ before the
  pointwise quantiles are taken. The legacy code took quantiles of each
  coefficient and mapped those, which is not a quantile of γ and gave too
  wide a band.
- `HMC_exact` factors the precision through an equilibrated Cholesky, so
  poorly scaled posteriors (small λ, mixed units of L, R∞ and γ) no longer
  fail. A trajectory that ends outside the constraints is a self-transition;
  the legacy code retried until it was feasible, which biases the sample.
  Each trajectory has a reflection cap (the legacy loop could hang), draws
  are checked in physical coordinates, and it never returns NaN (the legacy
  GUI then crashed).
- Burn-in is half of the transitions (the legacy code discarded a fixed 499,
  so a 99 % band could rest on about 500 draws). The GUI needs 4000 to 40000
  samples (it accepted 1000 or more), with a default of 20000 (was 2000).
- Runs are reproducible: the RNG is seeded (seed 0, `twister`) and the
  caller's RNG state is restored.

**Bayesian Hilbert transform**

- **Restricted likelihood.** R∞ and L have a flat prior; the marginal
  likelihood of the hyperparameters is taken on the orthogonal complement of
  their columns. The legacy code put the prior I/σ_β² on them too, which
  pulls R∞ and L toward zero and biases σ_n, σ_β, σ_λ and the residual score.
- The imaginary fit has the ωL column only with `inductance = true`; the
  legacy BHT always fitted L.
- The hyperparameter search is deterministic and bounded: ratios to RMS
  scales of the data and design (independent of the impedance unit), ±6
  decades through a tanh map, from `max_attempts` Halton starts, and the
  lowest negative log marginal likelihood wins. The legacy code drew random
  starts in absolute units and retried without limit (the GUI could hang),
  and σ_n → 0 made its Cholesky fail.
- Posterior solves use an equilibrated Cholesky factor instead of `inv`.
- The scores are reproducible (seeded RNG, caller's state restored). The
  residual score counts points on the band edge as inside (`<=`). The
  Jensen–Shannon score no longer needs the Statistics Toolbox (`mvnrnd`,
  `normpdf`) and always lies in [0, log 2]; the Hellinger score is evaluated
  in logs; the mean score returns 1 for two zero means instead of NaN.

**Gaussian peaks**

- Bounds apply to the physical parameters: height ≥ 0, μ within the τ range
  and σ ∈ [0.1·d, span of ln τ]. The legacy code bounded scaled multipliers;
  its position bound had the wrong sign for τ < 1 s, a peak at τ ≈ 1 s could
  not move, and σ could reach 0.
- Each new peak starts at the largest *positive* residual (the legacy code
  used the largest absolute one).
- `fmincon` SQP with an analytic gradient (the legacy code used finite
  differences); non-convergence warns (`DRTtools:PeakFitNotConverged`).
- The peak count is limited to min(10, floor(N_freq/3)).

**Export and display**

- The DRT export writes the plotted fine grid, or γ evaluated exactly at
  τ = 1/(2πf). The legacy export pchip-resampled the fine curve onto the
  measured frequencies and lost the part outside the window.
- L and R∞ that were not fitted are written as `L_henry_not_fitted, 0` and
  `R_inf_ohm_not_fitted, 0` (the legacy export always wrote them).
- Numbers use `%.17g` (was `%e`), column names carry units, and all six
  display types can be exported (was 4).
- The peak export has τ_peak, f_peak and one profile column per peak (was the
  parameters only).
- The legacy "g vs frequency" display used the wrong Jacobian, and its
  "gamma vs frequency" axis was 1/τ labelled as a frequency.
- The figure export copies only the plot's own legend (the legacy code
  created an empty legend when there was none), and a saved `.fig` opens
  visible.

### Changed

**Deliberate differences from 2.0.10**

- **Default grid.** The default τ grid is the legacy τ = 1/f
  (`'reciprocal_frequency'`). The 2.0.10 default `'extended_window'`
  (τ = 1/(2πf) continued one decade past each end) is removed; a custom
  range, or an explicit grid, gives a grid that reaches past the window.
- **BHT prior.** The restricted likelihood is the default, as in 2.0.10.
  The new option `legacy_prior = true` restores the published prior on R∞
  and L of the legacy DRTtools; it restores the prior, not the legacy
  search. pyDRTtools has the default prior of DRTtools; the BHT of
  pyDRTtools up to 2.3 needs `legacy_prior`, `inductance` and
  `published_noise_assignment` all true.
- **BHT residual bands.** The band of the real residual uses σ_n of the
  real fit, and the imaginary band that of the imaginary fit: the noise each
  residual actually contains. The published BHT, the legacy code and 2.0.10
  used the other part's σ_n. `published_noise_assignment = true` reproduces
  them (2.0.10 hyperparameters to 1e-6 relative, scores to 1e-7).
- **Cross-validation folds.** `select_lambda_cv` uses interleaved folds
  (every K-th frequency) by default. 2.0.10's contiguous blocks make each
  fold extrapolate over a whole band; on the noisy ZARC and LIB test spectra
  they give a standard error 2.5–4 times larger relative to the mean, which
  is what the one-SE rule relies on. `folds = 'blocked'` reproduces 2.0.10
  (scores to about 1e-8 relative).
- **Piecewise-linear 2nd-order penalty.** 2.0.10 rejected it. The 2nd
  derivative of a hat interpolant is not square-integrable, so the penalty is
  the discrete second difference, scaled as Σ 2·s_i²/(h_{i−1} + h_i) (s_i:
  the slope jump at node i). That is Σ(Δ²γ)²/h³ on a uniform grid, which
  converges to ∫γ″² under refinement.
- **Refusals became warnings.** Where 2.0.10 refused to run although the
  result would be right, 2.1.0 warns and continues:
  - an undefined noise scale (`DRTtools:NoiseScaleUndefined`; the fit is
    returned with `uncertainty_available = false`) and λ = 0 with a
    rank-deficient model (`DRTtools:FitNotIdentifiable`);
  - too few effective draws in a band tail
    (`DRTtools:LowEffectiveTailSupport`; 2.0.10 refused to report the band);
  - noise-free data in the BHT, and the BHT optimizer acceptance gates
    (`DRTtools:BHTNotConverged`, `DRTtools:BHTHyperparameterBoundary`);
  - the peak-fit KKT gate (`DRTtools:PeakFitNotConverged`);
  - resource budgets and forecasts, which blocked default Bayesian and BHT
    runs (BHT on more than 500 frequencies), are gone, as are the import
    size limits and the MAT-file trust prompt.
- **Automatic selection** searches λ and, optionally, the penalty order only.
  The kernel, shape and grid stay as chosen; 2.0.10's joint kernel × shape ×
  penalty search (about 715 fits in the GUI) is dropped, together with
  refinement, caches and out-of-fold predictions. The ρ grid is
  `logspace(-4,2,13)` everywhere (2.0.10's API used `logspace(-6,6,13)`). A
  failed candidate scores Inf.
- **Smaller results.** `fit_drt` returns about 25 documented fields (2.0.10:
  about 100). The function-space positivity certificate is dropped:
  nonnegative coefficients on nonnegative kernels already give γ ≥ 0, as in
  2.0.10's production fits. The noise σ counts as free the coefficients off
  their bound.
- **Function names and signatures.** `read_eis_file` returns
  `[freq, Z, info]` and raises errors (2.0.10 returned an ok flag, a message
  and a provenance struct). `select_lambda_cv`, `sample_drt_posterior`,
  `export_drt` and `export_fit_eis` replace `select_drt_hyperparameters`,
  `sample_constrained_posterior` and `format_drt_export`. `setup_drttools`
  returns nothing; `drttools_info` is replaced by the `VERSION` file and
  `result.software_version`. Option names are those of 2.0.10, without the
  deprecated aliases (`der_used`, …); an unknown option is an error
  (`DRTtools:UnknownOption`).
- **Export header** of about 20 `# key: value` lines (2.0.10: about 180).
  The file is written to a temporary file in the target folder and then
  moved over the target, without 2.0.10's checksum verification.
- **Bayesian start** at the MAP point moved 0.1 posterior standard deviations
  into the interior (2.0.10 solved a two-stage linear program).
- **GUI:** the data views (EIS Data, Magnitude, Phase, Re Part, Im Part)
  work as soon as data are imported (2.0.10 kept them disabled until a fit);
  "Running..." is shown during a run (2.0.10 never showed it); a changed
  setting is reported in the status line instead of a dialog.

**Interface changes from the legacy version**

- `EIS_score(freq, Z, out_re, out_im, N_MC)` takes 5 inputs (the legacy first
  argument `theta_0` was unused); a second output returns the Hilbert
  predictions, bands and residuals.
- `map_array_to_gamma(tau_eval, tau_basis, x, epsilon, rbf_type)` takes
  relaxation times (in any order) and returns γ as a column, one column per
  coefficient column. The legacy GUI's frequency-based calls give the same
  values.
- `compute_epsilon(tau_basis, coeff, rbf_type, shape_control)` takes the
  basis nodes, not the frequencies; a second output gives the basis FWHM in
  decades. On the legacy grid ε is unchanged.
- `HMC_exact` returns one draw per transition without the initial state,
  prints nothing, takes an optional reflection cap (8th argument, default
  10000, warning `DRTtools:HMCReflectionLimit`) and an optional progress
  handle (9th), and is about 2.5 times faster per reflection.

**GUI changes from the legacy version**

- **The GUI runs on the public functions,** so the GUI and scripts give the
  same numbers: import uses `read_eis_file` and `validate_eis`; the simple
  run `fit_drt`; the Bayesian run `fit_drt` and `sample_drt_posterior`; the
  Hilbert transform `fit_bht`; the peak run `fit_gaussian_peaks`; the exports
  `export_drt` and `export_fit_eis`; every plot `drttools_plot`. It fits on
  the extended τ grid by default.
- The popups map onto the option names in one place: "1st-order" is
  `penalty_type = '1st-order L2'`, and only "Fitting with Inductance" sets
  `inductance = true` (the legacy BHT always fitted L). The kernel list comes
  from `drt_kernels` and offers C0 Matérn; the penalty list follows the
  kernel and offers the 0th order (not the default).
- The DRT-type menu has six entries (γ or g against τ, f_char = 1/(2πτ) or
  1/τ).
- **Status line** above the plot: the import (points, frequency range,
  dropped rows), each fit (kernel, penalty, λ, nodes; draws and minimum
  ESS; BHT scores; peak positions), the fit diagnostics (peaks pinned to the
  grid edge or outside the measured window, a −Z″ apex at the edge of the
  data, an open low-frequency tail) and any other `DRTtools:` warning of the
  run, in two lines with the whole text as a tooltip. A GUI run prints no
  warnings to the Command Window.
- Changing a setting clears the result and says so in the status line. A
  failed run shows a dialog ('DRT Fit Failed', 'Bayesian Sampling Failed',
  'BHT Fit Failed', 'Peak Fit Failed') and keeps the previous result. The
  sample number and the peak count are checked when edited and when a run
  starts, with one message each; λ and the shape value must be positive.
- **Selection mode** (Manual, Automatic: min CV, Automatic: one-SE CV). In
  the automatic modes the simple-DRT Start runs `select_lambda_cv` (λ and the
  1st or 2nd order, as the basis allows), then `fit_drt`; the λ and
  Derivative Order controls are locked and show the selected values. A ρ at
  the end of the search grid is flagged in the status line and the plot
  title.
- **τ-grid row:** τ = 1/f (legacy, default), τ = 1/(2πf) or Custom range,
  with min, max and points/decade fields (editable for Custom) and the grid
  margins. The proposed custom range is the legacy window [1/f_max, 1/f_min]
  rounded outward to whole decades (no extra decade). Importing a file
  resets the custom range to the proposal for that file: a range entered
  for one spectrum (e.g. [1e-7, 100] s for `data_ZARC.csv`) used to carry
  over silently to the next. The same grid is used by the simple, Bayesian
  and BHT runs.
- The settings column is wider and the DRT-type entry "γ(ln τ) vs f_char
  (Hz)" shorter, so no menu entry is cut off; the third Inductance entry no
  longer ends in a stray character.
- **Busy state:** during a run the controls are disabled, and a progress
  line, "Running..." and a Cancel button are shown. Cancel stops the
  automatic selection, the Bayesian sampling or the BHT at their next
  progress report and keeps the previous result.
  Closing the window during a run cancels the run the same way; the window
  closes once the run has stopped, without an error dialog.
- Export DRT asks for the fine grid or the measured frequencies and writes
  the current display type. The BHT scores are still printed to the command
  window. Both GUI data exports record the automatic selection (rule, ρ,
  folds) when λ was selected, also for peaks fitted to that DRT, and the
  number of discarded inductive rows (`discarded_inductive_rows`).
- **The 2.0.10 look,** applied at startup (the `.fig` is unchanged): white
  cards (Settings, RBF Options, Run, Peak Analysis, Export) on a light grey
  window, noun-first labels, filled blue Import and Start buttons, one tab
  strip above the plot card, Helvetica throughout.
- **Plots:** TeX axis labels with units and legends (ticks 13 pt, labels
  15 pt, legends 12 pt), inward ticks, a light grid, open red circles for
  data, a black model, a blue Hilbert prediction with a light-blue ±3σ band,
  shaded credible bands (`fill`), Okabe–Ito peak colours. Log axes span whole
  decades; the Nyquist plot has a square box with one length scale; residual
  axes are symmetric; the residual views also draw Re-only and Im-only fits,
  labelled as cross-predictions.

### Added

- A LaTeX edition of the original user manual, updated for 2.1.0, with
  current controls, defaults, numerical illustrations and export descriptions
  (`docs/latex/` and `docs/DRTtools_2.1.0_User_Manual.pdf`).

- `VERSION`, `Contents.m`, `CITATION.cff`, a new `README.md`, the user guide
  `docs/USER_GUIDE.md` (with a section on grid edges, extrapolation and
  low-frequency tails), the example `examples/quickstart.m` and a GUI
  screenshot.
- `setup_drttools`: adds `src/` to the path, errors with
  `DRTtools:MissingToolbox` without the Optimization Toolbox (`lsqlin`,
  `fmincon`, `fminunc`; `quadprog` is no longer used), and warns on MATLAB
  releases older than R2026a.
- The synthetic sample `import file samples/synthetic/quickstart_two_rc.csv`,
  `import file samples/SAMPLE_DATA.md` and `THIRD_PARTY_NOTICES.md`. The
  legacy samples are all shipped, one or more per format: `LIB_data.txt`,
  `LIB_data_2.txt`, `zarc_data.txt`, `negami_data.txt` (text),
  `data_LIB.csv`, `data_ZARC.csv` (CSV) and `LIB_data.mat` (the legacy
  `data_1.mat`; `data_2.mat` held the same data). Every spectrum, including
  the synthetic one, is also shipped in the formats it lacked, so each of
  `text files/`, `csv files/` and `mat files/` holds all seven spectra
  (`tools/make_sample_formats.m`).
- A test suite (`tests/run_all_tests.m`) with golden reference data from
  2.0.10 in `tests/golden/`; `tools/make_goldens.m` regenerates them.
- `read_eis_file(filename, opts)`: scriptable import of text and MAT files
  with header and comment lines, comma, semicolon, tab or space delimiters,
  decimal commas, and frequencies in Hz or rad/s and Z″ or −Z″ columns (from
  header keywords or the options `input_frequency_unit` and
  `imaginary_convention`). `validate_eis` and `discard_inductive_rows`.
- `drt_kernels`: one table of the bases (Gaussian, C0, C2, C4 and C6 Matérn,
  Inverse quadratic, Piecewise linear) with φ, the FWHM, the quadrature tail
  bound, the allowed penalty orders and the closed-form inner products.
- `make_tau_grid(freq, policy)`: grids independent of the measured
  frequencies, with the policies `'reciprocal_frequency'` (τ = 1/f, legacy,
  default), `'characteristic_time'` (τ = 1/(2πf)) and `'custom_range'`, and
  the margins past the measured window [1/(2πf_max), 1/(2πf_min)] and the
  basis FWHM.
- `assemble_A(freq, tau_basis, epsilon, rbf_type)` and
  `assemble_penalty(tau_basis, epsilon, rbf_type, order)` on any grid
  (rectangular forward matrices; penalties of order 0, 1 and 2, vectorized
  closed forms, Toeplitz on uniform grids). They agree with 2.0.10 to about
  1e-15 and 1e-14 (relative).
- `fit_drt(freq, Z, opts)`: scriptable nonnegative Tikhonov DRT fit with the
  2.0.10 option names and defaults (Gaussian, 1st-order L2, λ = 1e-3), solved
  as augmented least squares by `lsqlin`, with the Gaussian posterior for the
  Bayesian step. On the stored 2.0.10 golden cases the coefficients, γ, R∞
  and L agree to better than 1e-6 (relative).
  - New option `weights`: per-frequency standard deviations of Z′ and Z″, or
    `'relative'` for std = |Z|.
  - **Grid and data diagnostics** in `result.diagnostics`: the grid margins
    past either end of the window; γ peaks flagged `pinned` within 2·FWHM of
    the first or last node
    (`DRTtools:GridEdgePeak`) and `extrapolated` outside the window; the −Z″
    apex frequencies and whether the apex is at the window edge; the share of
    ∫γ d ln τ outside the window; and `open_tail`
    (`DRTtools:OpenLowFrequencyTail`) when −Z″ still rises over the three
    lowest frequencies or the phase is below −40° at f_min.
- `drt_display(tau, gamma, type)`: the six display types with their
  Jacobians g_τ = γ/τ, g_f = γ/f_char and g_1/τ = γ·τ.
- `sample_drt_posterior(fit, opts)`: credible bands by exact HMC, with
  `total_draws` (4000–40000, default 20000), `burn_in`,
  `interval_probability` (0.99), `seed` and `generator`; the bands on the
  display grid and at the measured frequencies, and the minimum effective
  sample size. On the 2.0.10 golden cases the mean and band width agree
  within Monte Carlo error.
- `fit_bht(freq, Z, opts)`: scriptable BHT with `inductance`, the basis and
  grid options, `penalty_type`, `max_attempts`, `num_mc_samples`, `seed`,
  `generator`, `legacy_prior` and `published_noise_assignment`.
- `select_lambda_cv(freq, Z, fit_opts, opts)`: λ (and optionally the penalty
  order) by K-fold cross-validation over a dimensionless ρ = λ/λ_ref, with
  λ_ref = ‖A_w‖²_F / trace(M) recomputed on each training set; rules
  `'minimum_mean'` and `'one_standard_error'`; warning
  `DRTtools:SelectionAtGridBoundary`.
- `fit_gaussian_peaks(tau_fine, gamma_target, peak_count, opts)` and
  `max_gaussian_peak_count(freq)`: scriptable peak deconvolution (the legacy
  code had it only inside the GUI). On the LIB sample the peaks for 1–4 peaks
  match 2.0.10 to about 4e-10 (relative).
- `export_drt(filename, result, mode, opts)` and
  `export_fit_eis(filename, result, opts)`: scriptable exports of DRT,
  Bayesian, BHT and peak results, with a `# key: value` header (version,
  source, units, model, λ and its selection, τ grid, sampling, BHT scores,
  peaks). An `import_info.discarded_inductive_rows` field is written as the
  header key of the same name.
- `drttools_plot(result, ax, view, drt_type)`: any GUI view drawn into any
  axes.
- Option `progress_fn` of `select_lambda_cv`, `sample_drt_posterior` and
  `fit_bht`: a handle called about 20 times per run; returning `true` stops
  the run with `DRTtools:OperationCancelled`.

### Removed

- The `'extended_window'` τ-grid policy of 2.0.10 and its option
  `extension_decades`, and the warning `DRTtools:GridMarginTooSmall` (the
  margins are reported in `result.diagnostics` and the GUI).
- The Inverse quadric and Cauchy bases, from the GUI and from
  `compute_epsilon`. They decay only as 1/|x|, so the real-part integral
  diverges.
- `quantile_alter.m` and `ciplot.m` (unclear provenance). Quantiles use the
  R-5 definition in a private helper; bands are drawn with `fill`.
- The legacy BHT functions `HT_single_est`, `NMLL_fct`, `SHD`, `JSD` and
  `res_score` (use `fit_bht` and `EIS_score`).
- The legacy numerics the GUI used to call: `assemble_A_re`, `assemble_A_im`,
  `g_i`, `g_ii` (use `assemble_A`), `assemble_M_1`, `assemble_M_2`,
  `inner_prod_rbf_1`, `inner_prod_rbf_2` (use `assemble_penalty`),
  `quad_format`, `quad_format_combined` (use `fit_drt`) and `gauss_fct` (use
  `fit_gaussian_peaks`).
- The unused `src/test_01.fig`.
- Not carried over from 2.0.10: the ridge and hybrid penalty families, the
  deprecated option aliases, the option-schema machinery, SHA-256
  identities and caches, resource budgets, operation-control checkpoints,
  KKT and contract validators, output-schema versioning, release tooling, and
  the policy documents `BETA_POLICY`, `RELEASING` and `GUI_ACCEPTANCE`.
- `docs/User manual_v8.pdf`, the legacy manual; `docs/DRTtools_2.1.0_User_Manual.pdf`
  replaces it.
