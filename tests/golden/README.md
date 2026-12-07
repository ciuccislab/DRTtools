# Golden reference data (DRTtools 2.0.10)

These files freeze the results of **DRTtools 2.0.10** (`full_DRTtools_2.0.10/DRTtools_2.0.10`,
`VERSION` 2.0.10) that 2.1.1 must reproduce. `tools/make_goldens.m`
generated them under MATLAB R2026b:

```matlab
% in a MATLAB process of its own: the script resets the path
addpath('DRTtools_2.1.1/tools'); make_goldens('../full_DRTtools_2.0.10/DRTtools_2.0.10')
```

The script resets the path and loads only 2.0.10, so 2.0.10 and 2.1.1 never
share a session. Every file holds plain numeric arrays, plus a few short
character labels that identify each case. No 2.0.10 result structs are stored.
A second run on the machine that generated them reproduces every file bit
for bit (checked with `isequaln`). On another machine or MATLAB release the
regenerated files agree to about 1e-9 relative in the fits, 1e-6 in the BHT,
and to a few per cent at the edges of the Bayesian bands of the 2.0.10
chain.

Unless stated otherwise, every fit uses:

- the Gaussian kernel, `coeff_value = 0.5`, `shape_control = 'FWHM Coefficient'`;
- `lambda = 1e-3` and `penalty_type = '1st-order L2'`;
- an **explicit** `tau_grid` taken from `datasets.mat`.

Frequencies are in Hz and sorted in descending order. Z is in ohm, with a
signed imaginary part (Z'' < 0 for capacitive data). The coefficient vector
`x` is `[L; R_inf; gamma_1..gamma_N]`, ordered on increasing `tau_basis`.

**LIB is compared by objective.** The 2.0.10 solves did not converge on the
ill-conditioned `lib` set. 2.1.1 solves with `lsqnonneg`, which reaches the
minimum: its `lib` coefficients have a lower objective
||A x − b||² + λ x′Mx than the golden ones on every case (by 1.5e-11 to
1.7e-5 relative), and differ from them by up to 1.06e-3 relative in x,
2.8e-3 in γ and 4.4e-4 in R∞ and L. The cross-validation scores and
standard errors differ by up to 1 %, but ρ and λ do not change. The `lib` checks of
`testGoldenFits`, `testGoldenBlockedSelection` and
`testMapAndBandOnGoldenBaseFit` therefore require the objective to be no
higher than the golden one and allow these differences; the files are
unchanged, and the other datasets keep their tolerances.

## `datasets.mat`

There is one struct per dataset: `quickstart`, `lib`, `zarc`, `zarc_noisy`,
`rc_pinned`. Each struct has these fields:

| field | meaning |
|---|---|
| `freq`, `Z_re`, `Z_im` | the input data, exactly as passed to 2.0.10 |
| `tau_extended_window` | `make_tau_grid(freq, 'extended_window')` from 2.0.10 (1/(2πf), extended ≥ 1 decade on each side) |
| `tau_reciprocal_frequency` | `make_tau_grid(freq, 'reciprocal_frequency')` from 2.0.10 (1/f, the legacy grid) |
| `tau_fine` | 300 log-uniform points spanning the extended grid ± 0.5 decade; γ is reported here |

The datasets come from the following sources:

- **quickstart**: `import file samples/synthetic/quickstart_two_rc.csv`, read with the 2.0.10 `read_eis_file` (21 points).
- **lib**: `import file samples/text files/LIB_data.txt`, read with the 2.0.10 `read_eis_file` (107 points).
- **zarc**: `tests/helpers/make_zarc_data()`, with R_inf = 5 Ω, R_ct = 50 Ω, τ₀ = 1e-2 s, φ = 0.8 and 121 points from 1e5 to 1e-3 Hz.
- **zarc_noisy**: `zarc` plus 1 % Gaussian noise. After `rng(0,'twister')`, the noise is `0.01*abs(Z).*(randn + 1i*randn)`, so the real and imaginary parts get independent noise with σ = 0.01|Z|.
- **rc_pinned**: Z = 1 + 10/(1 + iωτ) with τ = 0.5/f_max and 71 points from 1e5 to 1e-2 Hz. τ lies between 1/(2πf_max) and 1/f_max, so on the legacy 1/f grid the peak is pinned to the first basis node.

## `forward.mat`: forward matrices

Added in P04 with `make_goldens(refRoot, [], 'forward')`, which writes only
this file. The struct array `forward` holds 16 cases: all seven kernels of
`drt_capability_registry('gui_kernels')` on both `quickstart` grids, and
Gaussian and Piecewise linear on the `lib` extended grid.

- **Labels:** `dataset`, `grid` (`extended_window` | `reciprocal_frequency`),
  `rbf_type`.
- **Fields:** `epsilon` (the 2.0.10 `compute_epsilon` value for
  `coeff_value = 0.5`, FWHM coefficient), `A_re` and `A_im`: the DRT blocks
  (columns 3:end, N_freq × N_tau) of the 2.0.10 `assemble_A_re` and
  `assemble_A_im` on the stored grid. `A_im` is signed (≤ 0).

## `penalty.mat`: penalty matrices

Added in P05 with `make_goldens(refRoot, [], 'penalty')`, which writes only
this file. The struct array `penalty` holds 45 cases, each built by
`assemble_drt_penalty(tau, epsilon, rbf_type, '<k>th-order L2', 1)`:

- on both `quickstart` grids, every kernel of
  `drt_capability_registry('gui_kernels')` with every order 2.0.10 accepts:
  0–2, except 0–1 for C0 Matérn and Piecewise linear (2.0.10 rejects order 2
  for both). That is 19 cases per grid. The 29-node extended grid is
  log-uniform, so 2.0.10 took its Toeplitz path there;
- on the `lib` extended grid (147 nodes, not log-uniform, so the general
  path): Gaussian orders 0–2, C4 Matérn orders 1–2 and Piecewise linear
  orders 0–1.

- **Labels:** `dataset`, `grid`, `rbf_type`, `order` (0, 1 or 2).
- **Fields:** `epsilon` (the 2.0.10 `compute_epsilon` value for
  `coeff_value = 0.5`, FWHM coefficient) and `M`, the full DRT block
  (rows and columns 3:end, N_tau × N_tau) of the 2.0.10 matrix.

## `fit_drt_<dataset>.mat`: deterministic Tikhonov fits

Each file holds the struct array `cases` (60 per dataset): 2 grids ×
(4 kernels × 3 `data_used` × 2 `inductance` + Gaussian 2nd order × 3 × 2).

- **Labels:** `grid` (`extended_window` | `reciprocal_frequency`), `rbf_type`
  (`Gaussian`, `C2 Matern`, `C4 Matern`, `Piecewise linear`), `data_used`
  (`Combined Re-Im Data`, `Re Data`, `Im Data`), `inductance`, `penalty_type`
  (`1st-order L2`, or `2nd-order L2` for the Gaussian kernel only) and `lambda`.
- **Fields:**
  - `tau_basis`: equal to the stored grid;
  - `epsilon`;
  - `x`;
  - `tau_fine`, `gamma_fine`: `map_array_to_gamma` on `tau_fine`. For PWL, γ is
    0 outside `[tau_basis(1), tau_basis(end)]`, where the hat interpolant
    vanishes and 2.0.10 refuses to evaluate it;
  - `Z_fit_re`, `Z_fit_im`: the fitted Z at `freq`;
  - `res_re`, `res_im`: equal to `Z_fit - Z`;
  - `sigma`: the 2.0.10 noise estimate, or NaN where 2.0.10 reports that no
    uncertainty is available. 2.0.10 took it from the residual at λ, which
    includes the smoothing bias; 2.1.1 reports the smaller low-bias estimate,
    so `testGoldenFits` requires it to be no larger (5 % slack) and equal
    within 5 % only on `zarc_noisy`, where the residual is noise.

## `bayes_<dataset>.mat`: Bayesian posterior (`zarc_noisy`, `lib`)

These are 2.0.10 results with L, R∞ and γ sampled **jointly** and the
residual-based σ. 2.1.1 holds L and R∞ at the MAP and uses the low-bias σ,
so these files are kept as a record of 2.0.10 and are not regenerated (a
rerun reproduces them bit for bit only on the machine that generated them;
elsewhere their band edges move by a few per cent);
`test_bayesian_golden` checks only what 2.1.1 still shares with them.

The base fit is Gaussian, Combined data, no inductance, on the extended
grid. The script calls the 2.0.10 `sample_constrained_posterior` exactly as
the 2.0.10 GUI does: the precision and right-hand side of the active
posterior, the fitted coefficients as the initial state, and the frozen
constraint system. Settings: 20,000 draws, 10,000 burn-in, seed 0,
`twister`. Each retained draw is mapped to γ, and pointwise quantiles are
then taken with the R-5 definition (`drttools_internal.sample_quantiles`).

- **Fields:** `tau_basis`, `epsilon`, `x` (the Tikhonov base fit), and
  `coefficient_mean` (the posterior mean of the γ coefficients).
- **Bands:** `gamma_mean`, `gamma_lo` (0.5 %) and `gamma_hi` (99.5 %) on
  `tau_fine`. The same three are stored with suffix `_eval` (the 2.0.10
  reporting grid of the base fit, used for the export) and with suffix
  `_measurement` (at τ = 1/(2πf)).

## `bht_<dataset>.mat`: Bayesian Hilbert transform (`zarc_noisy`, `lib`)

The struct array `runs` holds three runs, each with the Gaussian kernel,
1st order and the extended grid:

1. inductance off, `max_attempts = 20`;
2. inductance on, `max_attempts = 20`;
3. inductance off, `max_attempts = 8`.

All runs use the 2.0.10 defaults `num_mc_samples = 50000` and seed 0.

- **Labels and grid:** `inductance`, `max_attempts`, `tau_basis`, `epsilon`.
- **Scores (`out_scores`):** `score_s_res_re`, `score_s_res_im` (3×1 each),
  and `score_s_mu_*`, `score_s_HD_*`, `score_s_JSD_*` for `re` and `im`.
- **Hyperparameters:** `hyperparameters` is 2×5. Row 1 is the real fit and
  row 2 the imaginary fit. The columns are `[sigma_n sigma_beta sigma_lambda
  lambda_identity lambda_derivative]`.
- **Predictions and bands:** `mu_Z_H_re`, `mu_Z_H_im`, `mu_Z_H_re_agm`,
  `mu_Z_H_im_agm`, `band_re_agm`, `band_im_agm`, `res_H_re`, `res_H_im`,
  `mu_R_inf`, `mu_L_0`, `gamma_coefficients_re`, `gamma_coefficients_im`.

## `selection_<dataset>.mat`: hyperparameter selection (`zarc_noisy`, `lib`)

The struct array `selection` holds one entry per rule (`minimum_mean`, i.e.
min-CV, and `one_standard_error`). Each entry comes from
`select_drt_hyperparameters` with:

- the extended grid;
- Combined data, no inductance;
- `rho_grid = logspace(-4,2,13)`, `kernel_types = {'Gaussian'}` and
  `penalty_types = {'1st-order L2'}`;
- the 2.0.10 default fold count (5).

**Folds: blocked only.** 2.0.10 supports only contiguous blocked folds, not
interleaved ones, so no interleaved golden exists.

Fields: `rule`, `folds` (`'blocked'`), `fold_count`, `rho_grid`, `scores`,
`standard_errors`, `selected_rho` and `selected_lambda` (the raw λ passed
to `fit_drt`).

## `peaks_lib.mat`: Gaussian peaks

The target is the LIB Gaussian base fit of `bayes_lib`: `gamma_target` on
the 2.0.10 reporting grid `tau_fine`. That is the profile and grid the GUI
passes to `fit_gaussian_peaks`. The struct array `peaks` holds peak counts
1–4. Each entry has `peak_count`, `p_result` (3×n, with rows
`[height; mu_ln_tau; sigma_ln_tau]`) and `gamma_fit` (the fitted curve on
`tau_fine`).

## `export_lib.mat`: export data rows

The script writes four LIB results with the 2.0.10 `format_drt_export`, in
`fine` and `measurement` mode:

- `simple`: the base fit;
- `credit`: the base fit with the `bayes_lib` bands attached;
- `BHT`: BHT run 1, mapped to its 2.0.10 reporting grid as the GUI does;
- `peak`: the base fit with the 3-peak result attached.

Header lines are dropped. Each run of consecutive numeric rows becomes one
matrix, named `<method>_<mode>_<k>`, where `k` counts the tables in file
order. Shapes (fine | measurement):

| method | block 1 | block 2 |
|---|---|---|
| `simple` | 1527×2 \| 107×2 | |
| `credit` | 1527×5 \| 107×5 | |
| `BHT` | 1527×3 \| 107×3 | |
| `peak` | 3×6 peak parameters | 1527×5 \| 107×5 |

The values are parsed from the text that 2.0.10 wrote, so they carry the
export's printed precision.
