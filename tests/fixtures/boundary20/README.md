# Boundary-20 test fixtures

Yuhao's synthetic boundary study of 24 November 2026: twenty impedance
spectra built to probe the ends of the relaxation-time grid, in particular
the fast-grid support gap between τ = 1/(2π f_max) and τ = 1/f_max. They
are copied unchanged from the review's import pack
(`DRTtools_Boundary20_Inputs`).

| File | Content |
|---|---|
| `C01.csv` … `C20.csv` | One spectrum each: columns `freq_Hz,Zreal_ohm,Zimag_ohm`, 1 Hz to 100 kHz, 101 points (C15: 31, C16: 151) |
| `cases.json` | True parameters of every case: `R_inf_ohm`, `components` (`R_ohm`, `tau_s`), the 0-based `target_index`, noise level and seed, and the case label and stratum |
| `native_2.1.3.csv` | Results of DRTtools 2.1.3 under MATLAB R2026b: 20 cases × 4 workflows (`fixed1e-3`, `fixed1e-5`, `cv_min`, `cv_1se`) × 4 grids (`orig`, `ext15`, `char`, `auto_ext`), scored with Yuhao's rule |
| `native_2.1.4.csv` | The same under DRTtools 2.1.4, written by `tools/run_boundary20.m`: the columns of `native_2.1.3.csv`, a fifth grid `auto_resel` for `cv_min` and `cv_1se` (`extend_on_edge_peak = true` in the `fit_opts` of `select_lambda_cv`, so λ is selected on the extended grid), and the new diagnostics: `grid_check`, `grid_check_side`, `grid_check_ratio`, `target_peak_label`, `peaks_at_new_end`, `R_inf_tradeoff`, `grid_reason`, `lambda_reselected` and `selection_warning` |

Every spectrum is a sum of ideal RC elements,

    Z(f) = 2 Ω + Σ_k R_k / (1 + i 2π f τ_k),

with no inductance. C12, C13 and C14 carry Gaussian noise; the others are
noise-free. Z″ is signed: capacitive data have Z″ < 0, as `fit_drt` expects.

C05–C17 deliberately place the target in the fast-grid support gap; C01–C03
and C18 are interior controls; C04, C19 and C20 sit at or beyond an end of
the measured band. The collection is designed, not a representative sample.

The tests use these files through `tests/helpers/boundary20_case.m`,
`boundary20_score.m` and `boundary20_extended_nodes.m`. The scoring rule needs
the true parameters, so it is a test oracle and not a toolbox feature.
