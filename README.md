# DRTtools

**Version 2.2.2**

DRTtools is an open-source MATLAB toolbox that computes the distribution of
relaxation times (DRT) from electrochemical impedance spectroscopy (EIS) data.
It fits

    Z(f) = R_inf + i*2*pi*f*L + integral of gamma(ln tau) / (1 + i*2*pi*f*tau) d(ln tau)

with a nonnegative γ expanded on radial basis functions (or piecewise-linear
hats), and offers:

- regularized (Tikhonov) DRT fits, with λ set by hand or by cross-validation;
- Bayesian credible bands of the DRT, by independent rejection sampling or exact HMC;
- the Bayesian Hilbert transform (BHT) and its quality scores, to check
  whether a spectrum obeys the Kramers–Kronig relations;
- Gaussian peak deconvolution of the DRT;
- a GUI, and the same computations as scriptable functions.

## Changes in 2.2.2

This maintenance release improves impedance-unit parsing, narrow-peak
sampling, numerical integration and BHT diagnostics. The default model
and regularization settings are unchanged. See the [release notes](CHANGELOG.md)
for changes affecting large grids, file exchange and result interpretation.

## Install

You need MATLAB R2026a or later and the Optimization Toolbox; only the
Hilbert transform (`fit_bht`) and the peak fit (`fit_gaussian_peaks`) use it,
and `setup_drttools` says when it is not licensed or not installed. Download or
clone this folder, then in MATLAB:

```matlab
cd('/path/to/DRTtools')
setup_drttools      % adds the folder and src/ to the path, checks the Optimization Toolbox
DRTtools            % starts the GUI
```

`setup_drttools` only changes the path of the current session; call it again
in a new session, or add the folder and its `src/` subfolder with `savepath`.

## Quick start

```matlab
setup_drttools
[freq, Z, info] = read_eis_file('import file samples/synthetic/quickstart_two_rc.csv');
drt = fit_drt(freq, Z, struct('lambda', 1e-3));          % Gaussian basis, tau = 1/f grid
semilogx(drt.tau_fine, drt.gamma_fine)                   % gamma(ln tau) in ohm
post = sample_drt_posterior(drt);                        % 99% credible band, 20000 HMC draws
bht = fit_bht(freq, Z);                                  % Bayesian Hilbert transform
disp(bht.out_scores)                                     % s_mu near 1 for KK-consistent data; s_HD and s_JSD are stricter (user guide, section 9.2)
export_drt(fullfile(tempdir, 'drt.csv'), drt, 'fine', struct('posterior', post, 'import_info', info));
```

[`examples/quickstart.m`](examples/quickstart.m) runs the same steps with
plots; run it from any folder with `run('/path/to/DRTtools/examples/quickstart.m')`.
[`examples/workflow_tutorial.m`](examples/workflow_tutorial.m) takes the
measured `LIB_data.txt` through λ selection by cross-validation, the
τ-grid check and an extended grid, Gaussian peaks and a short Bayesian run
with a progress callback, in about 20 s. It shows some warnings on purpose.

## The GUI

![DRTtools GUI after a simple DRT fit of the synthetic sample](docs/images/drttools_gui.png)

The left column holds the settings (basis, fitted data, inductance, penalty
order, λ, Bayesian samples, shape), the four Start buttons (simple DRT,
Bayesian DRT, Hilbert transform, peak fit) and the exports. Above the plot are
the view tabs, a status line that reports each import and fit with its
warnings, the selection mode (Manual or automatic λ by cross-validation) and
the τ-grid row with the grid margins. The
[user guide](docs/USER_GUIDE.md#1-the-gui) walks through it.

## Public functions

| Function | Purpose |
|---|---|
| `setup_drttools` | Add DRTtools to the path and check requirements |
| `check_optimization_toolbox` | Error unless the Optimization Toolbox functions can be called |
| `DRTtools` | Graphical user interface |
| `read_eis_file` | Read a spectrum from a text or MAT file |
| `validate_eis`, `discard_inductive_rows` | Check and sort data; drop the inductive high-frequency end |
| `make_tau_grid` | Relaxation-time grid from a named policy, with its margins |
| `fit_drt` | Nonnegative regularized DRT fit |
| `check_tau_grid` | Does a DRT fit change when its τ grid gets more support? |
| `select_lambda_cv` | λ (and penalty order) by K-fold cross-validation |
| `sample_drt_posterior` | Bayesian credible bands of γ |
| `fit_bht`, `EIS_score` | Bayesian Hilbert transform and its quality scores |
| `fit_gaussian_peaks`, `max_gaussian_peak_count` | Gaussian peaks of a DRT |
| `export_drt`, `export_fit_eis` | Write the DRT, or the fitted impedance, to a text file |
| `drt_display`, `drttools_plot` | The six DRT display types; GUI plots from scripts |
| `drt_kernels`, `compute_epsilon`, `assemble_A`, `assemble_penalty`, `map_array_to_gamma`, `HMC_exact` | Building blocks |

`help <function>` documents each one; `help Contents` lists them all.

## Documentation

- [User manual (PDF)](docs/DRTtools_2.2.2_User_Manual.pdf): the user manual of
  the 2.2.2 release. [LaTeX sources and build instructions](docs/latex/README.md).
- [User guide](docs/USER_GUIDE.md): the GUI, every option, the τ grid, kernels,
  penalties, weighting, Bayesian bands, BHT, peaks, display types, the export
  format, and grid edges and low-frequency tails.
- [DRTtools and pyDRTtools](docs/USER_GUIDE.md#16-drttools-and-pydrttools):
  what the two tools share and where they differ by design.
- [Sample data](import%20file%20samples/SAMPLE_DATA.md) and
  [third-party notices](THIRD_PARTY_NOTICES.md).

## The τ grid and its check

The default grid is τ = 1/f; τ = 1/(2πf) and a custom range are offered too.
That grid cannot place a process
between 1/(2πf_max) and 1/f_max, so every fit is checked by a refit on the
same nodes extended past the data, which warns (`DRTtools:GridSupport`) when
the fit changes and offers an extended grid; see the
[user guide](docs/USER_GUIDE.md#133-the-checks). The Bayesian bands are
marginal quantiles of γ, the GUI never writes to the imported file, and every
computation is available as a function.

## How to cite

[`CITATION.cff`](CITATION.cff) has the software citation. Please cite:

1. Wan, T. H., Saccoccio, M., Chen, C., & Ciucci, F. (2015). Influence of the
   discretization methods on the distribution of relaxation times
   deconvolution: implementing radial basis functions with DRTtools.
   *Electrochimica Acta*, 184, 483–499.
   [doi:10.1016/j.electacta.2015.09.097](https://doi.org/10.1016/j.electacta.2015.09.097)

If you present the **Bayesian credible bands**, please also cite:

2. Ciucci, F., & Chen, C. (2015). Analysis of electrochemical impedance
   spectroscopy data using the distribution of relaxation times: a Bayesian
   and hierarchical Bayesian approach. *Electrochimica Acta*, 167, 439–454.
   [doi:10.1016/j.electacta.2015.03.123](https://doi.org/10.1016/j.electacta.2015.03.123)
3. Effat, M. B., & Ciucci, F. (2017). Bayesian and hierarchical Bayesian based
   regularization for deconvolving the distribution of relaxation times from
   electrochemical impedance spectroscopy data. *Electrochimica Acta*, 247,
   1117–1129.
   [doi:10.1016/j.electacta.2017.07.050](https://doi.org/10.1016/j.electacta.2017.07.050)

If you use the **Hilbert transform** and its scores, please cite:

4. Liu, J., Wan, T. H., & Ciucci, F. (2020). A Bayesian view on the Hilbert
   transform and the Kramers–Kronig transform of electrochemical impedance
   data: probabilistic estimates and quality scores. *Electrochimica Acta*,
   357, 136864.
   [doi:10.1016/j.electacta.2020.136864](https://doi.org/10.1016/j.electacta.2020.136864)

Further reading:

- Saccoccio, M., Wan, T. H., Chen, C., & Ciucci, F. (2014). Optimal
  regularization in distribution of relaxation times applied to
  electrochemical impedance spectroscopy: ridge and lasso regression methods.
  *Electrochimica Acta*, 147, 470–482.
  [doi:10.1016/j.electacta.2014.09.058](https://doi.org/10.1016/j.electacta.2014.09.058)
- Ciucci, F. (2019). Modeling electrochemical impedance spectroscopy.
  *Current Opinion in Electrochemistry*, 13, 132–139.
  [doi:10.1016/j.coelec.2018.12.003](https://doi.org/10.1016/j.coelec.2018.12.003)
- Liu, J., & Ciucci, F. (2020). The Gaussian process distribution of
  relaxation times. *Electrochimica Acta*, 331, 135316.
  [doi:10.1016/j.electacta.2019.135316](https://doi.org/10.1016/j.electacta.2019.135316)
- Liu, J., & Ciucci, F. (2020). The deep-prior distribution of relaxation
  times. *Journal of The Electrochemical Society*, 167, 026506.
  [doi:10.1149/1945-7111/ab631a](https://doi.org/10.1149/1945-7111/ab631a)
- Ciucci, F. (2020). The Gaussian process Hilbert transform (GP-HT): testing
  the consistency of electrochemical impedance spectroscopy data. *Journal of
  The Electrochemical Society*, 167, 126503.
  [doi:10.1149/1945-7111/aba937](https://doi.org/10.1149/1945-7111/aba937)

## Licence and support

DRTtools is distributed under the MIT licence ([`LICENSE`](LICENSE)).
`HMC_exact` is adapted from hmc-tmg (MIT) and `LIB_data.txt` is distributed
with the rights holder's permission; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

Report problems and questions as issues at
<https://github.com/ciuccislab/DRTtools>. Please do not post confidential
data; a synthetic spectrum that shows the problem is best.

## Tests

Run these in a fresh MATLAB desktop session with no DRTtools window open.
The GUI tests open figures and decode exported PNGs. The exclusive file-lock
check uses Windows and is marked incomplete on other platforms.

```matlab
cd tests, run_all_tests          % run_all_tests(true) also runs the slow tests
```
