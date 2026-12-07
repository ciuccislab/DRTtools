% DRTtools
% Version 2.1.6 (02-Dec-2026)
%
% Setup
%   setup_drttools             - Add DRTtools to the path and check requirements.
%   check_optimization_toolbox - Error unless the Optimization Toolbox functions can be called.
%
% Application
%   DRTtools       - Graphical user interface.
%   set_size_fig   - Page size of a figure saved from the GUI (script).
%
% Data import
%   read_eis_file          - Read an EIS spectrum from a text or MAT file.
%   validate_eis           - Check EIS data and sort by descending frequency.
%   discard_inductive_rows - Remove the inductive high-frequency end.
%
% Basis and relaxation-time grid
%   drt_kernels      - Table of the supported basis functions.
%   make_tau_grid    - Relaxation-time grid from a named policy.
%   compute_epsilon  - Shape factor and FWHM of the basis.
%   assemble_A       - Forward matrices from the basis to Z' and Z''.
%   assemble_penalty - L2 penalty matrix of a derivative of the DRT.
%
% DRT fit and display
%   fit_drt            - Nonnegative Tikhonov-regularized DRT fit.
%   select_lambda_cv   - Choose lambda by K-fold cross-validation.
%   check_tau_grid     - Does a DRT fit change when its grid gets more support?
%   map_array_to_gamma - Evaluate the DRT from its basis coefficients.
%   drt_display        - DRT in one of the six display coordinates.
%   drttools_plot      - Draw a GUI view of the data and a result into axes.
%
% Peak deconvolution
%   fit_gaussian_peaks      - Fit a DRT with a sum of Gaussian peaks in ln(tau).
%   max_gaussian_peak_count - Largest peak count the data support.
%
% Bayesian credible bands
%   sample_drt_posterior - Credible bands of the DRT by posterior sampling.
%   HMC_exact            - Exact HMC for truncated Gaussians (hmc-tmg).
%
% Bayesian Hilbert transform (data quality)
%   fit_bht        - Bayesian Hilbert-transform test of a spectrum.
%   EIS_score      - Quality scores of a Bayesian Hilbert-transform fit.
%
% Export
%   export_drt     - Write a DRT, Bayesian, BHT or peak result to a text file.
%   export_fit_eis - Write the fitted impedance (and BHT Z_H) to a text file.
%
% Run setup_drttools, then DRTtools to start the GUI. examples/quickstart.m
% shows the scripted workflow, and docs/USER_GUIDE.md documents every option.
