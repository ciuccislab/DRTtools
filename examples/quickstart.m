%QUICKSTART Fit, sample, test and export the synthetic two-RC sample.
%   Run it from any folder: run('<DRTtools folder>/examples/quickstart.m').
%   The sample is 5 ohm in series with two RC elements, 20 ohm with
%   tau = 2 ms and 8 ohm with tau = 0.2 s.

root = fileparts(fileparts(mfilename('fullpath')));
addpath(root);
setup_drttools();
[freq, Z, info] = read_eis_file(fullfile(root, 'import file samples', 'synthetic', 'quickstart_two_rc.csv'));

% Gaussian basis, 1st-order penalty, lambda = 1e-3, legacy tau = 1/f grid
drt = fit_drt(freq, Z);
fprintf('R_inf = %.3f ohm, polarization resistance = %.3f ohm\n', drt.R_inf, ...
    trapz(log(drt.tau_fine), drt.gamma_fine));
figure;
drttools_plot(struct('freq', freq, 'Z', Z, 'fit', drt), subplot(1, 2, 1), 'drt');

% 95% credible band by exact HMC, seed 0. A 99% band needs the default 20000
% transitions to put enough effective draws in its tails.
post = sample_drt_posterior(drt, struct('total_draws', 4000, 'interval_probability', 0.95));
drttools_plot(struct('freq', freq, 'Z', Z, 'fit', drt, 'posterior', post), subplot(1, 2, 2), 'drt');

% Bayesian Hilbert transform: s_mu near 1 means Kramers-Kronig-consistent
% data; s_HD and s_JSD are stricter (user guide, section 9.2).
% These noise-free data need a grid one decade past the measured window, a
% custom range; on a grid without margin the hyperparameters reach their bound.
grid = struct('mode', 'custom_range', 'tau_min_s', 0.1/(2*pi*max(freq)), ...
    'tau_max_s', 10/(2*pi*min(freq)), 'points_per_decade', 4);
bht = fit_bht(freq, Z, struct('tau_grid', grid));
disp(bht.out_scores)

file = fullfile(tempdir, 'drttools_quickstart.csv');
export_drt(file, drt, 'fine', struct('posterior', post, 'import_info', info));
fprintf('DRT and credible band written to %s\n', file);
