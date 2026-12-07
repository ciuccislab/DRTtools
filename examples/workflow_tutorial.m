%WORKFLOW_TUTORIAL Scripted DRT workflow on a measured lithium-ion spectrum.
%   Run it from any folder: run('<DRTtools folder>/examples/workflow_tutorial.m').
%   It selects lambda by cross-validation, checks the tau grid and compares
%   it with an extended grid, deconvolves the DRT into Gaussian peaks and
%   draws a short Bayesian credible band. Some steps warn on purpose: the
%   warnings are part of what the tutorial shows. Files are written to
%   tempdir only. Run time: about 20 s.
%   See also examples/quickstart.m and docs/USER_GUIDE.md.

%% Shared settings
% One block for the options all fits share, so every step uses the same
% basis, penalty and grid.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root);
setup_drttools();
data_file = fullfile(root, 'import file samples', 'text files', 'LIB_data.txt');
fit_settings = struct( ...
    'rbf_type', 'Gaussian', ...
    'penalty_type', '1st-order L2', ...
    'coeff_value', 0.5, ...
    'shape_control', 'FWHM Coefficient', ...
    'data_used', 'Combined Re-Im Data', ...
    'inductance', true, ...
    'tau_grid', 'reciprocal_frequency');    % tau = 1/f, the legacy grid
selection_options = struct('rho_grid', logspace(-4, 2, 7), 'fold_count', 5);
tau_extension = [1.5 0];                    % decades added [fast, slow]
peak_count = 3;
bayes_options = struct('total_draws', 4000, 'interval_probability', 0.95);
show_figures = true;                        % false: draw into an invisible figure
[freq, Z, info] = read_eis_file(data_file);
fprintf('%s: %d frequencies, %.3g Hz to %.3g Hz\n', info.source, numel(freq), ...
    min(freq), max(freq));

%% Lambda by cross-validation: requested and effective rule
% sel.rule is the rule asked for, sel.rule_applied the rule that made the
% choice. When 'minimum_mean' lands on the smallest rho, the selection
% falls back to 'one_standard_error' (sel.fallback, DRTtools:SelectionFallback).
sel = select_lambda_cv(freq, Z, fit_settings, selection_options);
fprintf('lambda = %.3g (rho = %.3g), rule %s, applied %s, fallback %d\n', ...
    sel.lambda, sel.rho, sel.rule, sel.rule_applied, sel.fallback);
fit = fit_drt(freq, Z, sel.fit_options);

%% Grid check and a tau_extension comparison
% check_tau_grid refits on the same nodes extended past the data and tells
% whether the fit changes; fit_drt runs it too and warns DRTtools:GridSupport.
% On these data a peak sits at the fast end of the 1/f grid, and the
% low-frequency tail is open (DRTtools:OpenLowFrequencyTail).
check = check_tau_grid(fit);
fprintf('grid check: flagged %d, sides %s, rss ratio %.3g, delta R_inf %.3g ohm\n', ...
    check.flagged, mat2str(check.sides), check.rss_ratio, check.delta_R_inf);

% The same 1/f nodes, extended by tau_extension decades: the nodes stay,
% so the basis width does not change. Only the flagged fast side is
% extended; nodes past the open low-frequency tail would only take up its
% resistance at times the data do not locate. Lambda stays at the value
% selected on the 1/f grid, as in check_tau_grid, so only the grid changes.
% To select lambda again on an extended grid, set extend_on_edge_peak =
% true in the fit options of select_lambda_cv (user guide, section 6.3).
extended = sel.fit_options;
extended.tau_grid = struct('mode', 'reciprocal_frequency', 'tau_extension', tau_extension);
fit_extended = fit_drt(freq, Z, extended);
fprintf('R_inf = %.4g ohm on the 1/f grid (%d nodes), %.4g ohm extended (%d nodes)\n', ...
    fit.R_inf, numel(fit.tau_basis), fit_extended.R_inf, numel(fit_extended.tau_basis));

% The titles name lambda and the rule that chose it.
method = sprintf('\\lambda = %.2g (%s)', sel.lambda, strrep(sel.rule_applied, '_', ' '));
figure_handle = figure('Visible', show_figures);
drttools_plot(struct('freq', freq, 'Z', Z, 'fit', fit), subplot(2, 2, 1), 'drt');
title(['1/f grid, ' method]);
drttools_plot(struct('freq', freq, 'Z', Z, 'fit', fit_extended), subplot(2, 2, 2), 'drt');
title(['extended grid, ' method]);

%% Gaussian peaks
% Deconvolve the DRT of the extended grid into peak_count Gaussians in
% ln(tau). The resistance of peak k is h_k*sqrt(2*pi)*sigma_k.
[peaks, ~, peak_report] = fit_gaussian_peaks(fit_extended.tau_fine, ...
    fit_extended.gamma_fine, peak_count, struct('freq', freq));
peak_tau = exp(peaks(2, :));
peak_resistance = peaks(1, :).*sqrt(2*pi).*peaks(3, :);
for k = 1:size(peaks, 2)
    fprintf('peak %d: tau = %.3g s, R = %.4g ohm\n', k, peak_tau(k), peak_resistance(k));
end
drttools_plot(struct('freq', freq, 'Z', Z, 'fit', fit_extended, 'peaks', peaks), ...
    subplot(2, 2, 3), 'drt');
title(sprintf('%d Gaussian peaks, %s', size(peaks, 2), method));

%% Short Bayesian run with a progress callback
% total_draws = 4000 is the smallest run (default 20000). The callback is
% called about 20 times; returning true would cancel the run. The warnings
% of the run (R-hat, tail support) say whether the band is reliable.
bayes_options.progress_fn = @tutorial_progress;
post = sample_drt_posterior(fit_extended, bayes_options);
fprintf('%g%% credible band by %s: %d draws used, R-hat %.3f, minimum ESS %.0f\n', ...
    100*post.interval_probability, post.sampler, post.draws_used, post.rhat_max, ...
    post.ess_min);
drttools_plot(struct('freq', freq, 'Z', Z, 'fit', fit_extended, 'posterior', post), ...
    subplot(2, 2, 4), 'drt');
title(sprintf('%g%% band, %s', 100*post.interval_probability, method));

%% Export
export_file = fullfile(tempdir, 'drttools_workflow_tutorial.csv');
export_drt(export_file, fit_extended, 'fine', struct('posterior', post, 'import_info', info));
fprintf('DRT and band written to %s\n', export_file);

function cancel = tutorial_progress(done, total, message)
    % Print at a quarter, half, three quarters and the end of the run.
    cancel = false;
    if any(done == round(total*[0.25 0.5 0.75 1]))
        fprintf('  %s\n', message);
    end
end
