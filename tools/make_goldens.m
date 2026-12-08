function make_goldens(refRoot, outDir, part)
%MAKE_GOLDENS Freeze the results of a reference DRTtools as golden data.
%   MAKE_GOLDENS(REFROOT) runs the reference DRTtools in folder REFROOT and
%   writes tests/golden/*.mat. It resets the MATLAB path, so run it in a
%   MATLAB process of its own: the reference and this DRTtools share
%   function names.
%   MAKE_GOLDENS(REFROOT, OUTDIR) writes to OUTDIR instead, which is used
%   to check that a second run reproduces the files.
%   MAKE_GOLDENS(REFROOT, OUTDIR, 'forward') writes only forward.mat, and
%   MAKE_GOLDENS(REFROOT, OUTDIR, 'penalty') only penalty.mat.
%
%   See tests/golden/README.md for the cases and the stored fields.

    here = fileparts(fileparts(mfilename('fullpath')));
    if nargin < 2 || isempty(outDir)
        outDir = fullfile(here, 'tests', 'golden');
    end
    if nargin < 3
        part = 'all';
    end
    restoredefaultpath;
    addpath(char(refRoot));
    setup_drttools();
    addpath(fullfile(here, 'tests', 'helpers'));
    if ~isfolder(outDir)
        mkdir(outDir);
    end

    data = make_datasets(fullfile(here, 'import file samples'));
    if any(strcmp(part, {'all', 'forward'}))
        forward = forward_cases(data);
        save(fullfile(outDir, 'forward.mat'), 'forward');
    end
    if any(strcmp(part, {'all', 'penalty'}))
        penalty = penalty_cases(data);
        save(fullfile(outDir, 'penalty.mat'), 'penalty');
    end
    if ~strcmp(part, 'all')
        return
    end
    save(fullfile(outDir, 'datasets.mat'), '-struct', 'data');

    % Deterministic fits: every kernel, data selection and inductance
    % setting, on both explicit grids, with lambda = 1e-3.
    kernels = {'Gaussian', 'C2 Matern', 'C4 Matern', 'Piecewise linear'};
    uses = {'Combined Re-Im Data', 'Re Data', 'Im Data'};
    for name = fieldnames(data).'
        ds = data.(name{1});
        cases = [];
        for grid = {'extended_window', 'reciprocal_frequency'}
            for kernel = kernels
                orders = {'1st-order L2'};
                if strcmp(kernel{1}, 'Gaussian')
                    orders = {'1st-order L2', '2nd-order L2'};
                end
                for use = uses
                    for L = [false, true]
                        for order = orders
                            opts = fit_options(kernel{1}, use{1}, L, order{1}, ...
                                ds.(['tau_' grid{1}]));
                            r = fit_drt(ds.freq, complex(ds.Z_re, ds.Z_im), opts);
                            labels = struct('grid', grid{1}, 'rbf_type', kernel{1}, ...
                                'data_used', use{1}, 'inductance', L, ...
                                'penalty_type', order{1}, 'lambda', 1e-3);
                            cases = [cases; drt_fields(labels, r, ds.tau_fine)]; %#ok<AGROW> one entry per case, few cases
                        end
                    end
                end
            end
        end
        save(fullfile(outDir, ['fit_drt_' name{1} '.mat']), 'cases');
        fprintf('fit_drt %s: %d cases\n', name{1}, numel(cases));
    end

    % Bayesian posterior, BHT and selection on the noisy ZARC and LIB data.
    for name = {'zarc_noisy', 'lib'}
        ds = data.(name{1});
        Z = complex(ds.Z_re, ds.Z_im);
        tg = ds.tau_extended_window;
        [bayes, rb] = bayes_case(ds, Z, tg);
        save(fullfile(outDir, ['bayes_' name{1} '.mat']), '-struct', 'bayes');

        runs = [];
        for setting = [false 20; true 20; false 8].'
            b = fit_bht(ds.freq, Z, struct('tau_grid', tg, 'rbf_type', 'Gaussian', ...
                'inductance', logical(setting(1)), 'max_attempts', setting(2), 'seed', 0));
            runs = [runs; bht_fields(b, setting)]; %#ok<AGROW> one entry per case, few cases
            if isscalar(runs)
                bExport = b;
            end
        end
        save(fullfile(outDir, ['bht_' name{1} '.mat']), 'runs');

        selection = [];
        candidates = struct('rho_grid', logspace(-4, 2, 13), ...
            'kernel_types', {{'Gaussian'}}, 'penalty_types', {{'1st-order L2'}});
        base = struct('data_used', 'Combined Re-Im Data', ...
            'inductance', false, 'rbf_type', 'Gaussian', 'coeff_value', 0.5);
        for rule = {'minimum_mean', 'one_standard_error'}
            S = select_drt_hyperparameters(ds.freq, Z, tg, base, [], ...
                candidates, struct('selection_rule', rule{1}));
            selection = [selection; struct('rule', rule{1}, ...
                'folds', 'blocked', 'fold_count', numel(S.folds), ...
                'rho_grid', candidates.rho_grid(:), 'scores', S.scores(:), ...
                'standard_errors', S.standard_errors(:), ...
                'selected_rho', S.selected_candidate.rho, ...
                'selected_lambda', S.selected_fit_options.lambda)]; %#ok<AGROW> one entry per case, few cases
        end
        save(fullfile(outDir, ['selection_' name{1} '.mat']), 'selection');
        fprintf('Bayesian, BHT and selection %s: done\n', name{1});
    end

    % Gaussian peaks on the LIB Gaussian fit, on the grid the GUI uses.
    peaks = [];
    tau_fine = rb.tau_eval;
    gamma_target = rb.gamma_tikhonov_fine;
    for n = 1:4
        [p, gfit] = fit_gaussian_peaks(tau_fine, gamma_target, ...
            rb.drt_characteristic_frequency_hz, n);
        peaks = [peaks; struct('peak_count', n, 'p_result', p, 'gamma_fit', gfit(:))]; %#ok<AGROW> one entry per case, few cases
    end
    save(fullfile(outDir, 'peaks_lib.mat'), 'peaks', 'tau_fine', 'gamma_target');

    % Export data rows of one result per method, in both grid modes.
    results = struct('simple', rb, 'credit', attach_bayes(rb, bayes), ...
        'BHT', attach_bht(bExport), 'peak', attach_peak(rb, peaks(3)));
    export = struct();
    for method = fieldnames(results).'
        for mode = {'fine', 'measurement'}
            file = [tempname '.csv'];
            format_drt_export(file, results.(method{1}), mode{1});
            blocks = numeric_blocks(file);
            delete(file);
            for k = 1:numel(blocks)
                export.(sprintf('%s_%s_%d', method{1}, mode{1}, k)) = blocks{k};
            end
        end
    end
    save(fullfile(outDir, 'export_lib.mat'), '-struct', 'export');
end

function data = make_datasets(samples)
    [f, Z] = read_sample(fullfile(samples, 'synthetic', 'quickstart_two_rc.csv'));
    data.quickstart = make_dataset(f, Z);
    [f, Z] = read_sample(fullfile(samples, 'text files', 'LIB_data.txt'));
    data.lib = make_dataset(f, Z);
    [f, Z] = make_zarc_data();
    data.zarc = make_dataset(f, Z);
    % 1% noise: independent N(0, (0.01|Z|)^2) on the real and imaginary parts.
    rng(0, 'twister');
    noise = 0.01*abs(Z).*(randn(size(Z)) + 1i*randn(size(Z)));
    data.zarc_noisy = make_dataset(f, Z + noise);
    % A single RC between 1/(2*pi*f_max) and 1/f_max: the legacy 1/f grid
    % cannot place its peak, so it is pinned to the first basis node.
    f = logspace(5, -2, 71).';
    data.rc_pinned = make_dataset(f, 1 + 10./(1 + 1i*2*pi*f*(0.5/max(f))));
end

function forward = forward_cases(data)
    % DRT blocks (columns 3:end) of the reference forward matrices: every
    % kernel on both quickstart grids, and Gaussian and PWL on the extended
    % LIB grid. epsilon is the reference value for coeff_value = 0.5 (FWHM).
    kernels = drt_capability_registry('gui_kernels');
    sets = [repmat({'quickstart'}, 2*numel(kernels), 1), ...
        repmat({'extended_window'; 'reciprocal_frequency'}, numel(kernels), 1), ...
        reshape(repmat(kernels(:).', 2, 1), [], 1)
        {'lib', 'extended_window', 'Gaussian'}
        {'lib', 'extended_window', 'Piecewise linear'}];
    forward = [];
    for k = 1:size(sets, 1)
        ds = data.(sets{k, 1});
        tg = ds.(['tau_' sets{k, 2}]);
        epsilon = drttools_internal.compute_epsilon(tg, 0.5, sets{k, 3}, ...
            'FWHM Coefficient');
        A_re = assemble_A_re(ds.freq, tg, epsilon, sets{k, 3});
        A_im = assemble_A_im(ds.freq, tg, epsilon, sets{k, 3});
        forward = [forward; struct('dataset', sets{k, 1}, 'grid', sets{k, 2}, ...
            'rbf_type', sets{k, 3}, 'epsilon', epsilon, ...
            'A_re', A_re(:, 3:end), 'A_im', A_im(:, 3:end))]; %#ok<AGROW> one entry per case, few cases
    end
end

function penalty = penalty_cases(data)
    % DRT blocks (rows and columns 3:end) of the reference penalty matrices:
    % every kernel and order the reference accepts on both quickstart grids,
    % and Gaussian 0-2, C4 Matern 1-2 and PWL 0-1 on the extended LIB grid.
    sets = {};
    for grid = {'extended_window', 'reciprocal_frequency'}
        kernels = drt_capability_registry('gui_kernels');
        for kernel = kernels(:).'
            % the reference rejects order 2 for the C0 cusp and for PWL
            top = 2 - any(strcmp(kernel{1}, {'C0 Matern', 'Piecewise linear'}));
            for order = 0:top
                sets(end+1, :) = {'quickstart', grid{1}, kernel{1}, order}; %#ok<AGROW> one entry per case, few cases
            end
        end
    end
    sets = [sets
        {'lib', 'extended_window', 'Gaussian', 0}; {'lib', 'extended_window', 'Gaussian', 1}
        {'lib', 'extended_window', 'Gaussian', 2}; {'lib', 'extended_window', 'C4 Matern', 1}
        {'lib', 'extended_window', 'C4 Matern', 2}
        {'lib', 'extended_window', 'Piecewise linear', 0}
        {'lib', 'extended_window', 'Piecewise linear', 1}];
    types = {'0th-order L2', '1st-order L2', '2nd-order L2'};
    penalty = [];
    for k = 1:size(sets, 1)
        tg = data.(sets{k, 1}).(['tau_' sets{k, 2}]);
        epsilon = drttools_internal.compute_epsilon(tg, 0.5, sets{k, 3}, ...
            'FWHM Coefficient');
        P = assemble_drt_penalty(tg, epsilon, sets{k, 3}, types{sets{k, 4} + 1}, 1);
        penalty = [penalty; struct('dataset', sets{k, 1}, 'grid', sets{k, 2}, ...
            'rbf_type', sets{k, 3}, 'order', sets{k, 4}, 'epsilon', epsilon, ...
            'M', full(P(3:end, 3:end)))]; %#ok<AGROW> one entry per case, few cases
    end
end

function [f, Z] = read_sample(file)
    [f, Z, ok, msg] = read_eis_file(file);
    assert(ok, 'DRTtools:GoldenImport', '%s', msg);
end

function ds = make_dataset(f, Z)
    [f, order] = sort(f(:), 'descend');
    Z = Z(order);
    ds = struct('freq', f, 'Z_re', real(Z(:)), 'Z_im', imag(Z(:)));
    ds.tau_extended_window = make_tau_grid(f, 'extended_window');
    ds.tau_reciprocal_frequency = make_tau_grid(f, 'reciprocal_frequency');
    span = log10([ds.tau_extended_window(1), ds.tau_extended_window(end)]);
    ds.tau_fine = logspace(span(1) - 0.5, span(2) + 0.5, 300).';
end

function opts = fit_options(kernel, use, inductance, penalty, tg)
    opts = struct('data_used', use, 'inductance', inductance, ...
        'rbf_type', kernel, 'penalty_type', penalty, 'lambda', 1e-3, ...
        'coeff_value', 0.5, 'shape_control', 'FWHM Coefficient', 'tau_grid', tg);
end

function c = drt_fields(c, r, tau_fine)
    % The PWL hat interpolant is zero outside the basis support, where
    % the reference refuses to evaluate it.
    inside = true(size(tau_fine));
    if strcmp(r.rbf_type, 'Piecewise linear')
        inside = tau_fine >= r.tau_basis(1) & tau_fine <= r.tau_basis(end);
    end
    gamma_fine = zeros(size(tau_fine));
    gamma_fine(inside) = map_array_to_gamma(tau_fine(inside), r.tau_basis, ...
        r.x_tikhonov(3:end), r.epsilon, r.rbf_type);
    c.tau_basis = r.tau_basis;
    c.epsilon = r.epsilon;
    c.x = r.x_tikhonov;
    c.tau_fine = tau_fine;
    c.gamma_fine = gamma_fine;
    c.Z_fit_re = r.mu_Z_re;
    c.Z_fit_im = r.mu_Z_im;
    c.res_re = r.res_re;
    c.res_im = r.res_im;
    c.sigma = NaN;
    if r.uncertainty_available
        c.sigma = r.sigma;
    end
end

function [out, r] = bayes_case(ds, Z, tg)
    r = fit_drt(ds.freq, Z, fit_options('Gaussian', 'Combined Re-Im Data', ...
        false, '1st-order L2', tg));
    sampling = struct('total_draws', 20000, 'burn_in', 10000, 'seed', 0, ...
        'generator', 'twister', 'interval_probability', 0.99);
    s = sample_constrained_posterior(r.posterior_precision_active, ...
        r.posterior_mean_rhs_active, r.x_tikhonov(r.active), ...
        r.posterior_constraint_system_active, sampling);
    active = find(r.active);
    isGamma = active >= 3;
    draws = zeros(numel(r.tau_basis), size(s.draws, 2));
    draws(active(isGamma) - 2, :) = s.draws(isGamma, :);
    out = struct('tau_basis', r.tau_basis, 'epsilon', r.epsilon, 'x', r.x_tikhonov, ...
        'coefficient_mean', mean(draws, 2), 'tau_fine', ds.tau_fine);
    % Map every draw to gamma before taking pointwise quantiles.
    grids = {ds.tau_fine, r.tau_eval, r.tau_measurement};
    tags = {'', '_eval', '_measurement'};
    for g = 1:3
        G = assemble_drt_basis(grids{g}, r.tau_basis, r.epsilon, r.rbf_type)*draws;
        q = drttools_internal.sample_quantiles(G, [0.005, 0.995]);
        out.(['gamma_mean' tags{g}]) = mean(G, 2);
        out.(['gamma_lo' tags{g}]) = q(:, 1);
        out.(['gamma_hi' tags{g}]) = q(:, 2);
    end
end

function c = bht_fields(b, setting)
    c = struct('inductance', logical(setting(1)), 'max_attempts', setting(2), ...
        'tau_basis', b.tau_basis, 'epsilon', b.epsilon);
    for name = fieldnames(b.out_scores).'
        c.(['score_' name{1}]) = b.out_scores.(name{1});
    end
    % Hyperparameter rows: [sigma_n sigma_beta sigma_lambda lambda_identity
    % lambda_derivative] of the real (row 1) and imaginary (row 2) fits.
    h = [b.out_dict_real.hyperparameters; b.out_dict_imag.hyperparameters];
    c.hyperparameters = [[h.sigma_n].', [h.sigma_beta].', [h.sigma_lambda].', ...
        [h.lambda_identity].', [h.lambda_derivative].'];
    for name = {'mu_Z_H_re', 'mu_Z_H_im', 'mu_Z_H_re_agm', 'mu_Z_H_im_agm', ...
            'band_re_agm', 'band_im_agm', 'res_H_re', 'res_H_im', ...
            'mu_R_inf', 'mu_L_0', 'gamma_coefficients_re', 'gamma_coefficients_im'}
        c.(name{1}) = double(b.(name{1}));
    end
end

function r = attach_bayes(r, bayes)
    r.method_tag = 'credit';
    r.mean = bayes.coefficient_mean;
    r.gamma_mean_fine = bayes.gamma_mean_eval;
    r.lower_bound_fine = bayes.gamma_lo_eval;
    r.upper_bound_fine = bayes.gamma_hi_eval;
    r.lower_bound = bayes.gamma_lo_measurement;
    r.upper_bound = bayes.gamma_hi_measurement;
end

function b = attach_bht(b)
    % As the reference GUI does: map both BHT profiles to one reporting grid.
    coefficients = [b.gamma_coefficients_re(:), b.gamma_coefficients_im(:)];
    [tau_eval, b.reporting_grid] = make_fine_frequency_grid(b.tau_basis, ...
        b.epsilon, b.rbf_type, coefficients);
    [b.gamma_mean_fine_re, tau_mapped] = map_array_to_gamma(tau_eval, ...
        b.tau_basis, coefficients(:, 1), b.epsilon, b.rbf_type);
    b.gamma_mean_fine_im = map_array_to_gamma(tau_eval, b.tau_basis, ...
        coefficients(:, 2), b.epsilon, b.rbf_type);
    b = set_result_coordinates(b, b.freq_obs_hz, b.tau_basis, tau_mapped);
end

function r = attach_peak(r, peak)
    p = peak.p_result;
    r.method_tag = 'peak';
    r.N_peak = peak.peak_count;
    r.p_result = p;
    r.gamma_gauss = peak.gamma_fit;
    r.fit_config.peak_count = peak.peak_count;
    r.gamma_gauss_mat = p(1, :).*exp(-(r.log_relaxation_time_fine - p(2, :)).^2 ...
        ./(2*p(3, :).^2));
    r.g_tau_gauss_mat = r.gamma_gauss_mat./r.relaxation_time_fine_s;
    r.g_frequency_gauss_mat = r.gamma_gauss_mat./r.drt_characteristic_frequency_fine_hz;
end

function blocks = numeric_blocks(file)
% Consecutive all-numeric CSV rows with equal column counts form one block.
    number = '^\s*[-+]?((\d+\.?\d*|\.\d+)([eE][-+]?\d+)?|NaN|Inf)\s*$';
    blocks = {};
    current = [];
    for line = [splitlines(string(fileread(file))); ""].'
        tokens = split(line, ',');
        isRow = strlength(strtrim(line)) > 0 && ...
            all(~cellfun(@isempty, regexp(cellstr(tokens), number, 'once')));
        if ~isempty(current) && ~(isRow && numel(tokens) == size(current, 2))
            blocks{end+1} = current; %#ok<AGROW> one entry per case, few cases
            current = [];
        end
        if isRow
            current(end+1, :) = str2double(tokens).'; %#ok<AGROW> one entry per case, few cases
        end
    end
end
