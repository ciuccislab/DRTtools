function [rates, runs] = calibrate_grid_check(realizations, lambdas)
%CALIBRATE_GRID_CHECK False-alarm and detection rates of the grid check.
%   CALIBRATE_GRID_CHECK prints the rates at which the grid check of FIT_DRT
%   (CHECK_TAU_GRID) is flagged on noisy copies of Boundary-20 spectra
%   (tests/fixtures/boundary20): the false-alarm rate on the controls C01,
%   C02, C03 and C18, whose processes the 1/f grid can place, and the
%   detection rate on the fast-gap cases C06, C09 and C10 (10, 1 and 0.1 ohm
%   at 2.5 us, beside 10 ohm at 10 ms for C09 and C10). Each row adds
%   independent Gaussian noise of standard deviation 0.001, 0.005 or
%   0.02 ohm to Z' and Z'' of the noise-free spectrum and fits it with the
%   default options at the given lambda. Realization k of a row uses the
%   seed 1000*case + k, so the table is reproducible.
%
%   CALIBRATE_GRID_CHECK(REALIZATIONS, LAMBDAS) sets the number of noise
%   realizations per row (default 50) and the lambdas (default [1e-3 1e-5]).
%   [RATES, RUNS] = CALIBRATE_GRID_CHECK(...) also returns the table and
%   one row per fit with the statistics of the check (rss_ratio,
%   R_inf_score, rss_drop_score, flagged, sides).
%
%   About 0.5 s per fit; the default run takes about 15 minutes.

    if nargin < 1 || isempty(realizations)
        realizations = 50;
    end
    if nargin < 2 || isempty(lambdas)
        lambdas = [1e-3, 1e-5];
    end
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root, 'src'));
    addpath(fullfile(root, 'tests', 'helpers'));

    controls = {'C01', 'C02', 'C03', 'C18'};
    gaps = {'C06', 'C09', 'C10'};
    cases = [controls, gaps];
    noise = [0.001, 0.005, 0.02];
    state = warning('off', 'all');
    restore = onCleanup(@() warning(state));

    rows = cell(0, 8);
    runs = cell(0, 9);
    for lambda = lambdas(:).'
        for c = 1:numel(cases)
            [freq, Z] = boundary20_case(cases{c});
            for s = noise
                flagged = false(realizations, 1);
                fast = false(realizations, 1);
                for k = 1:realizations
                    rng(1000*str2double(cases{c}(2:end)) + k, 'twister');
                    noisy = Z + s*complex(randn(size(Z)), randn(size(Z)));
                    fit = fit_drt(freq, noisy, struct('lambda', lambda));
                    g = fit.diagnostics.grid_check;
                    flagged(k) = g.flagged;
                    fast(k) = any(g.sides == -1);
                    runs(end+1, :) = {cases{c}, lambda, s, k, g.rss_ratio, ...
                        g.R_inf_score, g.rss_drop_score, ...
                        g.flagged, mat2str(g.sides)}; %#ok<AGROW>
                end
                kind = 'detection';
                if any(strcmp(cases{c}, controls))
                    kind = 'false alarm';
                end
                rows(end+1, :) = {cases{c}, kind, lambda, s, realizations, ...
                    mean(flagged), mean(fast), median(cell2mat(runs(end-realizations+1:end, 5)))}; %#ok<AGROW>
            end
        end
    end
    rates = cell2table(rows, 'VariableNames', {'case_id', 'kind', 'lambda', ...
        'noise_sd_ohm', 'realizations', 'flagged_rate', 'fast_side_rate', ...
        'median_rss_ratio'});
    runs = cell2table(runs, 'VariableNames', {'case_id', 'lambda', 'noise_sd_ohm', ...
        'realization', 'rss_ratio', 'R_inf_score', 'rss_drop_score', 'flagged', 'sides'});

    fprintf('| Case | Kind | lambda | noise SD [ohm] | n | flagged | fast side | median rss ratio |\n');
    fprintf('|---|---|---|---|---|---|---|---|\n');
    for r = 1:height(rates)
        fprintf('| %s | %s | %g | %g | %d | %.0f %% | %.0f %% | %.3f |\n', ...
            rates.case_id{r}, rates.kind{r}, rates.lambda(r), rates.noise_sd_ohm(r), ...
            rates.realizations(r), 100*rates.flagged_rate(r), ...
            100*rates.fast_side_rate(r), rates.median_rss_ratio(r));
    end
end
