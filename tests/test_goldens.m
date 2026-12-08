function tests = test_goldens
%TEST_GOLDENS Consistency checks on the frozen golden data.
%   These tests read only tests/golden/*.mat. They check that the frozen
%   inputs and results are internally consistent, so that the other tests
%   can compare DRTtools against them with confidence.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    testCase.TestData.folder = fullfile(fileparts(mfilename('fullpath')), 'golden');
    testCase.TestData.data = load(fullfile(testCase.TestData.folder, 'datasets.mat'));
end

function testTotalSizeIsBelowFiveMegabytes(testCase)
    files = dir(fullfile(testCase.TestData.folder, '*.mat'));
    testCase.verifyLessThan(sum([files.bytes]), 5*2^20);
end

function testDatasetGrids(testCase)
    data = testCase.TestData.data;
    for name = fieldnames(data).'
        ds = data.(name{1});
        testCase.verifyTrue(all(diff(ds.freq) < 0), name{1});
        testCase.verifyEqual(ds.tau_reciprocal_frequency, sort(1./ds.freq), ...
            'RelTol', 1e-14);
        % The stored extended grid continues 1/(2*pi*f) at least one decade
        % past each end of the measured window.
        window = [1/(2*pi*ds.freq(1)), 1/(2*pi*ds.freq(end))];
        tg = ds.tau_extended_window;
        testCase.verifyGreaterThanOrEqual(log10(window(1)/tg(1)), 1 - 1e-9);
        testCase.verifyGreaterThanOrEqual(log10(tg(end)/window(2)), 1 - 1e-9);
        testCase.verifyEqual(interp1(log(tg), log(tg), log(window)), log(window), ...
            'AbsTol', 1e-9);
        testCase.verifyTrue(all(diff(ds.tau_fine) > 0));
    end
end

function testSyntheticDatasets(testCase)
    data = testCase.TestData.data;
    [f, Z] = make_zarc_data();
    testCase.verifyEqual(data.zarc.freq, f);
    testCase.verifyEqual(complex(data.zarc.Z_re, data.zarc.Z_im), Z);
    noise = complex(data.zarc_noisy.Z_re, data.zarc_noisy.Z_im) - Z;
    relative = [real(noise); imag(noise)]./[abs(Z); abs(Z)];
    testCase.verifyEqual(std(relative), 0.01, 'RelTol', 0.15);
    % Single RC with tau = 0.5/f_max: -Z'' peaks at f = 1/(2*pi*tau).
    rc = data.rc_pinned;
    Zrc = 1 + 10./(1 + 1i*2*pi*rc.freq*(0.5/max(rc.freq)));
    testCase.verifyEqual(complex(rc.Z_re, rc.Z_im), Zrc, 'RelTol', 1e-14);
end

function testFitResidualsAndPositivity(testCase)
    data = testCase.TestData.data;
    for name = fieldnames(data).'
        ds = data.(name{1});
        cases = load_cases(testCase, ['fit_drt_' name{1} '.mat'], 'cases');
        testCase.verifyNumElements(cases, 60);
        for c = cases.'
            testCase.verifyEqual(c.tau_basis, ds.(['tau_' c.grid]));
            testCase.verifyEqual(c.res_re, c.Z_fit_re - ds.Z_re, 'AbsTol', 1e-10*max(abs(ds.Z_re)));
            testCase.verifyEqual(c.res_im, c.Z_fit_im - ds.Z_im, 'AbsTol', 1e-10*max(abs(ds.Z_re)));
            testCase.verifyGreaterThanOrEqual(c.x(3:end), -1e-10*max(c.x(3:end)));
            testCase.verifyEqual(c.tau_fine, ds.tau_fine);
            if ~c.inductance || strcmp(c.data_used, 'Re Data')
                testCase.verifyEqual(c.x(1), 0);
            end
            if strcmp(c.data_used, 'Im Data')
                testCase.verifyEqual(c.x(2), 0);
            end
        end
    end
end

function testBayesianBandsBracketMean(testCase)
    for name = {'zarc_noisy', 'lib'}
        b = load(fullfile(testCase.TestData.folder, ['bayes_' name{1} '.mat']));
        for tag = {'', '_eval', '_measurement'}
            lo = b.(['gamma_lo' tag{1}]);
            hi = b.(['gamma_hi' tag{1}]);
            mu = b.(['gamma_mean' tag{1}]);
            tol = 1e-12*max(hi);
            testCase.verifyTrue(all(lo <= mu + tol & mu <= hi + tol), name{1});
            testCase.verifyGreaterThanOrEqual(lo, -tol);
        end
    end
end

function testBhtScoresAndHyperparameters(testCase)
    for name = {'zarc_noisy', 'lib'}
        runs = load_cases(testCase, ['bht_' name{1} '.mat'], 'runs');
        testCase.verifyEqual([runs.max_attempts], [20 20 8]);
        for r = runs.'
            scores = [r.score_s_res_re; r.score_s_res_im; r.score_s_mu_re; ...
                r.score_s_mu_im; r.score_s_HD_re; r.score_s_HD_im; ...
                r.score_s_JSD_re; r.score_s_JSD_im];
            testCase.verifyTrue(all(scores >= 0 & scores <= 1));
            testCase.verifyGreaterThan(r.hyperparameters, 0);
            testCase.verifySize(r.hyperparameters, [2 5]);
        end
    end
end

function testSelectionPicksFromGrid(testCase)
    for name = {'zarc_noisy', 'lib'}
        s = load_cases(testCase, ['selection_' name{1} '.mat'], 'selection');
        testCase.verifyEqual({s.rule}, {'minimum_mean', 'one_standard_error'});
        [gap, chosen] = min(abs(log(s(1).rho_grid/s(1).selected_rho)));
        testCase.verifyEqual(gap, 0, 'AbsTol', 1e-12);
        % Min-CV picks the smallest mean score (up to the golden tie tolerance).
        testCase.verifyEqual(s(1).scores(chosen), min(s(1).scores), 'RelTol', 1e-12);
        % The one-standard-error rule never selects less regularization.
        testCase.verifyGreaterThanOrEqual(s(2).selected_rho, s(1).selected_rho);
        testCase.verifyGreaterThan([s.selected_lambda], 0);
    end
end

function testPeakCurvesAreSumsOfGaussians(testCase)
    g = load(fullfile(testCase.TestData.folder, 'peaks_lib.mat'));
    testCase.verifyEqual([g.peaks.peak_count], 1:4);
    for p = g.peaks.'
        P = p.p_result;
        testCase.verifySize(P, [3 p.peak_count]);
        curve = sum(P(1, :).*exp(-(log(g.tau_fine) - P(2, :)).^2./(2*P(3, :).^2)), 2);
        testCase.verifyEqual(p.gamma_fit, curve, 'AbsTol', 1e-10*max(curve));
    end
end

function testExportRowsMatchResults(testCase)
    folder = testCase.TestData.folder;
    e = load(fullfile(folder, 'export_lib.mat'));
    g = load(fullfile(folder, 'peaks_lib.mat'));
    b = load(fullfile(folder, 'bayes_lib.mat'));
    freq = testCase.TestData.data.lib.freq;
    % Column 1 is tau; the simple fine table is the reported Tikhonov DRT.
    testCase.verifyEqual(e.simple_fine_1, [g.tau_fine, g.gamma_target], 'RelTol', 1e-12);
    testCase.verifyEqual(e.simple_measurement_1(:, 1), 1./(2*pi*freq), 'RelTol', 1e-12);
    % Bayesian columns 3:5 are the posterior mean, upper and lower band.
    testCase.verifyEqual(e.credit_fine_1(:, 3:5), ...
        [b.gamma_mean_eval, b.gamma_hi_eval, b.gamma_lo_eval], 'RelTol', 1e-12);
    testCase.verifyEqual(e.credit_measurement_1(:, 3:5), ...
        [b.gamma_mean_measurement, b.gamma_hi_measurement, b.gamma_lo_measurement], ...
        'RelTol', 1e-12);
    testCase.verifySize(e.BHT_fine_1, [numel(g.tau_fine), 3]);
    testCase.verifySize(e.BHT_measurement_1, [numel(freq), 3]);
    % Peak table: index, then [height mu_ln_tau sigma_ln_tau] of the 3-peak fit.
    testCase.verifyEqual(e.peak_fine_1(:, 1:4), [(1:3).', g.peaks(3).p_result.'], ...
        'RelTol', 1e-12);
    testCase.verifyEqual(e.peak_measurement_1, e.peak_fine_1);
end

function cases = load_cases(testCase, file, variable)
    s = load(fullfile(testCase.TestData.folder, file), variable);
    cases = s.(variable);
end
