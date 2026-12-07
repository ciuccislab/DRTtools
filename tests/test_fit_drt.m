function tests = test_fit_drt
%TEST_FIT_DRT fit_drt, map_array_to_gamma, drt_display and the fit diagnostics.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.root = root;
    testCase.TestData.golden = fullfile(root, 'tests', 'golden');
    testCase.TestData.data = load(fullfile(testCase.TestData.golden, 'datasets.mat'));
end

function quiet(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
        'DRTtools:GridEdgePeak', 'DRTtools:OpenLowFrequencyTail', 'DRTtools:FitNotIdentifiable', ...
        'DRTtools:NoiseScaleUndefined'}));
end

function [freq, Z] = lib_data(testCase)
    ds = testCase.TestData.data.lib;
    freq = ds.freq;
    Z = complex(ds.Z_re, ds.Z_im);
end

%% map_array_to_gamma (ported from test_map_array_to_gamma)

function testGaussianUnitCoefficientPeaksAtBasisNode(testCase)
    tau_basis = logspace(-4, 2, 13).';
    coefficients = zeros(size(tau_basis));
    coefficients(7) = 1;
    epsilon = compute_epsilon(tau_basis, 0.5, 'Gaussian', 'FWHM Coefficient');
    [gamma, tau_mapped] = map_array_to_gamma(tau_basis, tau_basis, coefficients, ...
        epsilon, 'Gaussian');
    [peak_value, peak_index] = max(gamma);
    testCase.verifyGreaterThan(min(gamma), 0);
    testCase.verifyEqual(peak_index, 7);
    testCase.verifyEqual(peak_value, 1, 'AbsTol', 10*eps);
    testCase.verifyEqual(tau_mapped, tau_basis);
end

function testGaussianMapsUnrelatedEvaluationGrid(testCase)
    tau_basis = [1e-5; 4e-4; 0.013; 0.8; 12; 900];
    tau_eval = [3e-6; 7e-5; 0.002; 0.09; 2.7; 70; 2000];
    coefficients = [0.2; -0.1; 0.7; 1.1; 0.4; -0.3];
    epsilon = 0.73;
    gamma = map_array_to_gamma(tau_eval, tau_basis, coefficients, epsilon, 'Gaussian');
    expected = exp(-(epsilon*(log(tau_eval) - log(tau_basis).')).^2)*coefficients;
    testCase.verifyEqual(gamma, expected, 'AbsTol', 100*eps(max(abs(expected))));
    testCase.verifySize(gamma, [numel(tau_eval), 1]);
end

function testPiecewiseLinearNodalIdentity(testCase)
    tau_basis = [1e-4; 7e-4; 0.02; 0.3; 8];
    basis = map_array_to_gamma(tau_basis, tau_basis, eye(5), 1, 'Piecewise linear');
    testCase.verifyEqual(basis, eye(5), 'AbsTol', 8*eps);
end

function testPiecewiseLinearInterpolatesKnownLinearLogTauProfile(testCase)
    tau_basis = logspace(-4, 2, 7).';
    tau_eval = logspace(-4, 2, 71).';
    gamma = map_array_to_gamma(tau_eval, tau_basis, 2.3 - 0.7*log(tau_basis), 1, ...
        'Piecewise linear');
    testCase.verifyEqual(gamma, 2.3 - 0.7*log(tau_eval), 'AbsTol', 2e-14);
end

function testPiecewiseLinearIsZeroOutsideSupport(testCase)
    % 2.0.10 refused to evaluate here; the hat interpolant is zero there.
    tau_basis = [1e-3; 1e-2; 1e-1; 1];
    gamma = map_array_to_gamma([5e-4; 2e-3; 3], tau_basis, ones(4, 1), 1, ...
        'Piecewise linear');
    testCase.verifyEqual(gamma, [0; 1; 0], 'AbsTol', 1e-15);
end

function testDescendingBasisMapsAfterCoefficientPermutation(testCase)
    tau_basis = [1e-4; 8e-4; 0.03; 0.7; 20];
    tau_eval = logspace(-4, log10(20), 53).';
    coefficients = [0.1; 0.6; 1.4; 0.9; 0.2];
    for kernel = {'Piecewise linear', 'C2 Matern'}
        ascending = map_array_to_gamma(tau_eval, tau_basis, coefficients, 1, kernel{1});
        descending = map_array_to_gamma(tau_eval, flipud(tau_basis), ...
            flipud(coefficients), 1, kernel{1});
        testCase.verifyEqual(descending, ascending, 'AbsTol', 2e-14);
    end
end

function testCoefficientMatrixMapsColumnwise(testCase)
    tau_basis = logspace(-3, 1, 9).';
    X = rand(RandStream('twister', 'Seed', 1), 9, 4);
    tau_eval = logspace(-4, 2, 31).';
    for kernel = {'Gaussian', 'Piecewise linear'}
        G = map_array_to_gamma(tau_eval, tau_basis, X, 2, kernel{1});
        testCase.verifySize(G, [31, 4]);
        testCase.verifyEqual(G(:, 3), map_array_to_gamma(tau_eval, tau_basis, ...
            X(:, 3), 2, kernel{1}), 'AbsTol', 1e-14);
    end
    testCase.verifyError(@() map_array_to_gamma(tau_eval, tau_basis, ones(8, 1), 2, ...
        'Gaussian'), 'DRTtools:InvalidDRTCoefficients');
end

%% drt_display

function testSixDisplayTypes(testCase)
    tau = logspace(-6, 2, 400).';
    gamma = 3*exp(-(log(tau/1e-2)).^2/2);
    f_char = 1./(2*pi*tau);
    % Formulas and labels of the 2.0.10 export (format_drt_export) and GUI.
    expected = {tau, gamma; f_char, gamma; tau, gamma./tau; f_char, gamma./f_char; ...
        1./tau, gamma; 1./tau, gamma.*tau};
    y_labels = {'\gamma(ln \tau) / \Omega', '\gamma(ln \tau) / \Omega', ...
        '{\itg}_{\tau}(\tau) / (\Omega s^{\minus1})', ...
        '{\itg}_{f}({\itf}_{char}) / (\Omega Hz^{\minus1})', ...
        '\gamma(ln \tau) / \Omega', '{\itg}_{1/\tau}(\tau^{\minus1}) / (\Omega s)'};
    x_labels = {'\tau / s', '{\itf}_{char} / Hz', '\tau / s', '{\itf}_{char} / Hz', ...
        '\tau^{\minus1} / s^{\minus1}', '\tau^{\minus1} / s^{\minus1}'};
    resistance = trapz(log(tau), gamma);
    for type = 1:6
        [x, y, labels] = drt_display(tau, gamma, type);
        testCase.verifyEqual(x, expected{type, 1}, 'RelTol', 1e-15);
        testCase.verifyEqual(y, expected{type, 2}, 'RelTol', 1e-15);
        testCase.verifyEqual(labels, {x_labels{type}, y_labels{type}});
        % Every display integrates to the same resistance in its own variable.
        if any(type == [3, 4, 6])
            testCase.verifyEqual(abs(trapz(x, y)), resistance, 'RelTol', 1e-3);
        end
    end
    testCase.verifyError(@() drt_display(tau, gamma, 7), 'DRTtools:InvalidDRTType');
end

%% fit_drt (ported from test_reconstruction, test_solver_conditioning,
%% test_active_mask, test_noise_scale, test_data_weighting)

function testZarcDefaultFit(testCase)
    [freq, Z] = make_zarc_data();
    % The noise-free ZARC has a DRT tail past the fast end of tau = 1/f; the
    % grid check sees it (R_inf moves towards its true 5 ohm on the
    % extended grid).
    result = testCase.verifyWarning(@() fit_drt(freq, Z, struct()), 'DRTtools:GridSupport');
    testCase.verifyEqual(result.diagnostics.grid_check.sides, -1);
    testCase.verifyLessThan(abs(result.diagnostics.grid_check.R_inf(2) - 5), ...
        abs(result.R_inf - 5));
    testCase.verifyEqual(result.active(1:2), [false; true]);
    testCase.verifyEqual(result.x(1), 0);
    testCase.verifyTrue(isnan(result.L));
    testCase.verifyEqual(result.R_inf, 5, 'AbsTol', 0.25);
    testCase.verifyLessThan(norm(real(result.residual))/norm(real(Z)), 0.05);
    testCase.verifyLessThan(norm(imag(result.residual))/norm(imag(Z)), 0.05);
    testCase.verifyGreaterThan(result.sigma_noise, 0);
    testCase.verifyTrue(result.uncertainty_available);
    testCase.verifyTrue(all(isfinite(result.posterior_precision(:))));
    testCase.verifyTrue(all(isfinite(result.posterior_mean)));
    testCase.verifyEqual(result.tau_basis, sort(1./freq));
    testCase.verifyEqual(result.grid_description.policy, 'reciprocal_frequency');
    testCase.verifyEqual(result.diagnostics.margins, ...
        [result.grid_description.fast_margin_decades, ...
         result.grid_description.slow_margin_decades], 'AbsTol', 1e-12);
    testCase.verifyEqual(result.diagnostics.peaks(:, 1), 1e-2, 'RelTol', 0.05);
    testCase.verifyFalse(any(result.diagnostics.pinned));
    testCase.verifyEqual(result.software_version, strtrim(fileread(fullfile(testCase.TestData.root, 'VERSION'))));
    testCase.verifyEqual(result.Z_fit - result.Z, result.residual);
    testCase.verifyTrue(all(diff(result.tau_fine) > 0));
    testCase.verifyLessThan(result.tau_fine(1), result.tau_basis(1));
    testCase.verifyGreaterThan(result.tau_fine(end), result.tau_basis(end));
end

function testLibDefaultFitAndExplicitLegacyGrid(testCase)
    quiet(testCase);
    [freq, Z] = lib_data(testCase);
    explicit = fit_drt(freq, Z, struct('tau_grid', make_tau_grid(freq, 'reciprocal_frequency')));
    testCase.verifyEqual(explicit.tau_basis, sort(1./freq));
    testCase.verifyEqual(explicit.grid_description.policy, 'explicit');
    result = fit_drt(freq, Z, struct());
    testCase.verifyEqual(result.tau_basis, sort(1./freq));
    testCase.verifyEqual(result.x, explicit.x);
    testCase.verifyEqual(result.diagnostics.margins, [-1, 1]*log10(2*pi), 'AbsTol', 1e-12);
    % The slow end matters on these data: a custom range one decade past
    % the window is at least as close to the data as the legacy grid.
    wide = fit_drt(freq, Z, struct('tau_grid', struct('mode', 'custom_range', ...
        'tau_min_s', 0.1/(2*pi*max(freq)), 'tau_max_s', 10/(2*pi*min(freq)), ...
        'points_per_decade', 10)));
    testCase.verifyLessThanOrEqual(norm(wide.residual), 1.01*norm(result.residual));
    testCase.verifyGreaterThanOrEqual(min(result.x(3:end)), 0);
    testCase.verifyTrue(all(isfinite(result.Z_fit)));
    testCase.verifyTrue(result.diagnostics.open_tail);
end

function testEveryKernelAndOrderFitsLibData(testCase)
    quiet(testCase);
    [freq, Z] = lib_data(testCase);
    names = {'0th-order L2', '1st-order L2', '2nd-order L2'};
    for kernel = drt_kernels().'
        for order = kernel.orders
            result = fit_drt(freq, Z, struct('rbf_type', kernel.name, ...
                'penalty_type', names{order + 1}));
            label = sprintf('%s / %d', kernel.name, order);
            testCase.verifyTrue(all(isfinite(result.x)), label);
            testCase.verifyTrue(all(isfinite(result.gamma_fine)), label);
            testCase.verifyTrue(all(isfinite(result.Z_fit)), label);
            testCase.verifyLessThan(norm(result.residual)/norm(Z), 0.05, label);
        end
    end
end

function testZarcInversionRecoversAnalyticDrtOnInterior(testCase)
    [freq, Z, gamma_true, tau_true] = make_zarc_data();
    result = fit_drt(freq, Z, struct('rbf_type', 'Piecewise linear', 'lambda', 1e-3, ...
        'tau_grid', tau_true));
    gamma_fit = map_array_to_gamma(tau_true, result.tau_basis, result.x(3:end), ...
        result.epsilon, result.rbf_type);
    decades = log10(tau_true);
    interior = decades >= min(decades) + 0.5 & decades <= max(decades) - 0.5;
    testCase.verifyLessThan(norm(gamma_fit(interior) - gamma_true(interior))/ ...
        norm(gamma_true(interior)), 0.10);
    resistance = abs(trapz(log(tau_true(interior)), gamma_fit(interior)));
    testCase.verifyLessThan(abs(resistance - 50)/50, 0.002);
end

function testNarrowPwlHatReconstructsSingleRcLimitAndItsExactInterpolant(testCase)
    R = 27;
    tau_0 = 0.025;
    h = 0.2;
    nodes = log(tau_0) + [-h; 0; h];
    freq = 1/(2*pi*tau_0)*logspace(2, -2, 41).';
    [A_re, A_im] = assemble_A(freq, exp(nodes), 1, 'Piecewise linear');
    actual = complex(A_re, A_im)*[0; 0; 0; R/h; 0];
    direct = zeros(size(actual));
    for row = 1:numel(freq)
        omega = 2*pi*freq(row);
        integrand = @(u) R*(h - abs(u - nodes(2)))/h^2./(1 + 1i*omega*exp(u));
        direct(row) = integral(integrand, nodes(1), nodes(2), 'RelTol', 2e-13, ...
            'AbsTol', 1e-14) + integral(integrand, nodes(2), nodes(3), ...
            'RelTol', 2e-13, 'AbsTol', 1e-14);
    end
    single_rc = R./(1 + 1i*2*pi*freq*tau_0);
    testCase.verifyEqual(actual, direct, 'RelTol', 4e-9, 'AbsTol', 4e-11);
    testCase.verifyLessThan(norm(real(actual - single_rc))/norm(real(single_rc)), 9e-4);
    testCase.verifyLessThan(norm(imag(actual - single_rc))/norm(imag(single_rc)), 2.4e-3);
end

function testInputOrderNormalizesToSameSolution(testCase)
    [freq_full, Z_full] = make_zarc_data();
    freq = freq_full(31:4:99);
    Z = Z_full(31:4:99);
    sd = 0.01*(1:numel(freq)).';
    opts = struct('rbf_type', 'Piecewise linear', 'lambda', 1e-3, 'weights', sd);
    descending = fit_drt(freq, Z, opts);
    opts.weights = flipud(sd);
    ascending = fit_drt(flipud(freq), flipud(Z), opts);
    order = randperm(RandStream('twister', 'Seed', 918), numel(freq));
    opts.weights = sd(order);
    scrambled = fit_drt(freq(order), Z(order), opts);
    for r = [ascending, scrambled]
        testCase.verifyEqual(r.freq, freq);
        testCase.verifyEqual(r.Z, Z);
        testCase.verifyEqual(r.x, descending.x, 'RelTol', 1e-11, 'AbsTol', 1e-11);
        testCase.verifyEqual(r.Z_fit, descending.Z_fit, 'RelTol', 1e-12, 'AbsTol', 1e-12);
    end
end

function testCleanZarcMatchesUnscaledQuadprogFormulation(testCase)
    % The normal-equation QP that the legacy code and 2.0.10 before
    % hardening solved, built independently from the public matrices.
    [freq, Z] = make_zarc_data();
    result = fit_drt(freq, Z, struct());
    [A_re, A_im] = assemble_A(freq, result.tau_basis, result.epsilon, 'Gaussian');
    A_re(:, 2) = 1;
    M = assemble_penalty(result.tau_basis, result.epsilon, 'Gaussian', 1);
    active = result.active;
    A = [A_re(:, active); A_im(:, active)];
    b = [real(Z); imag(Z)];
    H = 2*(A.'*A + 1e-3*M(active, active));
    opts = optimoptions('quadprog', 'Display', 'off', 'OptimalityTolerance', 1e-12, ...
        'ConstraintTolerance', 1e-12, 'StepTolerance', 1e-14);
    [reference, ~, exitflag] = quadprog((H + H.')/2, -2*A.'*b, [], [], [], [], ...
        zeros(nnz(active), 1), [], [], opts);
    testCase.verifyGreaterThan(exitflag, 0);
    testCase.verifyLessThanOrEqual(norm(A*result.x(active) - A*reference)/norm(A*reference), 2e-6);
end

function testIllScaledInductanceFit(testCase)
    quiet(testCase);
    freq = logspace(12, -6, 37).';
    L = 2e-6;
    Z = 4 + 30./(1 + (1i*2*pi*freq*2e-3).^0.82) + 1i*2*pi*freq*L;
    result = fit_drt(freq, Z, struct('inductance', true, 'rbf_type', 'Piecewise linear', ...
        'lambda', 1e-3));
    testCase.verifyTrue(all(isfinite(result.x)));
    testCase.verifyEqual(result.L, L, 'RelTol', 1e-3);
    testCase.verifyEqual(result.R_inf, 4, 'RelTol', 0.02);
    testCase.verifyLessThan(norm(result.residual)/norm(Z), 1e-3);
end

function testAllModeAndInductanceMasks(testCase)
    quiet(testCase);
    [freq_full, Z_full] = make_zarc_data();
    freq = freq_full(31:3:106);
    Z = Z_full(31:3:106);
    modes = {'Combined Re-Im Data', 'Combined Re-Im Data', 'Re Data', 'Re Data', ...
        'Im Data', 'Im Data'};
    inductance = [false, true, false, true, false, true];
    expected = {[false; true], [true; true], [false; true], [false; true], ...
        [false; false], [true; false]};
    for k = 1:6
        result = fit_drt(freq, Z, struct('data_used', modes{k}, ...
            'inductance', inductance(k), 'rbf_type', 'Piecewise linear'));
        inactive = ~result.active;
        testCase.verifyEqual(result.active, [expected{k}; true(numel(result.tau_basis), 1)]);
        testCase.verifyEqual(result.x(inactive), zeros(nnz(inactive), 1));
        testCase.verifyEqual(isnan([result.L; result.R_inf]), ~expected{k});
        testCase.verifyEqual(result.posterior_mean(inactive), zeros(nnz(inactive), 1));
        testCase.verifyEqual(result.posterior_precision(inactive, :), ...
            zeros(nnz(inactive), numel(result.active)));
        testCase.verifyTrue(all(any(result.posterior_precision(result.active, :), 2)));
    end
end

function testNoiseFreeRcTo5MHzWithAndWithoutInductance(testCase)
    % Acceptance test V1 of the 2.1.6 assessment: a noise-free RC at 152
    % frequencies from 5 MHz to 20 Hz, with L = 0 and L = 2e-7 H in the
    % data, fitted with inductance on and off on both named grids. The
    % verification report found a nonfinite result in pyDRTtools here;
    % fit_drt gives finite results.
    quiet(testCase);
    freq = logspace(log10(5e6), log10(20), 152).';
    for L = [0, 2e-7]
        Z = 10 + 100./(1 + 1i*2*pi*freq*1e-5) + 1i*2*pi*freq*L;
        for grid = {'reciprocal_frequency', 'characteristic_time'}
            for inductance = [false, true]
                label = sprintf('L = %g, %s, inductance %d', L, grid{1}, inductance);
                result = fit_drt(freq, Z, struct('inductance', inductance, ...
                    'tau_grid', grid{1}));
                testCase.verifyTrue(all(isfinite(result.x)), label);
                testCase.verifyTrue(all(isfinite(result.gamma_fine)), label);
                testCase.verifyTrue(all(isfinite(result.Z_fit)), label);
                testCase.verifyTrue(isfinite(result.R_inf), label);
                testCase.verifyEqual(isfinite(result.L), inductance, label);
                testCase.verifyTrue(isfinite(result.sigma_noise), label);
            end
        end
    end
end

function testNoiseFreeFitUsesPositiveFloor(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.CurrentFolderFixture( ...
        fullfile(testCase.TestData.root, 'src', 'private')));
    A = [ones(8, 1), (1:8).'];
    P = 1e-3*diag([0, 1]);
    data = A*[2; 0.25];
    [sigma, dof] = noise_scale(zeros(8, 1), A, P, data);
    S = A*((A.'*A + P)\A.');
    testCase.verifyEqual(sigma, 1e-10*norm(data, inf), 'RelTol', 10*eps);
    testCase.verifyEqual(dof, 8 - 2*trace(S) + sum(S(:).^2), 'AbsTol', 1e-12);
end

function testConstantMisfitIsNotDemeaned(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.CurrentFolderFixture( ...
        fullfile(testCase.TestData.root, 'src', 'private')));
    A = ones(6, 1);
    residual = 0.5*ones(6, 1);
    [sigma, dof] = noise_scale(residual, A, 1e-3, 10*ones(6, 1));
    S = A*((A.'*A + 1e-3)\A.');
    expected_dof = 6 - 2*trace(S) + sum(S(:).^2);
    testCase.verifyEqual(dof, expected_dof, 'AbsTol', 10*eps);
    testCase.verifyEqual(sigma, sqrt(sum(residual.^2)/expected_dof), 'RelTol', 10*eps);
end

function testInjectedGaussianNoiseOnZarc(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.CurrentFolderFixture( ...
        fullfile(testCase.TestData.root, 'src', 'private')));
    [freq, Z] = make_zarc_data();
    tau = 1./(2*pi*freq);
    [A_re, A_im] = assemble_A(freq, tau, 1, 'Piecewise linear');
    A_re(:, 2) = 1;
    M = assemble_penalty(tau, 1, 'Piecewise linear', 1);
    active = [false; true; true(numel(freq), 1)];
    A = [A_re(:, active); A_im(:, active)];
    P = 1e-3*full(M(active, active));
    noisy = [real(Z); imag(Z)] + 0.2*randn(RandStream('twister', 'Seed', 0), 2*numel(freq), 1);
    residual = A*((A.'*A + P)\(A.'*noisy)) - noisy;
    testCase.verifyEqual(noise_scale(residual, A, P, noisy), 0.2, 'RelTol', 0.25);
end

function testFitRecoversInjectedNoise(testCase)
    % Independent noise of std 0.01*|Z| on Z' and Z'' (the zarc_noisy
    % golden): the pooled estimate is the rms std, 0.01*rms|Z|.
    ds = testCase.TestData.data.zarc_noisy;
    Z = complex(ds.Z_re, ds.Z_im);
    result = fit_drt(ds.freq, Z, struct());
    testCase.verifyEqual(result.sigma_noise, 0.01*sqrt(mean(abs(Z).^2)), 'RelTol', 0.1);
end

function testNoiseExcludesRegularizationBias(testCase)
    % On the exact two-RC spectrum at lambda = 1e-2 (2nd order, [1e-7, 100] s,
    % 10 per decade) the residual is smoothing bias: sigma from the fit
    % residual was 0.505 ohm, the low-bias reference gives below 0.1 ohm. On
    % the noisy data_ZARC.csv the estimate stays at the noise, about 0.55 ohm.
    % lambda itself is unchanged: the MAP equals the fit at the same lambda.
    quiet(testCase);
    samples = fullfile(testCase.TestData.root, 'import file samples');
    opts = struct('penalty_type', '2nd-order L2', 'lambda', 1e-2, 'tau_grid', ...
        struct('mode', 'custom_range', 'tau_min_s', 1e-7, 'tau_max_s', 100, ...
        'points_per_decade', 10));
    [freq, Z] = read_eis_file(fullfile(samples, 'synthetic', 'quickstart_two_rc.csv'));
    two_rc = fit_drt(freq, Z, opts);
    testCase.verifyLessThan(two_rc.sigma_noise, 0.1);
    testCase.verifyGreaterThan(two_rc.sigma_noise, 1e-6*rms([real(Z); imag(Z)]));
    testCase.verifyGreaterThan(sqrt(mean([real(two_rc.residual); imag(two_rc.residual)].^2)), 0.4);
    [freq, Z] = read_eis_file(fullfile(samples, 'csv files', 'data_ZARC.csv'));
    zarc = fit_drt(freq, Z, opts);
    testCase.verifyEqual(zarc.sigma_noise, 0.55, 'RelTol', 0.05);
    % noise-free data: the floor keeps the posterior precision finite
    exact = fit_drt(freq, 10 + 50./(1 + (1i*2*pi*freq*1e-2).^0.8), opts);
    testCase.verifyGreaterThanOrEqual(exact.sigma_noise, ...
        1e-6*rms([real(exact.Z); imag(exact.Z)])*(1 - 1e-12));
    testCase.verifyTrue(exact.uncertainty_available);
end

function testNoiseEstimateDoesNotDependOnInductanceColumn(testCase)
    % ZARC without inductance on [1e-3, 1e5] Hz with noise of std 0.01 ohm
    % on Z' and Z''. Fitting L (which comes out near zero) must not change
    % sigma_noise: lambda_ref is scaled by the DRT columns only. With the
    % inductance column 2*pi*f in that scale the reference fit was skipped
    % and sigma_noise kept the smoothing bias (0.064 instead of 0.0093 ohm).
    quiet(testCase);
    [freq, Z] = make_zarc_data(2);
    noise = 0.01*randn(RandStream('twister', 'Seed', 7), numel(freq), 2);
    Z = Z + complex(noise(:, 1), noise(:, 2));
    opts = struct('lambda', 1e-2);
    without_L = fit_drt(freq, Z, opts);
    opts.inductance = true;
    with_L = fit_drt(freq, Z, opts);
    testCase.verifyLessThan(abs(with_L.L), 1e-12);
    testCase.verifyEqual(with_L.sigma_noise, without_L.sigma_noise, 'RelTol', 0.1);
    testCase.verifyEqual(without_L.sigma_noise, 0.01, 'RelTol', 0.2);
end

function testNoiseEstimateDoesNotDependOnFrequencyUnit(testCase)
    % The same spectrum in MHz instead of Hz, with tau (the default 1/f grid)
    % rescaled with it: only the inductance column changes, by 1e-6, so
    % sigma_noise must not move.
    quiet(testCase);
    [freq, Z] = make_zarc_data(2);
    noise = 0.01*randn(RandStream('twister', 'Seed', 7), numel(freq), 2);
    Z = Z + complex(noise(:, 1), noise(:, 2));
    opts = struct('lambda', 1e-2, 'inductance', true);
    hz = fit_drt(freq, Z, opts);
    mhz = fit_drt(1e-6*freq, Z, opts);
    testCase.verifyEqual(mhz.tau_basis, 1e6*hz.tau_basis, 'RelTol', 1e-12);
    testCase.verifyEqual(mhz.sigma_noise, hz.sigma_noise, 'RelTol', 1e-4);
end

function [freq, Z] = noisy_two_arc_data()
    [freq, Z] = make_zarc_data(2);
    noise = 0.05*randn(RandStream('twister', 'Seed', 1), numel(freq), 2);
    Z = Z + complex(noise(:, 1), noise(:, 2));
end

function testFitDoesNotDependOnImpedanceUnit(testCase)
    % The same spectrum in units from micro-ohm to giga-ohm: gamma and
    % sigma_noise scale with the unit to 1e-10 (measured 1e-14). The solve
    % stopped on an absolute tolerance before, so gamma moved by 14 % at
    % 1e-6 and spectra of 1e6 ohm and more failed (FitSolverFailed).
    quiet(testCase);
    [freq, Z] = noisy_two_arc_data();
    reference = fit_drt(freq, Z);
    for s = [1e-6, 1e-3, 1e6, 1e9]
        r = fit_drt(freq, s*Z);
        label = sprintf('s = %g', s);
        testCase.verifyLessThanOrEqual(norm(r.gamma_fine - s*reference.gamma_fine)/ ...
            norm(s*reference.gamma_fine), 1e-10, label);
        testCase.verifyEqual(r.sigma_noise, s*reference.sigma_noise, 'RelTol', 1e-10, label);
    end
end

function testSelectionDoesNotDependOnImpedanceUnit(testCase)
    quiet(testCase);
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
        {'DRTtools:SelectionFallback', 'DRTtools:SelectionAtGridBoundary'}));
    [freq, Z] = noisy_two_arc_data();
    ohm = select_lambda_cv(freq, Z);
    megaohm = select_lambda_cv(freq, 1e6*Z);
    testCase.verifyEqual(megaohm.rho, ohm.rho);
    testCase.verifyEqual(megaohm.mean, 1e12*ohm.mean, 'RelTol', 1e-8);
end

function testDiagonalWeightsMatchExplicitPrewhitening(testCase)
    [freq, Z] = make_zarc_data(4);
    sd = 0.05 + abs(Z).*linspace(0.01, 0.03, numel(Z)).';
    result = fit_drt(freq, Z, struct('rbf_type', 'C2 Matern', 'weights', sd));
    [A_re, A_im] = assemble_A(freq, result.tau_basis, result.epsilon, 'C2 Matern');
    A_re(:, 2) = 1;
    M = assemble_penalty(result.tau_basis, result.epsilon, 'C2 Matern', 1);
    active = result.active;
    sd = sd*sqrt(mean(1./sd.^2));   % the weights 1./sd scaled to unit mean square
    A = [A_re(:, active); A_im(:, active)]./[sd; sd];
    b = [real(Z); imag(Z)]./[sd; sd];
    H = 2*(A.'*A + 1e-3*M(active, active));
    opts = optimoptions('quadprog', 'Display', 'off', 'OptimalityTolerance', 1e-12, ...
        'ConstraintTolerance', 1e-12, 'StepTolerance', 1e-14);
    reference = quadprog((H + H.')/2, -2*A.'*b, [], [], [], [], zeros(nnz(active), 1), ...
        [], [], opts);
    testCase.verifyLessThanOrEqual(norm(A*result.x(active) - A*reference)/norm(A*reference), 1e-6);
end

function testUnitAndRelativeWeights(testCase)
    [freq, Z] = make_zarc_data(5);
    opts = struct('rbf_type', 'Piecewise linear');
    identity = fit_drt(freq, Z, opts);
    opts.weights = 1;
    testCase.verifyEqual(fit_drt(freq, Z, opts).x, identity.x);
    opts.weights = 'relative';
    relative = fit_drt(freq, Z, opts);
    opts.weights = abs(Z);
    testCase.verifyEqual(fit_drt(freq, Z, opts).x, relative.x);
    for bad = {-1, ones(3, 1), 'absolute', NaN}
        opts.weights = bad{1};
        testCase.verifyError(@() fit_drt(freq, Z, opts), 'DRTtools:InvalidWeights');
    end
end

function [freq, Z] = two_arc_relative_noise_data()
% Two ZARCs, 71 points, 0.5 % noise relative to |Z|.
    noise = RandStream('twister', 'Seed', 1);
    freq = logspace(5, -2, 71).';
    w = 2*pi*freq;
    Z = 10 + 30./(1 + (1i*w*1e-3).^0.8) + 50./(1 + (1i*w*0.1).^0.9);
    Z = Z + 0.005*abs(Z).*(randn(noise, 71, 1) + 1i*randn(noise, 71, 1));
end

function testRelativeWeightsDoNotDependOnImpedanceUnit(testCase)
    % Only the ratios of the weights enter the fit. With the rows divided by
    % |Z| and lambda kept, R_p/s was 82.15, 81.78 and 0.14 at 1e-3, 1 and
    % 1e3 times Z (the rest absorbed in R_inf).
    quiet(testCase);
    [freq, Z] = two_arc_relative_noise_data();
    opts = struct('lambda', 1e-3, 'weights', 'relative');
    reference = fit_drt(freq, Z, opts);
    for s = [1e-3, 1e3]
        r = fit_drt(freq, s*Z, opts);
        label = sprintf('s = %g', s);
        testCase.verifyEqual(r.gamma_fine/s, reference.gamma_fine, 'RelTol', 1e-9, ...
            'AbsTol', 1e-12*max(reference.gamma_fine), label);
        testCase.verifyEqual(r.R_inf/s, reference.R_inf, 'RelTol', 1e-9, label);
        testCase.verifyEqual(r.sigma_noise, reference.sigma_noise, 'RelTol', 1e-6, label);
        testCase.verifyEqual(r.weights, 'relative', label);
    end
end

function testConstantWeightGivesTheUnweightedFit(testCase)
    % A constant std cannot change a least-squares fit. Rows divided by
    % 0.05 at a kept lambda gave the unweighted fit at lambda = 2.5e-6.
    quiet(testCase);
    [freq, Z] = two_arc_relative_noise_data();
    unweighted = fit_drt(freq, Z, struct('lambda', 1e-3));
    for w = [0.05, 7]
        r = fit_drt(freq, Z, struct('lambda', 1e-3, 'weights', w));
        label = sprintf('weights = %g', w);
        testCase.verifyEqual(r.x, unweighted.x, 'RelTol', 1e-9, ...
            'AbsTol', 1e-12*max(unweighted.x), label);
        testCase.verifyEqual(r.sigma_noise*w, unweighted.sigma_noise, 'RelTol', 1e-9, label);
        testCase.verifyEqual(r.weights, w, label);
    end
end

function testScaledPerFrequencyWeightsGiveTheSameFit(testCase)
    % sd and 1e3*sd give the same fit; sigma_noise, a multiplier of the
    % given std, is in the ratio 1e3.
    quiet(testCase);
    [freq, Z] = two_arc_relative_noise_data();
    sd = 0.01 + 0.005*abs(Z).*linspace(1, 3, numel(Z)).';
    small = fit_drt(freq, Z, struct('lambda', 1e-3, 'weights', sd));
    large = fit_drt(freq, Z, struct('lambda', 1e-3, 'weights', 1e3*sd));
    testCase.verifyEqual(large.x, small.x, 'RelTol', 1e-9, 'AbsTol', 1e-12*max(small.x));
    testCase.verifyEqual(small.sigma_noise, 1e3*large.sigma_noise, 'RelTol', 1e-9);
    testCase.verifyEqual(large.weights, 1e3*sd);
end

function testInvalidOptions(testCase)
    [freq, Z] = make_zarc_data(5);
    testCase.verifyError(@() fit_drt(freq, Z, struct('der_used', '1st-order')), ...
        'DRTtools:UnknownOption');
    for bad = {struct('penalty_type', '3rd-order L2'), struct('lambda', -1), ...
            struct('data_used', 'Both'), struct('inductance', 'yes')}
        testCase.verifyError(@() fit_drt(freq, Z, bad{1}), 'DRTtools:InvalidFitOptions');
    end
    testCase.verifyError(@() fit_drt(freq(1:5), Z(1:5)), 'DRTtools:TooFewPoints');
end

function testDerivativeOrderMenuSpellingsGiveTheL2Fits(testCase)
    % '0th-order', '1st-order' and '2nd-order' (the Derivative Order menu, and
    % values of der_used in pyDRTtools) are the '...-order L2' values
    [freq, Z] = make_zarc_data(5);
    opts = struct('rho_grid', logspace(-3, 1, 5), 'fold_count', 3);
    for order = {'0th', '1st', '2nd'}
        menu = [order{1} '-order'];
        value = [menu ' L2'];
        fit = fit_drt(freq, Z, struct('penalty_type', menu));
        expected = fit_drt(freq, Z, struct('penalty_type', value));
        testCase.verifyEqual(rmfield(fit, 'created'), rmfield(expected, 'created'), menu);
        testCase.verifyEqual(fit.penalty_type, value);
        sel = select_lambda_cv(freq, Z, struct('penalty_type', menu), opts);
        testCase.verifyEqual(sel, select_lambda_cv(freq, Z, struct('penalty_type', value), opts), menu);
        testCase.verifyEqual(sel.fit_options.penalty_type, value);
    end
end

function testInductanceNaNNamesOption(testCase)
    [freq, Z] = make_zarc_data(5);
    testCase.verifyError(@() fit_drt(freq, Z, struct('inductance', NaN)), ...
        'DRTtools:InvalidFitOptions');
    testCase.verifySubstring(caught(@() fit_drt(freq, Z, struct('inductance', NaN))).message, ...
        'inductance');
    testCase.verifyError(@() fit_drt(freq, Z, struct('inductance', 0.5)), ...
        'DRTtools:InvalidFitOptions');
    % 0 and 1 give the same fit as false and true
    for value = {0, 1}
        expected = fit_drt(freq, Z, struct('inductance', logical(value{1})));
        got = fit_drt(freq, Z, struct('inductance', value{1}));
        testCase.verifyEqual(rmfield(got, 'created'), rmfield(expected, 'created'));
    end
end

function testInductanceTwoPointsToDiscardInductiveRows(testCase)
    % pyDRTtools induct_used = 2 discards inductive data; fit_drt does not
    % take 2 as "fit L"
    [freq, Z] = make_zarc_data(5);
    testCase.verifyError(@() fit_drt(freq, Z, struct('inductance', 2)), ...
        'DRTtools:InvalidFitOptions');
    message = caught(@() fit_drt(freq, Z, struct('inductance', 2))).message;
    testCase.verifySubstring(message, 'induct_used = 2');
    testCase.verifySubstring(message, 'discard_inductive_rows');
end

function testEmptyTauGridErrors(testCase)
    % The help text gives no meaning to an empty grid, so it is an error.
    [freq, Z] = make_zarc_data(5);
    testCase.verifyError(@() fit_drt(freq, Z, struct('tau_grid', [])), ...
        'DRTtools:InvalidEpsilonGrid');
    testCase.verifySubstring(caught(@() fit_drt(freq, Z, struct('tau_grid', []))).message, ...
        'tau_grid');
end

function err = caught(fn)
    err = MException('DRTtools:None', 'no error');
    try
        fn();
    catch err
    end
end

function testLambdaZeroWarnsAndMarksUncertaintyUnavailable(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
        'DRTtools:NoiseScaleUndefined'));
    [freq, Z] = make_zarc_data();
    result = testCase.verifyWarning(@() fit_drt(freq, Z, struct('lambda', 0)), ...
        'DRTtools:FitNotIdentifiable');
    testCase.verifyFalse(result.uncertainty_available);
    testCase.verifyEmpty(result.posterior_precision);
    testCase.verifyTrue(all(isfinite(result.x)));
end

%% Diagnostics

function testGridPinningOfFastRelaxation(testCase)
    % A single RC at tau = 1/(2*pi*f_max), the edge of the measured window.
    freq = logspace(5, -2, 71).';
    tau_0 = 1/(2*pi*freq(1));
    Z = 1 + 10./(1 + 1i*2*pi*freq*tau_0);
    legacy = testCase.verifyWarning(@() fit_drt(freq, Z, ...
        struct('tau_grid', 'reciprocal_frequency')), 'DRTtools:GridEdgePeak');
    [~, top] = max(legacy.diagnostics.peaks(:, 2));
    % The legacy 1/f grid starts at 1/f_max = 2*pi*tau_0: +0.80 decade.
    testCase.verifyEqual(log10(legacy.diagnostics.peaks(top, 1)/tau_0), 0.80, 'AbsTol', 0.05);
    testCase.verifyTrue(legacy.diagnostics.pinned(top));
    % a custom range one decade past the window frees the peak; half of the
    % arc then lies beyond the window and trades against R_inf, which goes
    % to its bound 0 (truth 1 ohm): DRTtools:RinfTradeOff (since 2.1.4)
    extended = testCase.verifyWarning(@() fit_drt(freq, Z, struct('tau_grid', ...
        struct('mode', 'custom_range', 'tau_min_s', tau_0/10, ...
        'tau_max_s', 10/(2*pi*freq(end)), 'points_per_decade', 10))), ...
        'DRTtools:RinfTradeOff');
    testCase.verifyTrue(extended.diagnostics.R_inf_tradeoff);
    [~, top] = max(extended.diagnostics.peaks(:, 2));
    testCase.verifyLessThan(abs(log10(extended.diagnostics.peaks(top, 1)/tau_0)), 0.05);
    testCase.verifyFalse(any(extended.diagnostics.pinned));
    testCase.verifyGreaterThan(extended.diagnostics.extrapolated_fraction, 0.3);
end

function testWarburgTailSetsOpenTail(testCase)
    freq = logspace(5, -2, 71).';
    omega = 2*pi*freq;
    Z = 2 + 20./(1 + 1i*omega*1e-3) + 5*(1 - 1i)./sqrt(omega);
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
        'DRTtools:GridEdgePeak'));
    result = testCase.verifyWarning(@() fit_drt(freq, Z), 'DRTtools:OpenLowFrequencyTail');
    testCase.verifyTrue(result.diagnostics.open_tail);
    testCase.verifyTrue(result.diagnostics.apex_at_edge);
    testCase.verifyEqual(result.diagnostics.apex_hz(end), freq(end));
    testCase.verifyEqual(result.diagnostics.apex_hz(1), 1/(2*pi*1e-3), 'RelTol', 0.15);
    % The arc alone closes: no tail flag.
    arc = fit_drt(freq, 2 + 20./(1 + 1i*omega*1e-3));
    testCase.verifyFalse(arc.diagnostics.open_tail);
    testCase.verifyFalse(arc.diagnostics.apex_at_edge);
end

function testNoiseOnAClosedArcIsNoOpenTail(testCase)
    % -Z'' at the three lowest frequencies is 0.188, 0.157 and 0.130 ohm;
    % noise of 0.17 ohm put them in rising order in 13 of these 100 spectra.
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
        {'DRTtools:GridEdgePeak', 'DRTtools:NoiseScaleUndefined'}));
    freq = logspace(6, -2, 81).';
    omega = 2*pi*freq;
    Zc = 10 + 50./(1 + (1i*omega*0.01).^0.8);
    for seed = 1:100
        rng(seed);
        Z = Zc + 0.17*(randn(81, 1) + 1i*randn(81, 1));
        result = testCase.verifyWarningFree(@() fit_drt(freq, Z, struct('lambda', 1e-3)), ...
            sprintf('seed %d', seed));
        testCase.verifyFalse(result.diagnostics.open_tail, sprintf('seed %d', seed));
    end
end

function testOpenTailOfTheBundledSamples(testCase)
    quiet(testCase);
    samples = fullfile(testCase.TestData.root, 'import file samples', 'text files');
    names = {'LIB_data', 'LIB_data_2', 'data_LIB', 'zarc_data', 'negami_data'};
    expected = [true, true, true, false, false];
    for k = 1:numel(names)
        [freq, Z] = read_eis_file(fullfile(samples, [names{k} '.txt']));
        result = fit_drt(freq, Z);
        testCase.verifyEqual(result.diagnostics.open_tail, expected(k), names{k});
    end
end

function testOpenTailNeedsARiseOrALowPhase(testCase)
    quiet(testCase);
    freq = logspace(6, -2, 81).';
    omega = 2*pi*freq;
    Zc = 10 + 50./(1 + (1i*omega*0.01).^0.8);
    warburg = fit_drt(freq, Zc + 2./sqrt(1i*omega), struct('lambda', 1e-3));
    testCase.verifyTrue(warburg.diagnostics.open_tail);
    % A Warburg tail has no finite DRT. The open-tail warning covers the slow
    % end; the grid check does not extend that side (2.1.4), so it cannot
    % report the tail as missing support.
    testCase.verifyEqual(warburg.diagnostics.grid_check.tau_extension(2), 0);
    testCase.verifyFalse(any(warburg.diagnostics.grid_check.sides == 1));
    closed = fit_drt(freq, Zc, struct('lambda', 1e-3));
    testCase.verifyFalse(closed.diagnostics.open_tail);
    % A phase below -40 deg at f_min flags the tail although -Z'' falls
    % there: the closed arc with Z' at f_min lowered to 0.1 ohm.
    Z = complex(real(Zc), imag(Zc));
    Z(end) = complex(0.1, imag(Zc(end)));
    testCase.assertLessThan(angle(Z(end))*180/pi, -40);
    testCase.assertTrue(all(diff(-imag(Z(end-9:end))) < 0));
    falling = fit_drt(freq, Z, struct('lambda', 1e-3));
    testCase.verifyTrue(falling.diagnostics.open_tail);
end

function testEdgeMaximumOfThreePercentIsNotPinned(testCase)
    % A maximum of 3 % of max(gamma) at the first node is listed as a peak
    % but is a ripple, not an edge peak.
    args = edge_case(testCase, 0.03, 0, 0.2);
    d = testCase.verifyWarningFree(@() drt_diagnostics(args{:}));
    testCase.verifySize(d.peaks, [2, 2]);
    testCase.verifyEqual(log10(d.peaks(1, 1)), -3, 'AbsTol', 0.01);
    testCase.verifyFalse(any(d.pinned));
end

function testEdgeMaximumOfTenPercentIsPinned(testCase)
    args = edge_case(testCase, 0.1, 0, 0.2);
    d = testCase.verifyWarning(@() drt_diagnostics(args{:}), 'DRTtools:GridEdgePeak');
    testCase.verifyEqual(d.pinned, [true; false]);
end

function testEdgePeakReachIsCappedAtQuarterSpan(testCase)
    % 2 FWHM = 2 decades on a 4-decade grid: the reach is 1 decade.
    args = edge_case(testCase, 0.1, 1.5, 1);
    d = testCase.verifyWarningFree(@() drt_diagnostics(args{:}));
    testCase.verifyEqual(d.pinned, [false; false]);
    args = edge_case(testCase, 0.1, 0.5, 1);
    testCase.verifyWarning(@() drt_diagnostics(args{:}), 'DRTtools:GridEdgePeak');
    testCase.verifySubstring(lastwarn, 'a quarter of the grid span');
end

function args = edge_case(testCase, height, position, fwhm_decades)
% Arguments of the private drt_diagnostics for a closed RC arc, a grid from
% 1e-3 to 10 s, and a gamma of a unit peak at 0.1 s plus a narrow maximum
% of HEIGHT at POSITION decades above the first node.
    testCase.applyFixture(matlab.unittest.fixtures.CurrentFolderFixture( ...
        fullfile(testCase.TestData.root, 'src', 'private')));
    freq = logspace(3, -1, 41).';
    Z = 1 + 1./(1 + 1i*2*pi*freq*1e-2);
    tau_basis = flipud(1./freq);
    tau_fine = logspace(-4, 2, 601).';
    u = log10(tau_fine);
    gamma = exp(-((u + 1)/0.15).^2) + height*exp(-((u + 3 - position)/0.05).^2);
    args = {freq, Z, tau_basis, tau_fine, gamma, fwhm_decades};
end

%% Golden comparison with 2.0.10

function testGoldenFits(testCase)
    % All 300 stored 2.0.10 fits on their stored grids: coefficients and
    % gamma to 1e-6 relative to their norms (the solver tolerance), R_inf
    % and L to 1e-6 relative, with floors of 1e-6*max|Z| and
    % 1e-6*max|Z|/(2*pi*f_max). The noise scale of 2.0.10 came from the
    % residual at lambda and so included the smoothing bias; 2.1.1 takes the
    % smaller low-bias estimate (fit_drt). It is therefore never above the
    % golden one (5 % slack), and equal to 5 % where the residual is noise
    % (zarc_noisy); on exact or low-noise data it is smaller.
    %   LIB is ill-conditioned, and the 2.0.10 solves did not converge on it:
    % on every LIB case the coefficients of 2.1.1 (LSQNONNEG, the exact
    % minimum) give a lower objective ||A*x - b||^2 + lambda*x'*M*x than the
    % golden ones on the same system (measured: by 1.5e-11 to 1.7e-5
    % relative). There the objective must not be above the golden one, and
    % the coefficients agree to 2e-3 (measured 1.06e-3), gamma to 5e-3
    % (2.8e-3), R_inf and L to 1e-3 (2.1e-4 and 4.4e-4) relative.
    quiet(testCase);
    for name = {'quickstart', 'lib', 'zarc', 'zarc_noisy', 'rc_pinned'}
        ds = testCase.TestData.data.(name{1});
        Z = complex(ds.Z_re, ds.Z_im);
        scale = max(abs(Z));
        tol = struct('x', 1e-6, 'gamma', 1e-6, 'nuisance', 1e-6);
        if strcmp(name{1}, 'lib')
            tol = struct('x', 2e-3, 'gamma', 5e-3, 'nuisance', 1e-3);
        end
        cases = load(fullfile(testCase.TestData.golden, ['fit_drt_' name{1} '.mat'])).cases;
        for c = cases(:).'
            r = fit_drt(ds.freq, Z, struct('data_used', c.data_used, 'inductance', ...
                logical(c.inductance), 'rbf_type', c.rbf_type, 'penalty_type', ...
                c.penalty_type, 'lambda', c.lambda, 'tau_grid', c.tau_basis));
            label = sprintf('%s %s %s %s L=%d %s', name{1}, c.grid, c.rbf_type, ...
                c.data_used, c.inductance, c.penalty_type);
            gamma = map_array_to_gamma(c.tau_fine, r.tau_basis, r.x(3:end), r.epsilon, ...
                r.rbf_type);
            testCase.verifyEqual(r.epsilon, c.epsilon, 'RelTol', 1e-15, label);
            if strcmp(name{1}, 'lib')
                testCase.verifyLessThanOrEqual(tikhonov_objective(ds.freq, Z, r, r.x), ...
                    (1 + 1e-12)*tikhonov_objective(ds.freq, Z, r, c.x), label);
            end
            testCase.verifyLessThanOrEqual(norm(r.x(3:end) - c.x(3:end))/norm(c.x(3:end)), ...
                tol.x, label);
            testCase.verifyLessThanOrEqual(max(abs(gamma - c.gamma_fine))/ ...
                max(abs(c.gamma_fine)), tol.gamma, label);
            testCase.verifyEqual(r.x(2), c.x(2), 'RelTol', tol.nuisance, 'AbsTol', 1e-6*scale, label);
            testCase.verifyEqual(r.x(1), c.x(1), 'RelTol', tol.nuisance, ...
                'AbsTol', 1e-6*scale/(2*pi*ds.freq(1)), label);
            if strcmp(name{1}, 'zarc_noisy')
                testCase.verifyEqual(r.sigma_noise, c.sigma, 'RelTol', 0.05, label);
            elseif isnan(c.sigma)
                testCase.verifyTrue(isnan(r.sigma_noise), label);
            else
                testCase.verifyLessThanOrEqual(r.sigma_noise, 1.05*c.sigma, label);
                testCase.verifyGreaterThan(r.sigma_noise, 0, label);
            end
        end
    end
end


%% Numeric arguments of another class or shape

function testNumericOptionsOfAnotherClassGiveTheDoubleFit(testCase)
    quiet(testCase);
    [freq, Z] = make_zarc_data(4);
    tau = logspace(-6, 2, 33).';
    pairs = {
        struct('lambda', single(1e-3)), struct('lambda', double(single(1e-3)))
        struct('lambda', int32(1)), struct('lambda', 1)
        struct('coeff_value', single(0.5)), struct('coeff_value', 0.5)
        struct('tau_grid', single(tau)), struct('tau_grid', double(single(tau)))};
    for k = 1:size(pairs, 1)
        other = rmfield(fit_drt(freq, Z, pairs{k, 1}), 'created');
        reference = rmfield(fit_drt(freq, Z, pairs{k, 2}), 'created');
        testCase.verifyEqual(other, reference, sprintf('case %d', k));
    end
end

function testMapArrayToGammaRefusesNonPositiveTimes(testCase)
    tau = logspace(-4, 1, 11).';
    x = ones(11, 1);
    for bad = {-tau, [tau(1:end-1); 0], [tau(1:end-1); Inf], tau*(1 + 1i)}
        testCase.verifyError(@() map_array_to_gamma(bad{1}, tau, x, 1, 'Gaussian'), ...
            'DRTtools:InvalidDRTCoefficients');
        testCase.verifyError(@() map_array_to_gamma(tau, bad{1}, x, 1, 'Gaussian'), ...
            'DRTtools:InvalidDRTCoefficients');
    end
    % Another numeric class is evaluated in double.
    tau_eval = logspace(-5, 2, 50).';
    G = map_array_to_gamma(single(tau_eval), single(tau), single(x), single(2), 'Gaussian');
    testCase.verifyEqual(G, map_array_to_gamma(double(single(tau_eval)), ...
        double(single(tau)), double(single(x)), double(single(2)), 'Gaussian'));
end

function testDrtDisplayTakesTheShapeOfTau(testCase)
    tau = logspace(-6, 2, 400).';
    gamma = 3*exp(-(log(tau/1e-2)).^2/2);
    for type = 1:6
        [x, y] = drt_display(tau, gamma.', type);
        [x_ref, y_ref] = drt_display(tau, gamma, type);
        testCase.verifySize(y, [numel(tau), 1]);
        testCase.verifyEqual({x, y}, {x_ref, y_ref});
        [~, y] = drt_display(tau.', gamma, type);
        testCase.verifySize(y, [1, numel(tau)]);
    end
    testCase.verifyError(@() drt_display(tau, gamma(1:end-1).', 3), 'DRTtools:InvalidDRTType');
end

%% Grid-edge extension (2.1.3)

function testExtendOnEdgePeakFreesAPinnedPeak(testCase)
    [f, Z] = fast_arc_spectrum();
    first = testCase.verifyWarning(@() fit_drt(f, Z), 'DRTtools:GridEdgePeak');
    d = first.diagnostics;
    testCase.verifyEqual(nnz(d.pinned), 1);
    testCase.verifyEqual(d.pinned_side(d.pinned), -1);
    testCase.verifyFalse(first.grid_extended);
    testCase.verifyEmpty(first.grid_extension);
    % one decade past the window 1/(2*pi*f_max) on the fast side; slow end kept
    g = d.suggested_grid;
    testCase.verifyEqual(g.mode, 'custom_range');
    testCase.verifyEqual(g.tau_min_s, str2double(sprintf('%.4g', 0.1/(2*pi*1e5))));
    testCase.verifyEqual(g.tau_max_s, max(first.tau_basis));
    testCase.verifyEqual(g.points_per_decade, 10);
    % the refit: the peak moves to the true 1.5 us and R_inf towards 2 ohm
    % the fast arc sits at the window edge, so R_inf and its extrapolated
    % half are not separately determined (DRTtools:RinfTradeOff, 2.1.4)
    refit = testCase.verifyWarning(@() fit_drt(f, Z, struct('extend_on_edge_peak', true)), ...
        'DRTtools:RinfTradeOff');
    testCase.verifyTrue(refit.diagnostics.R_inf_tradeoff);
    testCase.verifyTrue(refit.grid_extended);
    testCase.verifyEqual(refit.grid_extension.grid, g);
    testCase.verifyEqual(refit.grid_extension.first_grid, first.grid_description);
    testCase.verifyEqual(refit.grid_extension.first_peaks, d.peaks(d.pinned, :));
    % lambda is the one of the first fit, not reselected (2.1.4)
    testCase.verifyFalse(refit.grid_extension.lambda_reselected);
    testCase.verifyEqual(refit.lambda, first.lambda);
    testCase.verifyEqual(refit.grid_description.policy, 'custom_range');
    testCase.verifyFalse(any(refit.diagnostics.pinned));
    [~, k] = min(refit.diagnostics.peaks(:, 1));
    testCase.verifyEqual(log10(refit.diagnostics.peaks(k, 1)), log10(1.5e-6), 'AbsTol', 0.1);
    testCase.verifyLessThan(abs(refit.R_inf - 2), abs(first.R_inf - 2));
    % the same as passing the suggested grid
    direct = testCase.verifyWarning(@() fit_drt(f, Z, struct('tau_grid', g)), ...
        'DRTtools:RinfTradeOff');
    testCase.verifyEqual(refit.x, direct.x, 'AbsTol', 0);
end

function testExtendOnEdgePeakWithoutPinnedPeakChangesNothing(testCase)
    f = logspace(5, -1, 61).';
    Z = 5 + 20./(1 + 1i*2*pi*f*1e-2);
    plain = fit_drt(f, Z);
    testCase.verifyEmpty(plain.diagnostics.suggested_grid);
    asked = fit_drt(f, Z, struct('extend_on_edge_peak', 1));
    testCase.verifyFalse(asked.grid_extended);
    testCase.verifyEqual(asked.x, plain.x, 'AbsTol', 0);
    for bad = {2, 'yes', [true true]}
        testCase.verifyError(@() fit_drt(f, Z, struct('extend_on_edge_peak', bad{1})), ...
            'DRTtools:InvalidFitOptions');
    end
end

function testLambdaSearchExtendsBeforeTheSearch(testCase)
    % 2.1.3 refused extend_on_edge_peak in select_lambda_cv. Since 2.1.4 the
    % search runs on the suggested grid of its base fit, and fit_options
    % fits on that grid without extending again.
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
        'DRTtools:SelectionAtGridBoundary', 'DRTtools:SelectionFallback', ...
        'DRTtools:RinfTradeOff'}));
    [f, Z] = fast_arc_spectrum();
    opts = struct('rho_grid', logspace(-3, 0, 4), 'fold_count', 3);
    sel = select_lambda_cv(f, Z, struct('extend_on_edge_peak', true), opts);
    first = testCase.verifyWarning(@() fit_drt(f, Z), 'DRTtools:GridEdgePeak');
    testCase.verifyTrue(sel.grid_extended);
    testCase.verifyEqual(sel.grid_extension.grid, first.diagnostics.suggested_grid);
    testCase.verifyEqual(sel.fit_options.tau_grid, sel.grid_extension.grid);
    testCase.verifyFalse(sel.fit_options.extend_on_edge_peak);
    fit = fit_drt(f, Z, sel.fit_options);
    testCase.verifyFalse(fit.grid_extended);
    testCase.verifyEqual(fit.lambda, sel.lambda);
    for bad = {2, 'yes', [true true]}
        testCase.verifyError(@() select_lambda_cv(f, Z, struct('extend_on_edge_peak', ...
            bad{1}), opts), 'DRTtools:InvalidSelectionOptions');
    end
end

function [f, Z] = fast_arc_spectrum()
% A fast ZARC at tau = 1.5 us, at the fast end of the window of 1e5 Hz, and
% a slow RC: on the legacy grid tau = 1/f (first node 10 us) the fast peak
% is pinned. 0.2 % noise.
    f = logspace(5, -1, 61).';
    w = 2*pi*f;
    Z = 2 + 10./(1 + (1i*w*1.5e-6).^0.9) + 20./(1 + 1i*w*1e-2);
    noise = RandStream('twister', 'Seed', 1);
    Z = Z + 0.002*abs(Z).*complex(randn(noise, size(Z)), randn(noise, size(Z)));
end
