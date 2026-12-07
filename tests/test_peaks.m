function tests = test_peaks
%TEST_PEAKS fit_gaussian_peaks: recovery, bounds, seeding, peak count, goldens.
    tests = functiontests(localfunctions);
end

function setup(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
        'DRTtools:GridEdgePeak', ...
        'DRTtools:OpenLowFrequencyTail', 'DRTtools:NoiseScaleUndefined'}));
end

function gamma = gauss(tau, p)
% Sum of Gaussians in ln(tau), p = [h mu sigma ...], evaluated independently.
    gamma = zeros(numel(tau), 1);
    for i = 1:3:numel(p)
        gamma = gamma + p(i)*exp(-(log(tau(:)) - p(i+1)).^2/(2*p(i+2)^2));
    end
end

function [tau_fine, freq] = peak_test_grid(log_spacing)
    tau_fine = exp((-2:0.01:2).');
    freq = 1./(2*pi*exp((-2:log_spacing:2).'));
end

function testMissingOptimizationToolboxIsNamed(testCase)
% Without fmincon the peak fit raises DRTtools:MissingToolbox, naming the
% function, instead of MATLAB:UndefinedFunction (verification report of 28
% November 2026). The probe stands in for the installation.
    [tau_fine, freq] = peak_test_grid(0.1);
    gamma = gauss(tau_fine, [1, 0, 0.5]);
    previous = check_optimization_toolbox('probe', struct('licensed', @() false, ...
        'installed', @(name) ~any(strcmp(name, {'optimoptions', 'fmincon'}))));
    testCase.addTeardown(@() check_optimization_toolbox('probe', previous));
    err = MException('DRTtools:None', 'no error');
    try
        fit_gaussian_peaks(tau_fine, gamma, 1, struct('freq', freq));
    catch err
    end
    verifyEqual(testCase, err.identifier, 'DRTtools:MissingToolbox');
    verifySubstring(testCase, err.message, ['fit_gaussian_peaks needs the Optimization ' ...
        'Toolbox (optimoptions, fmincon). The toolbox is not licensed on this ' ...
        'installation, and the functions optimoptions, fmincon are not found on the ' ...
        'MATLAB path.']);
end

function testGoldenLibPeaks(testCase)
% LIB peaks for 1-4 peaks match 2.0.10 (measured: <= 4.2e-10 relative).
    folder = fullfile(fileparts(mfilename('fullpath')), 'golden');
    data = load(fullfile(folder, 'datasets.mat'));
    golden = load(fullfile(folder, 'peaks_lib.mat'));
    for k = 1:4
        [p, gamma_fit] = fit_gaussian_peaks(golden.tau_fine, golden.gamma_target, ...
            golden.peaks(k).peak_count, struct('freq', data.lib.freq));
        testCase.verifyEqual(p, golden.peaks(k).p_result, 'RelTol', 1e-4);
        testCase.verifyEqual(gamma_fit, golden.peaks(k).gamma_fit, ...
            'AbsTol', 1e-4*max(golden.peaks(k).gamma_fit));
    end
end

function testTwoSeparatedRelaxationsRecoverPositionAndArea(testCase)
% Two ZARCs (R = 30, 60 ohm at tau = 1e-3, 1 s), fitted with PWL, 1st order.
    tau_0 = [1e-3; 1];
    R = [30; 60];
    phi = [0.90; 0.85];
    freq = logspace(5, -3, 121).';
    w = 2*pi*freq;
    Z = 5 + R(1)./(1 + (1i*w*tau_0(1)).^phi(1)) + R(2)./(1 + (1i*w*tau_0(2)).^phi(2));
    result = fit_drt(freq, Z, struct('rbf_type', 'Piecewise linear', ...
        'penalty_type', '1st-order L2', 'lambda', 1e-3));

    p = fit_gaussian_peaks(result.tau_fine, result.gamma_fine, 2, struct('freq', freq));

    testCase.verifyGreaterThan(diff(p(2, :)), 0);
    % 2.0.10: position errors [6.0e-4; 2.0e-5] decades, areas within 3.0 % and 7.7 %.
    testCase.verifyLessThan(max(abs(p(2, :).' - log(tau_0))/log(10)), 0.01);
    area = (p(1, :).*sqrt(2*pi).*p(3, :)).';
    testCase.verifyLessThan(max(abs(area - R)./R), 0.10);
end

function testPeaksDoNotDependOnTheImpedanceUnit(testCase)
% s*gamma gives s times the heights and the same centres and widths. Before
% 2.1.1 the absolute fmincon tolerances stopped the fit early for small gamma:
% at s = 1e-6 (max gamma 2e-5) the heights were 27 % and the widths 39 % off.
    [freq, Z] = make_zarc_data(2);
    rng(1);
    Z = Z + 0.05*complex(randn(size(Z)), randn(size(Z)));
    result = fit_drt(freq, Z);
    opts = struct('freq', freq);
    reference = fit_gaussian_peaks(result.tau_fine, result.gamma_fine, 2, opts);

    for s = [1e-6, 1e-3, 1e6]
        [p, gamma_fit] = fit_gaussian_peaks(result.tau_fine, s*result.gamma_fine, 2, opts);
        name = sprintf('s = %g', s);
        testCase.verifyEqual(p(1, :), s*reference(1, :), 'RelTol', 1e-10, name);
        testCase.verifyEqual(p(2:3, :), reference(2:3, :), 'RelTol', 1e-10, name);
        testCase.verifyEqual(gamma_fit, gauss(result.tau_fine, p(:)), ...
            'AbsTol', 1e-12*max(gamma_fit), name);
    end
end

function testTwoPeaksIncludingUnitTauAreRecovered(testCase)
% A peak at tau = 1 s (mu = 0) moves freely: the legacy scaled bounds pinned it.
    freq = 1./(2*pi*logspace(-3, 3, 81).');
    tau_fine = logspace(-3, 3, 1201).';
    expected = [1.25, 2.00; log(1e-2), 0; 0.30, 0.45];

    p = fit_gaussian_peaks(tau_fine, gauss(tau_fine, expected(:)), 2, struct('freq', freq));

    testCase.verifyLessThan(max(abs(p(2, :) - expected(2, :)))/log(10), 0.05);
    testCase.verifyLessThan(max(abs(p(1, :) - expected(1, :))./expected(1, :)), 0.05);
    testCase.verifyGreaterThan(diff(p(2, :)), 0);
end

function testOrdinarySinglePeakIsRecovered(testCase)
    freq = 1./(2*pi*logspace(-3, 3, 61).');
    tau_fine = logspace(-3, 3, 1201).';
    expected = [1.25; 0.4; 0.3];

    [p, gamma_fit] = fit_gaussian_peaks(tau_fine, gauss(tau_fine, expected), 1, ...
        struct('freq', freq));

    testCase.verifyEqual(p, expected, 'RelTol', 1e-6);
    testCase.verifyEqual(gamma_fit, gauss(tau_fine, p), 'AbsTol', 1e-12);
end

function testSinglePeakSigmaRespectsLowerBound(testCase)
% A target narrower than 0.1*d gives a peak at the width bound, not sigma -> 0.
    freq = 1./(2*pi*logspace(-3, 3, 61).');
    tau_fine = logspace(-3, 3, 1201).';
    sigma_min = 0.1*log(10)*6/60;

    p = fit_gaussian_peaks(tau_fine, gauss(tau_fine, [1.5, 0, 0.25*sigma_min]), 1, ...
        struct('freq', freq));

    testCase.verifyGreaterThanOrEqual(p(3), sigma_min*(1 - 1e-8));
    testCase.verifyTrue(all(isfinite(p)));
end

function testAdditionalPeakUsesLargestPositiveResidual(testCase)
% Two close narrow peaks: one wide peak overshoots between them, so the
% largest absolute residual is negative. Seeding at the largest positive
% residual lets the second fit separate them.
    tau_fine = exp(linspace(-2, 2, 101).');
    freq = 1./(2*pi*exp(linspace(-2, 2, 21).'));
    truth = [1.0, -0.1, 0.05, 1.0, 0.1, 0.05];
    gamma = gauss(tau_fine, truth);
    opts = struct('freq', freq);

    [~, one_fit] = fit_gaussian_peaks(tau_fine, gamma, 1, opts);
    residual = gamma - one_fit;
    testCase.assertGreaterThan(-min(residual), max(residual), ...
        'The fixture must make the largest absolute residual an overshoot.');

    p = fit_gaussian_peaks(tau_fine, gamma, 2, opts);
    testCase.verifyEqual(p, reshape(truth, 3, 2), 'AbsTol', 1e-6);
end

function testNoPositiveResidualStopsAdditionalPeak(testCase)
% A single exact Gaussian leaves no positive residual for a second peak.
    [tau_fine, freq] = peak_test_grid(0.25);
    gamma = gauss(tau_fine, [1.0, 0, 0.25]);

    [p, gamma_fit] = testCase.verifyWarning(@() fit_gaussian_peaks(tau_fine, gamma, 2, ...
        struct('freq', freq)), 'DRTtools:NoPositivePeakResidual');

    testCase.verifySize(p, [3 1]);
    testCase.verifyEqual(p, [1.0; 0; 0.25], 'AbsTol', 1e-8);
    testCase.verifyEqual(gamma_fit, gamma, 'AbsTol', 1e-8);
    testCase.verifyError(@() fit_gaussian_peaks(tau_fine, -gamma, 1, ...
        struct('freq', freq)), 'DRTtools:NoPositivePeakResidual');
end

function testPeakCountUsesMeasuredDataAndHardCap(testCase)
    testCase.verifyEqual(max_gaussian_peak_count(ones(2, 1)), 0);
    testCase.verifyEqual(max_gaussian_peak_count(ones(17, 1)), 5);
    testCase.verifyEqual(max_gaussian_peak_count(ones(300, 1)), 10);

    % Five measured frequencies support one peak, even on a fine grid of 401.
    [tau_fine, freq] = peak_test_grid(1);
    gamma = gauss(tau_fine, [1.0, 0, 1.0]);
    testCase.verifyError(@() fit_gaussian_peaks(tau_fine, gamma, 2, ...
        struct('freq', freq)), 'DRTtools:InvalidPeakCount');
    testCase.verifyError(@() fit_gaussian_peaks(tau_fine, gamma, 11), ...
        'DRTtools:InvalidPeakCount');
    testCase.verifyError(@() fit_gaussian_peaks(tau_fine, gamma, 1.5), ...
        'DRTtools:InvalidPeakCount');
end

function testPeakInitializationIsFrequencyPermutationInvariant(testCase)
    [tau_fine, freq] = peak_test_grid(0.25);
    gamma = gauss(tau_fine, [1.0, 0.3, 0.25, 0.5, -1, 0.4]);

    baseline = fit_gaussian_peaks(tau_fine, gamma, 2, struct('freq', freq));
    permuted = fit_gaussian_peaks(tau_fine, gamma, 2, struct('freq', freq(end:-1:1)));

    testCase.verifyEqual(permuted, baseline, 'AbsTol', 0);
end

function testDistributedLibPeakCountSweepHasDeconvolutionProperties(testCase)
% 1-6 peaks on two LIB profiles: the 2.1.1 default fit and the 2.0.10
% Gaussian fit stored in peaks_lib.mat. The 2.0.10 limits on the 5-peak
% residual and mass apply to the 2.0.10 profile. The 2.1.1 default grid
% ends at 152 s, not 465 s, and cuts LIB's open low-frequency tail;
% there the 5-peak residual is 0.102 and the mass error 0.016.
    folder = fullfile(fileparts(mfilename('fullpath')), 'golden');
    data = load(fullfile(folder, 'datasets.mat'));
    golden = load(fullfile(folder, 'peaks_lib.mat'));
    lib = data.lib;
    result = fit_drt(lib.freq, complex(lib.Z_re, lib.Z_im));
    profiles = {result.tau_fine, result.gamma_fine; golden.tau_fine, golden.gamma_target};

    for j = 1:2
        tau = profiles{j, 1}(:);
        gamma = profiles{j, 2}(:);
        residuals = zeros(1, 6);
        for n = 1:6
            [p, gamma_fit] = fit_gaussian_peaks(tau, gamma, n, struct('freq', lib.freq));
            residuals(n) = norm(gamma_fit - gamma)/norm(gamma);
            testCase.verifyTrue(all(diff(p(2, :)) > 0));
            testCase.verifyGreaterThanOrEqual(p(2, :), log(min(tau))*ones(1, n));
            testCase.verifyLessThanOrEqual(p(2, :), log(max(tau))*ones(1, n));
            if n == 5
                mass = sum(p(1, :).*sqrt(2*pi).*p(3, :));
                mass_error = abs(mass - trapz(log(tau), gamma))/trapz(log(tau), gamma);
            end
        end
        testCase.verifyLessThanOrEqual(diff(residuals), 1e-12*ones(1, 5));
    end
    % 2.0.10: 0.0805 and 0.0089. Measured here: 0.0750 and 0.0083.
    testCase.verifyLessThanOrEqual(residuals(5), 0.09);
    testCase.verifyLessThanOrEqual(mass_error, 0.01);
end

function testNonConvergenceWarns(testCase)
    [tau_fine, freq] = peak_test_grid(0.25);
    gamma = gauss(tau_fine, [1.0, 0.3, 0.4]);

    p = testCase.verifyWarning(@() fit_gaussian_peaks(tau_fine, gamma, 1, ...
        struct('freq', freq, 'max_iterations', 1)), 'DRTtools:PeakFitNotConverged');
    testCase.verifySize(p, [3 1]);
end

function testWithoutFrequenciesTauFineSetsTheWidthScale(testCase)
% Without freq, the tau_fine spacing sets d; the fit and the count limit still work.
    [tau_fine, ~] = peak_test_grid(0.25);
    expected = [1.0; 0.3; 0.4];
    p = fit_gaussian_peaks(tau_fine, gauss(tau_fine, expected), 1);
    testCase.verifyEqual(p, expected, 'RelTol', 1e-6);
end

function testVerboseProgress(testCase)
    [tau_fine, freq] = peak_test_grid(0.25); %#ok<ASGLU> used in evalc
    gamma = gauss(tau_fine, [1.0, 0, 0.25]); %#ok<NASGU> used in evalc
    quiet = evalc('fit_gaussian_peaks(tau_fine, gamma, 1, struct(''freq'', freq));');
    loud = evalc(['fit_gaussian_peaks(tau_fine, gamma, 1, ' ...
        'struct(''freq'', freq, ''verbose'', true));']);
    testCase.verifyEmpty(quiet);
    testCase.verifySubstring(loud, 'working on peak 1/1');
end

function testInvalidInputs(testCase)
    [tau_fine, freq] = peak_test_grid(0.25);
    gamma = gauss(tau_fine, [1.0, 0, 0.25]);
    bad = { ...
        {tau_fine, gamma(1:end-1), freq}; ...
        {tau_fine, complex(gamma, 1), freq}; ...
        {tau_fine, [gamma(1:end-1); NaN], freq}; ...
        {[tau_fine(1:end-1); tau_fine(end-1)], gamma, freq}; ...
        {-tau_fine, gamma, freq}; ...
        {tau_fine, gamma, freq(1:2)}; ...
        {tau_fine, gamma, [freq(1:end-1); freq(end-1)]}; ...
        {[1; 1.001], [1; 1], [1; 1e3; 1e6]}};   % 0.1*d wider than the tau range
    for k = 1:numel(bad)
        b = bad{k};
        testCase.verifyError(@() fit_gaussian_peaks(b{1}, b{2}, 1, struct('freq', b{3})), ...
            'DRTtools:InvalidPeakFitData', sprintf('case %d', k));
    end
    testCase.verifyError(@() fit_gaussian_peaks(tau_fine, gamma, 1, struct('der_used', 1)), ...
        'DRTtools:UnknownOption');
end


function testNumericArgumentsOfAnotherClassGiveTheDoubleFit(testCase)
    [tau_fine, freq] = peak_test_grid(0.25);
    gamma = gauss(tau_fine, [1.0, -0.5, 0.25, 0.6, 0.8, 0.3]);
    [p, fit] = fit_gaussian_peaks(single(tau_fine), single(gamma), int32(2), ...
        struct('freq', single(freq), 'max_iterations', int32(1000)));
    [p_ref, fit_ref] = fit_gaussian_peaks(double(single(tau_fine)), double(single(gamma)), ...
        2, struct('freq', double(single(freq)), 'max_iterations', 1000));
    testCase.verifyEqual({p, fit}, {p_ref, fit_ref});
    testCase.verifyError(@() fit_gaussian_peaks(tau_fine, gamma, 1, ...
        struct('max_iterations', 1.5)), 'DRTtools:InvalidOptions');
end
