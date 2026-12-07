classdef test_bayesian_golden < matlab.unittest.TestCase
%TEST_BAYESIAN_GOLDEN Bayesian run on the 2.0.10 golden base fits (slow).
%   2.1.1 refits the golden base fit (Gaussian, Combined data, lambda =
%   1e-3, the stored 2.0.10 extended grid) and samples it with the 2.0.10
%   settings: 20000 draws, half burn-in, seed 0. 2.0.10 sampled L, R_inf and
%   gamma jointly with a residual-based noise; 2.1.1 holds L and R_inf at the
%   MAP and uses the low-bias noise, so the golden bands are no longer the
%   reference (measured: band widths within 16 % (zarc_noisy) and 5 % (lib),
%   means within 6 % and 3 %, relative 2-norms where gamma > 5 % of its
%   maximum). What is still shared is checked: the MAP equals the golden
%   one (on LIB, where 2.0.10 did not converge, it has a lower objective and
%   agrees to 2e-3), R_inf is constant over the draws, and every MAP maximum above 50 %
%   of the largest lies inside the 99 % band. Smaller sharp maxima need not:
%   on LIB the MAP of the minor arc at tau = 1.8 ms is 0.0064 ohm against a
%   99.5 % quantile of 0.0059 ohm (stable at 40000 draws; the posterior of
%   that arc is wide and skewed, mean 0.0024 ohm). 2.0.10, with R_inf
%   sampled, had 0.0067 ohm there.
%   Run with run_all_tests(true); each case takes minutes.

    properties (TestParameter)
        dataset = {'zarc_noisy', 'lib'};
    end

    methods (Test, TestTags = {'slow'})
        function testMapAndBandOnGoldenBaseFit(testCase, dataset)
            folder = fullfile(fileparts(mfilename('fullpath')), 'golden');
            data = load(fullfile(folder, 'datasets.mat'));
            golden = load(fullfile(folder, ['bayes_' dataset '.mat']));
            ds = data.(dataset);
            testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
                'DRTtools:OpenLowFrequencyTail', ...
                'DRTtools:GridEdgePeak'}));

            Z = complex(ds.Z_re, ds.Z_im);
            fit = fit_drt(ds.freq, Z, struct('tau_grid', ds.tau_extended_window));
            if strcmp(dataset, 'lib')
                % 2.0.10 did not converge on LIB: the 2.1.1 MAP has a lower
                % objective than the golden one and agrees with it as in
                % test_fit_drt/testGoldenFits (measured: 1.5e-4 relative).
                testCase.verifyLessThanOrEqual(tikhonov_objective(ds.freq, Z, fit, fit.x), ...
                    (1 + 1e-12)*tikhonov_objective(ds.freq, Z, fit, golden.x));
                testCase.verifyLessThanOrEqual(norm(fit.x(3:end) - golden.x(3:end))/ ...
                    norm(golden.x(3:end)), 2e-3);
                testCase.verifyEqual(fit.x(1:2), golden.x(1:2), 'RelTol', 1e-3, ...
                    'AbsTol', 1e-6*max(golden.x));
            else
                testCase.verifyEqual(fit.x, golden.x, 'AbsTol', 1e-6*max(golden.x));
            end
            fit.tau_fine = golden.tau_fine;
            [post, draws] = sample_drt_posterior(fit);

            testCase.verifyEqual(draws(2, :), repmat(fit.x(2), 1, size(draws, 2)));
            g = map_array_to_gamma(fit.tau_fine, fit.tau_basis, fit.x(3:end), ...
                fit.epsilon, fit.rbf_type);
            peaks = find(islocalmax(g) & g > 0.5*max(g));
            testCase.verifyNotEmpty(peaks);
            testCase.verifyTrue(all(g(peaks) >= post.gamma_lower_fine(peaks) & ...
                g(peaks) <= post.gamma_upper_fine(peaks)));
        end
    end
end
