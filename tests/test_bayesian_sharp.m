classdef test_bayesian_sharp < matlab.unittest.TestCase
%TEST_BAYESIAN_SHARP Sampling a sharp, noise-free single-RC spectrum (slow).
%   Reviewer dataset A (5 ohm + 20 ohm RC, tau = 0.1 s, noise-free), Gaussian
%   basis, FWHM coefficient 0.5, 1st order, tau = 1/f. In 2.1.1 one chain from
%   the MAP with the fixed travel time pi/2 never moved at lambda = 0.1, 1e-2
%   and 1e-3 (all of the first 100 trajectories reached 10000 reflections).
%   The default sampler must mix at lambda = 1e-3. With HMC explicitly
%   selected, most trajectories reach the cap and the chain must stop.
%   Run with run_all_tests(true).

    methods (TestClassSetup)
        function quiet(testCase)
            testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
                'DRTtools:HMCReflectionLimit', 'DRTtools:LowEffectiveTailSupport', ...
                'DRTtools:OpenLowFrequencyTail', 'DRTtools:GridEdgePeak'}));
        end
    end

    methods (Test, TestTags = {'slow'})
        function testModerateLambdaNowMixes(testCase)
            fit = testCase.datasetFit(0.1);
            post = sample_drt_posterior(fit, struct('total_draws', 4000));
            testCase.verifyEqual(post.chains, 4);
            testCase.verifyLessThan(post.rhat_max, 1.05);
            testCase.verifyGreaterThan(post.ess_min, 100);
            testCase.verifyGreaterThan(post.acceptance_rate, 0.5);
        end

        function testDefaultSamplerAtSmallLambda(testCase)
            fit = testCase.datasetFit(1e-3);
            started = tic;
            [post, draws] = sample_drt_posterior(fit);
            elapsed = toc(started);
            testCase.verifyLessThanOrEqual(elapsed, 120);
            testCase.verifyEqual(post.sampler, 'rejection');
            testCase.verifyEqual(post.capped_transitions, 0);
            testCase.verifyEqual(post.chains, 4);
            testCase.verifyEqual(post.total_draws, 20000);
            testCase.verifySize(draws, [numel(fit.x), 10000]);
            testCase.verifyTrue(all(isfinite(draws(:)) & draws(:) >= 0));
            testCase.verifyLessThanOrEqual(post.rhat_max, 1.01);
            testCase.verifyGreaterThanOrEqual(post.ess_min, 400);
        end

        function testSmallLambdaStopsEarlyAndNamesTheCap(testCase)
            fit = testCase.datasetFit(1e-3);
            started = tic;
            err = [];
            try
                sample_drt_posterior(fit, struct('total_draws', 4000, 'sampler', 'hmc'));
            catch err
            end
            testCase.verifyNotEmpty(err);
            testCase.verifyEqual(err.identifier, 'DRTtools:HMCChainStuck');
            testCase.verifySubstring(err.message, 'reached 10000 reflections');
            testCase.verifySubstring(err.message, 'max_reflections');
            testCase.verifyLessThan(toc(started), 60);
        end
    end

    methods
        function fit = datasetFit(testCase, lambda)
            root = fileparts(fileparts(mfilename('fullpath')));
            [f, Z] = read_eis_file(fullfile(root, 'tests', 'fixtures', 'A_RC_Ohm_Ohm.csv'));
            fit = fit_drt(f, Z, struct('rbf_type', 'Gaussian', 'coeff_value', 0.5, ...
                'penalty_type', '1st-order L2', 'lambda', lambda, ...
                'tau_grid', 'reciprocal_frequency'));
            testCase.assertEqual(fit.epsilon, 3.676, 'RelTol', 1e-3);
        end
    end
end
