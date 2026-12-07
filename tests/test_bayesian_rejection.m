function tests = test_bayesian_rejection
%TEST_BAYESIAN_REJECTION Analytic orthant targets and independent draws.
    tests = functiontests(localfunctions);
end

function testCorrelatedOrthantMoments(testCase)
    % For a centred bivariate normal, the positive quadrant has probability
    % p = 1/4 + asin(rho)/(2*pi). Integration by parts gives the following
    % conditional first and second moments for standardized coordinates.
    scales = [0.25; 3];
    opts = struct('sampler', 'rejection', 'total_draws', 12000, 'burn_in', 0, ...
        'interval_probability', 0.9, 'seed', 37);
    for rho = [-0.7, 0.65]
        C = (scales*scales.').*[1, rho; rho, 1];
        fit = orthant_fit(C, [0; 0], [0; 0]);
        [post, draws] = sample_drt_posterior(fit, opts);
        testCase.verifyEqual(post.sampler, 'rejection');
        testCase.verifyEqual(post.acceptance_rate, 1);
        testCase.verifyGreaterThan(post.proposal_acceptance_rate, 0);
        testCase.verifyLessThanOrEqual(post.proposal_acceptance_rate, 1);
        X = draws(3:end, :)./scales;
        testCase.verifyTrue(all(isfinite(X(:)) & X(:) >= 0));
        p = 1/4 + asin(rho)/(2*pi);
        expected_mean = (1 + rho)/(2*sqrt(2*pi)*p);
        k = sqrt(1 - rho^2)/(2*pi*p);
        expected = [expected_mean; expected_mean; 1 + rho*k; 1 + rho*k; rho + k];
        observed = [X; X.^2; X(1, :).*X(2, :)];
        se = std(observed, 0, 2)/sqrt(size(X, 2));
        testCase.verifyLessThanOrEqual(abs(mean(observed, 2) - expected), 6*se);
    end
end

function testMixedGaussianAndWallCoordinates(testCase)
    % Given its partner, each coordinate is a univariate truncated normal.
    % Its conditional survival probability at the observed draw is uniform.
    % With this MAP the two coordinates use different proposal blocks.
    rho = 0.65;
    mu = [-2; 0];
    fit = orthant_fit([1, rho; rho, 1], mu, [0; 2*rho]);
    [~, draws] = sample_drt_posterior(fit, struct('sampler', 'rejection', ...
        'total_draws', 8000, 'burn_in', 0, 'interval_probability', 0.9, 'seed', 23));
    x = draws(3:end, :);
    conditional_mean = mu + rho*(x([2, 1], :) - mu([2, 1]));
    denom = sqrt(2*(1-rho^2));
    u = erfc((x-conditional_mean)/denom)./erfc(-conditional_mean/denom);
    testCase.verifyLessThanOrEqual(abs(mean(u, 2) - 1/2), 6/sqrt(12*size(x, 2)));
end

function testExtremeNegativeMean(testCase)
    % For N(-a,1) restricted to x >= 0, P(x > t) = Phi(-a-t)/Phi(-a).
    % At a = 40 the direct ratio is 0/0. Scaled erfc gives the exact ratio.
    a = 40;
    fit = orthant_fit(1, -a, 0);
    [~, draws] = sample_drt_posterior(fit, struct('sampler', 'rejection', ...
        'total_draws', 6000, 'burn_in', 0, 'interval_probability', 0.9, 'seed', 52));
    x = draws(3, :);
    testCase.verifyTrue(all(isfinite(x) & x > 0));
    threshold = 1/a;
    p = exp(-a*threshold - threshold^2/2)*erfcx((a + threshold)/sqrt(2))/erfcx(a/sqrt(2));
    se = sqrt(p*(1 - p)/numel(x));
    testCase.verifyLessThanOrEqual(abs(mean(x > threshold) - p), 6*se);
end

function testSeedAndCallerRng(testCase)
    original = rng;
    testCase.addTeardown(@() rng(original));
    rng(83, 'twister');
    before = rng;
    rho = 0.65;
    fit = orthant_fit([1, rho; rho, 1], [-3; 4], [0; 4 + 3*rho]);
    opts = struct('sampler', 'rejection', 'total_draws', 4000, ...
        'interval_probability', 0.9, 'seed', 29);
    [post, draws] = sample_drt_posterior(fit, opts);
    testCase.verifyEqual(rng, before);
    rand(1, 7);
    before = rng;
    [again, repeated] = sample_drt_posterior(fit, opts);
    testCase.verifyEqual(rng, before);
    testCase.verifyEqual(again, post);
    testCase.verifyEqual(repeated, draws);
    opts.seed = 30;
    [~, other] = sample_drt_posterior(fit, opts);
    testCase.verifyNotEqual(other, draws);
    opts.total_draws = 4003;
    opts.chains = 7;
    opts.progress_fn = @(done, total, ~) done < total;
    testCase.verifyError(@() sample_drt_posterior(fit, opts), 'DRTtools:OperationCancelled');
    testCase.verifyEqual(rng, before);
end

function testAutoFallbackMatchesExplicitHmc(testCase)
    % A tiny positive mean puts all coordinates in the Gaussian block. The
    % orthant probability is approximately 2^-20, so the pilot selects HMC.
    d = 20;
    mu = 0.001*ones(d, 1);
    fit = orthant_fit(eye(d), mu, mu);
    opts = struct('total_draws', 4000, 'interval_probability', 0.9, 'seed', 67);
    [auto, draws] = sample_drt_posterior(fit, opts);
    testCase.verifyEqual(auto.sampler, 'hmc');
    opts.sampler = 'hmc';
    [hmc, explicit] = sample_drt_posterior(fit, opts);
    testCase.verifyEqual(draws, explicit);
    testCase.verifyEqual(auto.rhat_max, hmc.rhat_max);
    testCase.verifyEqual(auto.ess_min, hmc.ess_min);
    % A forced rejection run on this orthant must stop at the documented
    % proposal limit, and the caller's RNG must survive that error.
    opts.sampler = 'rejection';
    before = rng;
    testCase.verifyError(@() sample_drt_posterior(fit, opts), 'DRTtools:HMCChainStuck');
    testCase.verifyEqual(rng, before);
end

function testRejectionDrawsOnlyRetainedDraws(testCase)
    % Rejection draws are independent from the first one, so since 2.1.6 a
    % burn-in is not drawn: a chain of 8000 with the default burn-in of 4000
    % gives the draws of a chain of 4000 without burn-in (same seed). 2.1.5
    % drew 8000 and kept the last 4000.
    rho = 0.65;
    fit = orthant_fit([1, rho; rho, 1], [-0.5; 0.5], [0; 0.5 + 0.5*rho]);
    opts = struct('sampler', 'rejection', 'chains', 1, 'interval_probability', 0.9, ...
        'seed', 41, 'total_draws', 8000);
    [post, draws] = sample_drt_posterior(fit, opts);
    testCase.verifyEqual([post.total_draws, post.burn_in, post.draws_used], [8000, 4000, 4000]);
    [short, reference] = sample_drt_posterior(fit, setfield(setfield(opts, ...
        'total_draws', 4000), 'burn_in', 0)); %#ok<SFLD> two fields changed
    testCase.verifyEqual(draws, reference);
    testCase.verifyEqual(post.proposal_acceptance_rate, short.proposal_acceptance_rate);
    % The proposals (draws / proposal_acceptance_rate) are about half of
    % those of 8000 draws.
    full = sample_drt_posterior(fit, setfield(opts, 'burn_in', 0)); %#ok<SFLD> one field changed
    ratio = (post.draws_used/post.proposal_acceptance_rate)/(8000/full.proposal_acceptance_rate);
    testCase.verifyEqual(ratio, 0.5, 'AbsTol', 0.05);
    % With four chains and the default burn-in, draws_used keeps its meaning
    % and the progress runs monotonically from the start to total_draws.
    calls = zeros(0, 2);
    opts = struct('sampler', 'rejection', 'interval_probability', 0.9, 'seed', 41, ...
        'total_draws', 4003, 'progress_fn', @record);
    post = sample_drt_posterior(fit, opts);
    testCase.verifyEqual(post.draws_used, 4003 - floor(4003/2));
    testCase.verifyEqual(post.burn_in, floor(4003/2));
    testCase.verifyEqual(calls(:, 2), repmat(4003, size(calls, 1), 1));
    testCase.verifyTrue(all(diff(calls(:, 1)) > 0));
    testCase.verifyEqual(calls(end, 1), 4003);
    testCase.verifyEqual(calls(:, 1).', [ceil(4003/20)*(1:19), 4003]);

    function cancel = record(done, total, ~)
        calls(end+1, :) = [done, total];
        cancel = false;
    end
end

function testRejectionChainsOfFiftyDraws(testCase)
    % total_draws = 4000 and burn_in = 3800 leave 50 draws in each of the
    % four chains, fewer than the 100 of the stuck-chain check.
    fit = orthant_fit(1, 0.5, 0.5);
    [post, draws] = sample_drt_posterior(fit, struct('sampler', 'rejection', ...
        'total_draws', 4000, 'burn_in', 3800, 'interval_probability', 0.5, 'seed', 5));
    testCase.verifyEqual(post.draws_used, 200);
    testCase.verifySize(draws, [3, 200]);
    testCase.verifyEqual(post.acceptance_rate, 1);
    testCase.verifyTrue(all(draws(3, :) > 0));
end

function testRejectionMatchesTruncatedNormalWithDefaultBurnIn(testCase)
    % x ~ N(mu, 1) restricted to x >= 0 with the default burn-in (10000 of
    % 20000 draws kept). The Gaussian basis is 1 at tau = 1 = tau_basis, so
    % gamma there is x, and the band is the 5 % and 95 % quantiles of x.
    % The draws are independent: the standard errors are sd/sqrt(N) for the
    % mean and sqrt(p*(1-p)/N)/f(q) for a quantile q; 5 standard errors give
    % a false alarm rate below 1e-6 per comparison.
    mu = 0.5;
    fit = orthant_fit(1, mu, mu);
    post = sample_drt_posterior(fit, struct('sampler', 'rejection', ...
        'interval_probability', 0.9, 'seed', 11));
    N = post.draws_used;
    testCase.verifyEqual(N, 10000);
    Phi = @(z) erfc(-z/sqrt(2))/2;
    phi = @(z) exp(-z.^2/2)/sqrt(2*pi);
    mass = 1 - Phi(-mu);
    expected_mean = mu + phi(-mu)/mass;
    expected_var = 1 - mu*phi(-mu)/mass - (phi(-mu)/mass)^2;
    testCase.verifyLessThanOrEqual(abs(post.gamma_mean_fine(2) - expected_mean), ...
        5*sqrt(expected_var/N));
    p = [0.05, 0.95];
    q = mu - sqrt(2)*erfcinv(2*(Phi(-mu) + p*mass));
    se = sqrt(p.*(1 - p)/N)./(phi(q - mu)/mass);
    observed = [post.gamma_lower_fine(2), post.gamma_upper_fine(2)];
    testCase.verifyLessThanOrEqual(abs(observed - q), 5*se);
end

function fit = orthant_fit(covariance, mu, map)
% The two affine impedance terms are fixed at zero in this synthetic fit.
    d = numel(mu);
    fit = struct('active', [false(2, 1); true(d, 1)], ...
        'posterior_precision', blkdiag(zeros(2), covariance\eye(d)), ...
        'posterior_mean', [0; 0; mu], 'x', [0; 0; map], ...
        'uncertainty_available', true, 'tau_basis', (1:d).', 'epsilon', 1, ...
        'rbf_type', 'Gaussian', 'tau_fine', [0.5; 1; 2], 'freq', [1; 0.5], 'lambda', 1);
end
