function tests = test_bayesian
%TEST_BAYESIAN HMC_exact, sample_drt_posterior, sample quantiles and ESS.
%   The comparison with the 2.0.10 goldens (20000 draws) is in the slow
%   test_bayesian_golden.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.root = root;
    testCase.TestData.private = fullfile(root, 'src', 'private');
    state = warning('off', 'DRTtools:LowEffectiveTailSupport');
    restore = onCleanup(@() warning(state));
    tail_state = warning('off', 'DRTtools:OpenLowFrequencyTail');
    restore_tail = onCleanup(@() warning(tail_state));

    % Noisy ZARC (31 points, 1 % noise) on a grid one decade past the
    % measured window, where fast nodes could trade against R_inf.
    % lambda = 0.1 keeps the HMC cheap (about 250 reflections per transition
    % instead of several thousand at 1e-3).
    [freq, Z] = make_zarc_data(4);
    noise = RandStream('twister', 'Seed', 7);
    Z = Z + 0.01*abs(Z).*complex(randn(noise, size(Z)), randn(noise, size(Z)));
    grid = struct('mode', 'custom_range', 'tau_min_s', 0.1/(2*pi*max(freq)), ...
        'tau_max_s', 10/(2*pi*min(freq)), ...
        'points_per_decade', (numel(freq) - 1)/log10(max(freq)/min(freq)));
    fit = fit_drt(freq, Z, struct('lambda', 0.1, 'tau_grid', grid));
    [testCase.TestData.post, testCase.TestData.draws] = ...
        sample_drt_posterior(fit, struct('total_draws', 4000));
    testCase.TestData.fit = fit;

    % The shipped two-RC and noisy ZARC spectra at the settings of the GUI
    % screenshots (Gaussian, 2nd order, lambda = 1e-2), on the legacy 1/f
    % grid and on the custom range [1e-7, 100] s at 10 points per decade.
    files = {fullfile(root, 'import file samples', 'synthetic', 'quickstart_two_rc.csv'), ...
        fullfile(root, 'import file samples', 'csv files', 'data_ZARC.csv')};
    grids = {'reciprocal_frequency', struct('mode', 'custom_range', ...
        'tau_min_s', 1e-7, 'tau_max_s', 100, 'points_per_decade', 10)};
    names = {'two_rc', 'zarc'};
    shipped = struct('name', {}, 'grid', {}, 'fit', {}, 'post', {}, 'draws', {});
    for k = 1:numel(files)
        [freq, Z] = read_eis_file(files{k});
        for j = 1:numel(grids)
            fit = fit_drt(freq, Z, struct('penalty_type', '2nd-order L2', ...
                'lambda', 1e-2, 'tau_grid', grids{j}));
            [post, draws] = sample_drt_posterior(fit, struct('total_draws', 4000));
            shipped(end+1) = struct('name', names{k}, 'grid', j, 'fit', fit, ...
                'post', post, 'draws', draws); %#ok<AGROW> four cases
        end
    end
    testCase.TestData.shipped = shipped;
end

function in_private(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.CurrentFolderFixture( ...
        testCase.TestData.private));
end

function rng_guard(testCase)
    state = rng;
    testCase.addTeardown(@() rng(state));
end

function fit = two_parameter_fit(r_inf_mean)
% R_inf and one Gaussian coefficient with correlation 0.8; gamma at tau = 1
% equals the coefficient. R_INF_MEAN (default 4, the MAP) is the joint
% unconstrained mean of R_inf; the MAP stays at 4.
    if nargin < 1
        r_inf_mean = 4;
    end
    C = [1, 0.8; 0.8, 1];
    fit = struct('active', [false; true; true], 'posterior_precision', blkdiag(0, inv(C)), ...
        'posterior_mean', [0; r_inf_mean; 4], 'x', [0; 4; 4], 'uncertainty_available', true, ...
        'tau_basis', 1, 'epsilon', 1, 'rbf_type', 'Gaussian', 'tau_fine', [0.1; 1; 10], ...
        'freq', [1; 0.1]);
end

%% Private helpers (ported from test_marginalization, test_effective_sample_size)

function testSampleQuantilesMatchR5GoldenValues(testCase)
    in_private(testCase);
    samples = [9,1,5,3; -2,10,4,0; 7,7,7,7];
    expected = [1,1,2,4,7,9,9; -2,-2,-1,2,7,10,10; 7,7,7,7,7,7,7];
    testCase.verifyEqual(sample_quantiles(samples, [0,.125,.25,.5,.75,.875,1]), expected);
    testCase.verifyEqual(sample_quantiles([8,2,6,4; 3,-1,7,5], [.75;.25;.5]), [7,3,5; 6,1,4]);
    % Constant extension below 0.5/N and above 1 - 0.5/N.
    testCase.verifyEqual(sample_quantiles([40,10,30,20], [0,1/16,1/8,7/8,15/16,1]), ...
        [10,10,10,40,40,40]);
end

function testEffectiveSampleSize(testCase)
    in_private(testCase);
    stream = RandStream('twister', 'Seed', 41);
    ess = effective_sample_size(randn(stream, 4, 10000));
    testCase.verifyGreaterThan(min(ess), 6500);
    testCase.verifyLessThanOrEqual(max(ess), 10000);
    correlated = filter(1, [1, -0.995], randn(stream, 1, 12000));
    testCase.verifyLessThan(effective_sample_size(correlated), 500);
    % Scale-free, also at the ends of the double range.
    block = repmat([0.5*ones(1,16), -0.5*ones(1,16)], 1, 64);
    values = [effective_sample_size(block), effective_sample_size(1e-300*block), ...
        effective_sample_size(1e300*block)];
    testCase.verifyEqual(values, values(1)*[1, 1, 1], 'AbsTol', 0);
    testCase.verifyLessThan(values(1), numel(block));
    % A frozen row carries one draw, never N.
    testCase.verifyEqual(effective_sample_size(repmat([0.8; 1.3; 0], 1, 500)), [1; 1; 1]);
end

%% HMC_exact (ported from test_hmc_limits, test_hmc_transition_integrity,
%% test_posterior_constraints)

function testCovarianceAndPrecisionModesTransformSamePhysicalHalfspace(testCase)
    rng_guard(testCase);
    covariance = diag([4, 1]);
    precision = diag([0.25, 1]);
    m = [0.5; -0.2];
    F = [1, -2];
    g = 0.3;
    rng(82, 'twister');
    A = HMC_exact(F, g, covariance, m, true, 250, [1; 0]);
    rng(82, 'twister');
    B = HMC_exact(F, g, precision, precision*m, false, 250, [1; 0]);
    testCase.verifyEqual(A, B, 'AbsTol', 32*eps(max(abs(A(:)))));
    testCase.verifySize(A, [2, 250]);
    testCase.verifyTrue(all(F*A + g >= 0));
end

function testFixedSeedHalfNormalMomentUsesEffectiveSampleSize(testCase)
    in_private(testCase);
    rng_guard(testCase);
    rng(29, 'twister');
    first = HMC_exact(1, 0, 1, 0, false, 5000, 1);
    rng(29, 'twister');
    second = HMC_exact(1, 0, 1, 0, false, 5000, 1);
    testCase.verifyEqual(first, second, 'AbsTol', 0);
    first = first(501:end);
    standard_error = sqrt((1 - 2/pi)/effective_sample_size(first));
    testCase.verifyTrue(all(first > 0));
    testCase.verifyLessThanOrEqual(abs(mean(first) - sqrt(2/pi)), 6*standard_error);
end

function testCorrelatedGaussianNonAxisHalfspaceMoments(testCase)
    % x ~ N(0, C) truncated to x1 + x2 > 0 has closed-form moments.
    rng_guard(testCase);
    C = [1, 0.6; 0.6, 1];
    rng(71, 'twister');
    X = HMC_exact([1, 1], 0, inv(C), zeros(2, 1), false, 6000, [0.5; 0.5]);
    X = X(:, 1001:end);
    direction = [1; 1];
    variance = direction'*C*direction;
    expected_mean = C*direction/sqrt(variance)*sqrt(2/pi);
    expected_covariance = C - (2/pi)*(C*direction)*(direction'*C)/variance;
    testCase.verifyTrue(all(sum(X, 1) >= 0));
    testCase.verifyEqual(mean(X, 2), expected_mean, 'AbsTol', 0.06);
    testCase.verifyEqual(cov(X.'), expected_covariance, 'AbsTol', 0.07);
end

function testReflectionCapIsSelfTransitionWithWarning(testCase)
    rng_guard(testCase);
    rng(5, 'twister');
    X = testCase.verifyWarning(@() HMC_exact(1, 0, 1, 0, false, 200, 1, 0), ...
        'DRTtools:HMCReflectionLimit');
    testCase.verifyTrue(all(isfinite(X) & X > 0));
    testCase.verifyTrue(any(diff(X) == 0));
    % The statistics flag exactly the transitions that moved the chain.
    rng(5, 'twister');
    [Y, ~, stats] = testCase.verifyWarning(@() HMC_exact(1, 0, 1, 0, false, 200, 1, 0), ...
        'DRTtools:HMCReflectionLimit');
    testCase.verifyEqual(Y, X);
    testCase.verifySize(stats.accepted, [1, 200]);
    testCase.verifyEqual(stats.accepted, diff([1, X]) ~= 0);
    testCase.verifyEqual(stats.capped, nnz(~stats.accepted));
end

function testChainThatNeverLeavesTheStartStopsEarly(testCase)
    % The unconstrained mean lies 1e6 sd below the wall: every trajectory
    % bounces off x = 0 until the reflection cap and the chain never moves
    % from a start 1e-9 inside (2^-30 survives whitening exactly).
    rng_guard(testCase);
    start = 2^-30;
    rng(3, 'twister');
    testCase.verifyError(@() HMC_exact(1, 0, 1, -1e6, false, 1000, start, [], [], 5), ...
        'DRTtools:HMCChainStuck');
    % Without a limit the frozen chain is returned and flagged.
    rng(3, 'twister');
    [X, ~, stats] = testCase.verifyWarning(@() HMC_exact(1, 0, 1, -1e6, false, 5, start), ...
        'DRTtools:HMCReflectionLimit');
    testCase.verifyEqual(X, start*ones(1, 5));
    testCase.verifyFalse(any(stats.accepted));
    testCase.verifyEqual(stats.capped, 5);
end

function testRandomTravelTimeKeepsTheTarget(testCase)
    % A random travel time, drawn independently of the state, leaves the
    % target unchanged: the same truncated moments as the fixed time.
    rng_guard(testCase);
    C = [1, 0.6; 0.6, 1];
    rng(71, 'twister');
    X = HMC_exact([1, 1], 0, inv(C), zeros(2, 1), false, 8000, [0.5; 0.5], [], [], [], true);
    X = X(:, 1001:end);
    direction = [1; 1];
    variance = direction'*C*direction;
    expected_mean = C*direction/sqrt(variance)*sqrt(2/pi);
    expected_covariance = C - (2/pi)*(C*direction)*(direction'*C)/variance;
    testCase.verifyTrue(all(sum(X, 1) >= 0));
    testCase.verifyEqual(mean(X, 2), expected_mean, 'AbsTol', 0.06);
    testCase.verifyEqual(cov(X.'), expected_covariance, 'AbsTol', 0.07);
    % the fixed time stays the default
    rng(4, 'twister');
    fixed = HMC_exact(1, 0, 1, 0, false, 50, 1);
    rng(4, 'twister');
    testCase.verifyEqual(HMC_exact(1, 0, 1, 0, false, 50, 1, [], [], [], false), fixed);
end

function testStuckLimitStopsCapDominatedChains(testCase)
    % With the random travel time a few short trajectories do move this
    % chain, but most reach the cap: it is stopped after 100 transitions.
    rng_guard(testCase);
    rng(3, 'twister');
    err = [];
    try
        HMC_exact(1, 0, 1, -1e6, false, 1000, 2^-30, 1000, [], 100, true);
    catch err
    end
    testCase.verifyNotEmpty(err);
    testCase.verifyEqual(err.identifier, 'DRTtools:HMCChainStuck');
    testCase.verifySubstring(err.message, 'of the first 100 HMC trajectories reached 1000 reflections');
    % a well-behaved chain passes the same check
    rng(3, 'twister');
    [~, ~, stats] = HMC_exact(1, 0, 1, 0, false, 200, 1, 1000, [], 100, true);
    testCase.verifyEqual(stats.capped, 0);
end

function testAutoUsesRejectionWhenTheSecondPilotAffordsIt(testCase)
    % 'auto' tries a second pilot of 16384 proposals when the first (256)
    % has fewer than 8 hits. On C09 on the grid the extend button suggests,
    % at lambda = 1e-3, and on C17 at the lambda of minimum-mean CV, it then
    % uses rejection (2.1.4: HMC, which did not converge in minutes); the
    % draws are those of an explicit sampler = 'rejection'. Where the pilot
    % has no hit (LIB_data at lambda 0.1), 'auto' runs HMC exactly as 2.1.4,
    % the draws of an explicit sampler = 'hmc'. No run is stopped early.
    state = warning;
    testCase.addTeardown(@() warning(state));
    for id = strcat('DRTtools:', {'GridSupport', 'GridEdgePeak', 'OpenLowFrequencyTail', ...
            'LowEffectiveTailSupport'})
        warning('off', id{1});
    end
    o = struct('total_draws', 4000);
    [freq, Z] = boundary20_case('C09');
    grid = fit_drt(freq, Z).diagnostics.suggested_grid;
    fit = fit_drt(freq, Z, struct('tau_grid', grid));
    post = sample_drt_posterior(fit, o);
    testCase.verifyEqual(post.sampler, 'rejection');
    testCase.verifyLessThan(post.rhat_max, 1.05);
    explicit = sample_drt_posterior(fit, setfield(o, 'sampler', 'rejection')); %#ok<SFLD> one field changed
    testCase.verifyEqual(post.gamma_mean_fine, explicit.gamma_mean_fine);
    testCase.verifyEqual(post.gamma_upper_fine, explicit.gamma_upper_fine);
    [freq, Z] = boundary20_case('C17');
    sel = select_lambda_cv(freq, Z, struct(), struct('rule', 'minimum_mean', ...
        'penalty_orders', [1 2]));
    post = sample_drt_posterior(fit_drt(freq, Z, sel.fit_options), o);
    testCase.verifyEqual(post.sampler, 'rejection');
    testCase.verifyLessThan(post.rhat_max, 1.05);
    [freq, Z] = read_eis_file(fullfile(testCase.TestData.root, 'import file samples', ...
        'text files', 'LIB_data.txt'));
    fit = fit_drt(freq, Z, struct('lambda', 0.1));
    post = sample_drt_posterior(fit, o);
    testCase.verifyEqual(post.sampler, 'hmc');
    explicit = sample_drt_posterior(fit, setfield(o, 'sampler', 'hmc')); %#ok<SFLD> one field changed
    testCase.verifyEqual(post.gamma_mean_fine, explicit.gamma_mean_fine);
end

function testMultiChainEffectiveSampleSize(testCase)
    in_private(testCase);
    stream = RandStream('twister', 'Seed', 12);
    iid = randn(stream, 3, 4000);
    testCase.verifyEqual(effective_sample_size(iid, 4), effective_sample_size(iid, 4), 'AbsTol', 0);
    testCase.verifyGreaterThan(effective_sample_size(iid, 4), 3000);
    % one chain: the single-chain estimate
    testCase.verifyEqual(effective_sample_size(iid, 1), effective_sample_size(iid), 'AbsTol', 0);
    % chains around different means carry little information
    shifted = iid + kron([0, 3, -3, 6], ones(3, 1000));
    testCase.verifyLessThan(effective_sample_size(shifted, 4), 100);
    % chains frozen at different values
    frozen = kron([1, 2, 3, 4], ones(1, 1000));
    testCase.verifyLessThan(effective_sample_size(frozen, 4), 10);
end

function testSplitRhat(testCase)
    in_private(testCase);
    stream = RandStream('twister', 'Seed', 13);
    iid = randn(stream, 3, 4000);
    testCase.verifyLessThan(split_rhat(iid, 4), 1.01);
    testCase.verifyGreaterThanOrEqual(split_rhat(iid, 4), 0.99);
    % chains around different means
    shifted = iid + kron([0, 1, -1, 2], ones(3, 1000));
    testCase.verifyGreaterThan(split_rhat(shifted, 4), 1.2);
    % one chain with a trend: the split halves disagree
    trend = randn(stream, 1, 2000) + linspace(0, 4, 2000);
    testCase.verifyGreaterThan(split_rhat(trend, 1), 1.2);
    % same mean, different spread: caught by the folded statistic
    spread = randn(stream, 1, 4000).*kron([1, 1, 1, 6], ones(1, 1000));
    testCase.verifyGreaterThan(split_rhat(spread, 4), 1.05);
    % constant rows, and chains stuck at different values
    testCase.verifyEqual(split_rhat(zeros(2, 400), 4), [1; 1]);
    testCase.verifyEqual(split_rhat(kron([1, 2, 3, 4], ones(1, 100)), 4), Inf);
end

function testChainsAndRhatOfSampling(testCase)
    % 4 chains (default): the draws are concatenated chain after chain, the
    % well-mixed two-parameter posterior has R-hat near 1, and 1 chain works.
    fit = two_parameter_fit(6);
    [post, draws] = sample_drt_posterior(fit, struct('total_draws', 4000, ...
        'interval_probability', 0.9));
    testCase.verifyEqual(post.chains, 4);
    testCase.verifyEqual(post.max_reflections, 10000);
    testCase.verifySize(draws, [3, 2000]);
    testCase.verifyLessThan(post.rhat_max, 1.05);
    testCase.verifyGreaterThan(post.acceptance_rate, 0.9);
    testCase.verifyEqual(post.capped_transitions, 0);
    one = sample_drt_posterior(fit, struct('total_draws', 4000, 'chains', 1, ...
        'interval_probability', 0.9));
    testCase.verifyEqual(one.chains, 1);
    testCase.verifyEqual(one.draws_used, 2000);
    testCase.verifyEqual(mean(draws(3, :)), 2.4, 'AbsTol', 0.06);
end

function testInvalidStartAndPrecisionAreErrors(testCase)
    testCase.verifyError(@() HMC_exact(1, 0, 1, 0, false, 10, -1), ...
        'DRTtools:InvalidHMCInitialCondition');
    testCase.verifyError(@() HMC_exact(1, 0, 1, 0, false, 10, 0), ...
        'DRTtools:InvalidHMCInitialCondition');
    testCase.verifyError(@() HMC_exact(eye(2), zeros(2, 1), [1, 2; 2, 1], [0; 0], ...
        false, 10, [1; 1]), 'DRTtools:HMCPrecisionFailure');
end

%% sample_drt_posterior (ported from test_posterior_sampling, test_marginalization)

function testNuisanceIsHeldAtMapWithExactConditioning(testCase)
    % Joint unconstrained mean (R_inf, gamma) = (6, 4) with correlation 0.8,
    % MAP R_inf = 4. Given R_inf = 4 the coefficient is N(4 + 0.8*(4 - 6),
    % 1 - 0.8^2) = N(2.4, 0.6^2) (truncation at 0 is 4 sd away). Slicing the
    % joint mean instead would centre it on 4.
    [post, draws] = sample_drt_posterior(two_parameter_fit(6), ...
        struct('total_draws', 4000, 'interval_probability', 0.9));
    testCase.verifyEqual(draws(2, :), 4*ones(1, 2000));
    testCase.verifyEqual(draws(1, :), zeros(1, 2000));
    testCase.verifyEqual(mean(draws(3, :)), 2.4, 'AbsTol', 0.06);
    testCase.verifyEqual(std(draws(3, :)), 0.6, 'RelTol', 0.1);
    testCase.verifyEqual(post.gamma_mean_fine(2), mean(draws(3, :)), 'RelTol', 1e-12);
end

function testShippedSpectraHoldRinfAtMap(testCase)
    for c = testCase.TestData.shipped
        label = sprintf('%s grid %d', c.name, c.grid);
        fixed = c.fit.active & (1:numel(c.fit.x)).' <= 2;
        testCase.verifyEqual(c.draws(fixed, :), repmat(c.fit.x(fixed), 1, size(c.draws, 2)), label);
        testCase.verifyEqual(c.draws(~c.fit.active, :), zeros(nnz(~c.fit.active), ...
            size(c.draws, 2)), label);
    end
end

function testMapPeaksStayInsideTheBand(testCase)
    % At every MAP maximum above 10 % of the largest, the MAP lies inside
    % the 99 % band.
    for c = testCase.TestData.shipped
        g = c.fit.gamma_fine;
        peaks = find(islocalmax(g) & g > 0.1*max(g));
        testCase.verifyNotEmpty(peaks);
        testCase.verifyTrue(all(g(peaks) >= c.post.gamma_lower_fine(peaks) & ...
            g(peaks) <= c.post.gamma_upper_fine(peaks)), sprintf('%s grid %d', c.name, c.grid));
    end
end

function testExactConditioningVersusNaiveSlicing(testCase)
    % Two-RC on [1e-7, 100] s: the joint unconstrained R_inf (about 7.2 ohm)
    % is far from the MAP (4.69 ohm). Slicing posterior_mean(3:end)
    % conditions on the former and puts the whole 99 % band below the MAP
    % peak; the exact conditional keeps the MAP inside.
    rng_guard(testCase);
    c = testCase.TestData.shipped(strcmp({testCase.TestData.shipped.name}, 'two_rc') & ...
        [testCase.TestData.shipped.grid] == 2);
    fit = c.fit;
    testCase.verifyGreaterThan(fit.posterior_mean(2) - fit.x(2), 1);
    S = find(fit.active & (1:numel(fit.x)).' >= 3);
    P = (fit.posterior_precision(S, S) + fit.posterior_precision(S, S).')/2;
    rng(0, 'twister');
    X = HMC_exact(eye(numel(S)), zeros(numel(S), 1), P, P*fit.posterior_mean(S), ...
        false, 4000, max(fit.x(S), 1e-10*max(fit.x(S))));
    [peak, k] = max(fit.gamma_fine);
    naive = map_array_to_gamma(fit.tau_fine(k), fit.tau_basis, X(:, 2001:end), ...
        fit.epsilon, fit.rbf_type);
    testCase.verifyLessThan(quantile(naive, 0.995), peak);
    testCase.verifyGreaterThanOrEqual(peak, c.post.gamma_lower_fine(k));
    testCase.verifyLessThanOrEqual(peak, c.post.gamma_upper_fine(k));
end

function testNoFastEndRinfDrainPlateau(testCase)
    % Sampling R_inf jointly moved it into the nodes faster than the
    % measured window (two-RC on [1e-7, 100] s: R_inf 4.7 -> 0.35 ohm, a
    % plateau of 0.8 ohm and 10 ohm of spurious polarization). With R_inf
    % at the MAP, the mean there stays below 2 % of the peak and the area
    % under the mean within 10 % of the MAP area.
    for c = testCase.TestData.shipped
        label = sprintf('%s grid %d', c.name, c.grid);
        t = c.fit.tau_fine;
        fast = t < 1/(2*pi*max(c.fit.freq));
        testCase.verifyLessThan(max([0; c.post.gamma_mean_fine(fast)]), ...
            0.02*max(c.fit.gamma_fine), label);
        testCase.verifyEqual(trapz(log(t), c.post.gamma_mean_fine), ...
            trapz(log(t), c.fit.gamma_fine), 'RelTol', 0.1, label);
    end
end

function testEveryRetainedFullVectorDrawSatisfiesBounds(testCase)
    fit = testCase.TestData.fit;
    post = testCase.TestData.post;
    draws = testCase.TestData.draws;
    testCase.verifySize(draws, [numel(fit.active), 2000]);
    testCase.verifyTrue(all(draws(:) >= 0));
    testCase.verifyEqual(draws(~fit.active, :), zeros(nnz(~fit.active), 2000));
    testCase.verifyEqual(post.draws_used, 2000);
    testCase.verifyEqual(post.tau_fine, fit.tau_fine);
    tol = 1e-12*max(post.gamma_upper_fine);
    testCase.verifyTrue(all(post.gamma_lower_fine >= -tol));
    testCase.verifyTrue(all(post.gamma_lower_fine <= post.gamma_mean_fine + tol));
    testCase.verifyTrue(all(post.gamma_mean_fine <= post.gamma_upper_fine + tol));
end

function testBandsArePointwiseQuantilesOfMappedDraws(testCase)
    in_private(testCase);
    fit = testCase.TestData.fit;
    post = testCase.TestData.post;
    draws = testCase.TestData.draws(3:end, :);
    G = map_array_to_gamma(fit.tau_fine, fit.tau_basis, draws, fit.epsilon, fit.rbf_type);
    q = sample_quantiles(G, [0.005, 0.995]);
    scale = max(q(:));
    testCase.verifyEqual([post.gamma_lower_fine, post.gamma_upper_fine], q, ...
        'AbsTol', 1e-12*scale);
    testCase.verifyEqual(post.gamma_mean_fine, map_array_to_gamma(fit.tau_fine, ...
        fit.tau_basis, mean(draws, 2), fit.epsilon, fit.rbf_type), 'AbsTol', 1e-12*scale);
    % The legacy band (coefficient quantiles, mapped afterwards) is not a
    % quantile of gamma: it is materially wider.
    legacy = map_array_to_gamma(fit.tau_fine, fit.tau_basis, ...
        sample_quantiles(draws, 0.995), fit.epsilon, fit.rbf_type);
    testCase.verifyGreaterThan(max(legacy - q(:, 2)), 0.1*scale);
end

function testRngRestorationAndFixedSeedRepeatability(testCase)
    rng_guard(testCase);
    fit = two_parameter_fit();
    opts = struct('total_draws', 4000, 'interval_probability', 0.9);
    rng(321, 'twister');
    before = rng;
    first = sample_drt_posterior(fit, opts);
    testCase.verifyEqual(rng, before);
    randn(1, 23);
    second = sample_drt_posterior(fit, opts);
    testCase.verifyEqual(second, first);
    testCase.verifyEqual(first.seed, 0);
    opts.seed = 1;
    other = sample_drt_posterior(fit, opts);
    testCase.verifyEqual(other.seed, 1);
    testCase.verifyNotEqual(other.gamma_mean_fine, first.gamma_mean_fine);
end

function testTailSupportWarning(testCase)
    fit = two_parameter_fit();
    % 1000 retained draws give at most 5 effective draws per 0.5 % tail.
    testCase.verifyWarning(@() sample_drt_posterior(fit, struct('total_draws', 4000, ...
        'burn_in', 3000)), 'DRTtools:LowEffectiveTailSupport');
    testCase.verifyWarningFree(@() sample_drt_posterior(fit, struct('total_draws', 4000, ...
        'interval_probability', 0.9)));
end

function testStuckChainIsAnErrorNotAZeroWidthBand(testCase)
    % A nearly unregularized posterior (lambda = 1e-8) whose unconstrained
    % mean lies 1e6 sd below gamma = 0: every HMC trajectory hits the
    % reflection cap. This used to return a band collapsed onto the start
    % with ess_min = total_draws.
    fit = struct('active', [false; false; true], 'posterior_precision', diag([0, 0, 1]), ...
        'posterior_mean', [0; 0; -1e6], 'x', [0; 0; 0], 'uncertainty_available', true, ...
        'tau_basis', 1, 'epsilon', 1, 'rbf_type', 'Gaussian', 'tau_fine', [0.1; 1; 10], ...
        'freq', [1; 0.1], 'lambda', 1e-8);
    sample = @() sample_drt_posterior(fit, struct('total_draws', 4000, 'sampler', 'hmc'));
    testCase.verifyError(sample, 'DRTtools:HMCChainStuck');
    try
        sample();
    catch ME
        testCase.verifySubstring(ME.message, 'lambda = 1e-08');
        testCase.verifySubstring(ME.message, 'Gaussian basis (epsilon = 1)');
    end
end

function testInteriorStartsAndRandomTimeMoveSharpChains(testCase)
    % Single RC, noise-free, lambda = 1e-3: most coefficients sit on
    % gamma = 0 at the MAP. With the interior starts and the random travel
    % time of sample_drt_posterior, 24 to 36 of the first 100 trajectories
    % of chain 1 move it (seeds 0-9) before the stuck check stops the chain
    % at max_reflections = 1000. Started at the MAP (just inside) or with
    % the fixed time pi/2, none moves for any of these seeds.
    freq = logspace(5, -1, 61).';
    Z = 10 + 40./(1 + 1i*2*pi*freq*1e-3);
    fit = fit_drt(freq, Z, struct('lambda', 1e-3, 'grid_check', false));
    err = [];
    try
        sample_drt_posterior(fit, struct('sampler', 'hmc', 'total_draws', 4000, ...
            'max_reflections', 1000));
    catch err
    end
    assertNotEmpty(testCase, err, 'The chain is expected to stop at the stuck check.');
    verifyEqual(testCase, err.identifier, 'DRTtools:HMCChainStuck');
    moved = regexp(err.message, ['^Chain 1: \d+ of the first 100 HMC trajectories ' ...
        'reached 1000 reflections and (\d+) moved the chain'], 'tokens', 'once');
    assertNotEmpty(testCase, moved, err.message);
    verifyGreaterThanOrEqual(testCase, str2double(moved{1}), 10, err.message);
end

function testPiecewiseLinearZeroRowsDoNotEnterEss(testCase)
    % PWL gamma is exactly zero on tau_fine outside tau_basis. Those rows
    % are left out of ess_min; counted as frozen they would give ESS = 1.
    [freq, Z] = make_zarc_data(4);
    noise = RandStream('twister', 'Seed', 7);
    Z = Z + 0.01*abs(Z).*complex(randn(noise, size(Z)), randn(noise, size(Z)));
    state = warning('off', 'DRTtools:LowEffectiveTailSupport');
    restore = onCleanup(@() warning(state));
    tail_state = warning('off', 'DRTtools:OpenLowFrequencyTail');
    restore_tail = onCleanup(@() warning(tail_state));
    fit = fit_drt(freq, Z, struct('lambda', 0.1, 'rbf_type', 'Piecewise linear'));
    outside = fit.tau_fine < fit.tau_basis(1) | fit.tau_fine > fit.tau_basis(end);
    testCase.assertNotEmpty(find(outside, 1));
    post = sample_drt_posterior(fit, struct('total_draws', 4000));
    testCase.verifyEqual(post.gamma_upper_fine(outside), zeros(nnz(outside), 1));
    testCase.verifyGreaterThan(post.ess_min, 100);
    testCase.verifyLessThanOrEqual(post.ess_min, post.draws_used);
end

function testOptionsAndUnavailableUncertainty(testCase)
    fit = two_parameter_fit();
    bad = {struct('total_draws', 3999), struct('total_draws', 40001), ...
        struct('total_draws', 5000.5), struct('burn_in', 20000), struct('burn_in', -1), ...
        struct('interval_probability', 1), struct('interval_probability', 0), ...
        struct('chains', 0), struct('chains', 9), struct('chains', 2.5), ...
        struct('max_reflections', 50), struct('max_reflections', 2e6), ...
        struct('total_draws', 4000, 'burn_in', 3900)};
    for k = 1:numel(bad)
        testCase.verifyError(@() sample_drt_posterior(fit, bad{k}), ...
            'DRTtools:InvalidSamplingOptions');
    end
    testCase.verifyError(@() sample_drt_posterior(fit, struct('draws', 4000)), ...
        'DRTtools:UnknownOption');
    fit.uncertainty_available = false;
    testCase.verifyError(@() sample_drt_posterior(fit), 'DRTtools:UncertaintyUnavailable');
end


function testSamplingNeedsAFitDrtResultAndAHandle(testCase)
    for bad = {struct(), [], 'fit', rmfield(two_parameter_fit(), 'posterior_mean')}
        testCase.verifyError(@() sample_drt_posterior(bad{1}), ...
            'DRTtools:InvalidSamplingOptions');
    end
    testCase.verifyError(@() sample_drt_posterior(), 'DRTtools:InvalidSamplingOptions');
    testCase.verifyError(@() sample_drt_posterior(two_parameter_fit(), ...
        struct('total_draws', 4000, 'progress_fn', 'abc')), 'DRTtools:InvalidSamplingOptions');
end
