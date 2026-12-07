function tests = test_selection
%TEST_SELECTION select_lambda_cv: folds, reference weight, scores, rules, goldens.
    tests = functiontests(localfunctions);
end

function setup(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
        'DRTtools:GridEdgePeak', ...
        'DRTtools:OpenLowFrequencyTail', 'DRTtools:NoiseScaleUndefined', ...
        'DRTtools:SelectionAtGridBoundary', 'DRTtools:SelectionFallback'}));
end

function [freq, Z, tau] = zarc_fixture()
% Noisy ZARC, 31 points, 1 % noise, on a fixed 33-node grid.
    [freq, Z] = make_zarc_data(4);
    noise = RandStream('twister', 'Seed', 11);
    Z = Z + 0.01*abs(Z).*complex(randn(noise, size(Z)), randn(noise, size(Z)));
    tau = logspace(-6, 2, 33).';
end

function [A_re, A_im, M] = model(freq, tau, inductance, order)
    epsilon = compute_epsilon(tau, 0.5, 'Gaussian', 'FWHM Coefficient');
    [A_re, A_im] = assemble_A(freq, tau, epsilon, 'Gaussian');
    A_re(:, 2) = 1;
    if inductance
        A_im(:, 1) = 2*pi*freq;
    end
    M = assemble_penalty(tau, epsilon, 'Gaussian', order);
end

function reference = hand_reference(A_w, nuisance, M)
% ||(I - P_n) A_gamma||_F^2 / trace(M), with P_n the projector on the nuisance columns.
    A_n = A_w(:, nuisance);
    A_gamma = A_w(:, 3:end);
    projected = A_gamma - A_n*pinv(A_n)*A_gamma;
    reference = norm(projected, 'fro')^2/trace(M);
end

%% Golden: 2.0.10 blocked selection

function testGoldenBlockedSelection(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    data = load(fullfile(root, 'tests', 'golden', 'datasets.mat'));
    % The 2.0.10 solves did not converge on the ill-conditioned LIB set; the
    % exact LSQNONNEG minimum (a lower objective on every LIB fit, see
    % test_fit_drt/testGoldenFits) moves its fold scores and standard errors
    % by up to 1 % (measured 0.82 % and 0.99 %), so LIB compares them to
    % 2e-2. The chosen rho and lambda are unchanged.
    for name = {'zarc_noisy', 'lib'}
        ds = data.(name{1});
        score_tol = 1e-6;
        if strcmp(name{1}, 'lib')
            score_tol = 2e-2;
        end
        golden = load(fullfile(root, 'tests', 'golden', ['selection_' name{1} '.mat']));
        for g = golden.selection.'
            sel = select_lambda_cv(ds.freq, complex(ds.Z_re, ds.Z_im), ...
                struct('tau_grid', ds.tau_extended_window), ...
                struct('folds', 'blocked', 'rule', g.rule, 'rho_grid', g.rho_grid));
            label = [name{1} ', ' g.rule];
            testCase.verifyEqual(size(sel.scores, 1), g.fold_count, label);
            testCase.verifyEqual(sel.rho, g.selected_rho, 'RelTol', 1e-12, label);
            testCase.verifyEqual(sel.lambda, g.selected_lambda, 'RelTol', 1e-8, label);
            testCase.verifyEqual(sel.mean(:), g.scores, 'RelTol', score_tol, label);
            testCase.verifyEqual(sel.se(:), g.standard_errors, 'RelTol', score_tol, label);
        end
    end
end

%% Folds

function testFoldSchemesPartitionFrequencies(testCase)
    [freq, Z, tau] = zarc_fixture();
    N = numel(freq);
    for K = [3, 4]
        inter = select_lambda_cv(freq, Z, struct('tau_grid', tau), ...
            struct('rho_grid', 1e-2, 'fold_count', K));
        block = select_lambda_cv(freq, Z, struct('tau_grid', tau), ...
            struct('rho_grid', 1e-2, 'fold_count', K, 'folds', 'blocked'));
        testCase.verifyEqual(inter.folds, 'interleaved');
        testCase.verifyEqual(inter.fold_index, mod((0:N-1).', K) + 1);
        % Blocked: contiguous in descending frequency, sizes differ by at
        % most one, the larger blocks first (2.0.10).
        testCase.verifyTrue(all(diff(block.fold_index) >= 0));
        sizes = accumarray(block.fold_index, 1).';
        testCase.verifyEqual(sizes, floor(N/K) + ((1:K) <= mod(N, K)));
        testCase.verifySize(block.scores, [K, 1]);
        testCase.verifyTrue(all(isfinite([inter.scores; block.scores])));
    end
end

function testFoldScoresMatchDirectCalculation(testCase)
    % Each score is the mean squared whitened error over the held-out real
    % and imaginary rows of whole frequencies, from a fit of the other
    % frequencies with lambda = rho*lambda_ref(training rows). The weights
    % are scaled to unit mean square of 1/sd, as fit_drt and select_lambda_cv
    % do; fit_drt scales the training sd(train) by its own factor c_train,
    % which multiplies its data term by 1/c_train^2, and so lambda with it.
    [freq, Z, tau] = zarc_fixture();
    sd = linspace(0.5, 2, numel(freq)).';
    sd = sd*sqrt(mean(1./sd.^2));
    rho = [1e-3, 1e-1];
    [A_re, A_im, M] = model(freq, tau, true, 1);
    for mode = {'Combined Re-Im Data', 'Re Data', 'Im Data'}
        used = [~strcmp(mode{1}, 'Im Data'), ~strcmp(mode{1}, 'Re Data')];
        nuisance = [used(2); used(1)];
        stack = @(rows) [A_re(rows(:) & used(1), :); A_im(rows(:) & used(2), :)] ...
            ./[sd(rows(:) & used(1)); sd(rows(:) & used(2))];
        data = @(rows) [real(Z(rows(:) & used(1))); imag(Z(rows(:) & used(2)))] ...
            ./[sd(rows(:) & used(1)); sd(rows(:) & used(2))];
        fo = struct('tau_grid', tau, 'data_used', mode{1}, 'weights', sd, 'inductance', true);
        sel = select_lambda_cv(freq, Z, fo, struct('rho_grid', rho, 'fold_count', 3));
        testCase.verifyEqual(sel.lambda_reference, hand_reference(stack(true(size(freq))), ...
            nuisance, M), 'RelTol', 1e-10, mode{1});
        for k = 1:3
            train = sel.fold_index ~= k;
            reference = hand_reference(stack(train), nuisance, M);
            for j = 1:2
                fk = setfield(fo, 'weights', sd(train)); %#ok<SFLD> inline copy with one field changed
                fk.lambda = rho(j)*reference/mean(1./sd(train).^2);
                fit = fit_drt(freq(train), Z(train), fk);
                direct = mean((stack(~train)*fit.x - data(~train)).^2);
                testCase.verifyEqual(sel.scores(k, j), direct, 'RelTol', 1e-8, mode{1});
            end
        end
    end
end

%% Reference weight (ported from testLambdaReferenceMatchesProjectedHandSystemAndDuplicates)

function testLambdaReferenceScalesWithUnitsAndWeights(testCase)
    % 2.1.1 rejects duplicate frequencies, so the duplicated-rows check
    % becomes the equivalent scaling: data in other units leave rho and the
    % selection unchanged, and a constant std gives the unweighted rows
    % (the weights are scaled to unit mean square), so lambda_ref and the
    % scores do not change. They followed 1/std^2 (1e4) before.
    [freq, Z, tau] = zarc_fixture();
    rho = logspace(-4, 0, 5);
    opts = struct('rho_grid', rho, 'fold_count', 3);
    base = select_lambda_cv(freq, Z, struct('tau_grid', tau), opts);
    milli = select_lambda_cv(freq, 1e3*Z, struct('tau_grid', tau), opts);
    weighted = select_lambda_cv(freq, Z, struct('tau_grid', tau, 'weights', 1e-2), opts);
    testCase.verifyEqual(milli.lambda_reference, base.lambda_reference, 'RelTol', 1e-12);
    testCase.verifyEqual(weighted.lambda_reference, base.lambda_reference, 'RelTol', 1e-12);
    testCase.verifyEqual(milli.scores, 1e6*base.scores, 'RelTol', 1e-6);
    testCase.verifyEqual(weighted.scores, base.scores, 'RelTol', 1e-6);
    testCase.verifyEqual([milli.rho, weighted.rho], [base.rho, base.rho]);
end

function [freq, Z] = two_arc_spectrum()
% Two ZARCs, 71 points, 0.5 % noise; at 1 ohm its scores are about 0.09 ohm^2.
    noise = RandStream('twister', 'Seed', 1);
    freq = logspace(5, -2, 71).';
    w = 2*pi*freq;
    Z = 10 + 30./(1 + (1i*w*1e-3).^0.8) + 50./(1 + (1i*w*0.1).^0.9);
    Z = Z + 0.005*abs(Z).*(randn(noise, 71, 1) + 1i*randn(noise, 71, 1));
end

function verifySameSelection(testCase, small, base, s)
% SMALL is the selection for s*Z, BASE the one for Z.
    testCase.verifyEqual(small.rho, base.rho);
    testCase.verifyEqual(small.penalty_type, base.penalty_type);
    testCase.verifyEqual(small.rule_applied, base.rule_applied);
    testCase.verifyEqual([small.fallback, small.boundary], [base.fallback, base.boundary]);
    testCase.verifyEqual(small.mean, s^2*base.mean, 'RelTol', 1e-8);
    testCase.verifyEqual(small.lambda, base.lambda, 'RelTol', 1e-8);
end

function testSmallUnitsChooseTheSameRho(testCase)
    % Scores below 1e-14 ohm^2 once fell under an absolute tie tolerance of
    % 1.4e-14, and a larger rho won (100 at 1e-9*Z, 0.1 at 1e-6*Z, 0.003162 at Z).
    [freq, Z] = two_arc_spectrum();
    for rule = {'minimum_mean', 'one_standard_error'}
        for orders = {[1 2], []}
            opts = struct('rule', rule{1});
            if ~isempty(orders{1})
                opts.penalty_orders = orders{1};
            end
            base = select_lambda_cv(freq, Z, struct(), opts);
            for s = [1e-9 1e-6 1e-3]
                small = select_lambda_cv(freq, s*Z, struct(), opts);
                verifySameSelection(testCase, small, base, s);
            end
        end
    end
end

function testOhmAgainstMilliohm(testCase)
    % A large-format cell: max |Z| = 0.5 milliohm, given in ohm and in
    % milliohm. With the default order, ohm once gave rho = 0.001 and
    % milliohm 0.000316.
    [freq, Z] = two_arc_spectrum();
    ohm = 5e-4/max(abs(Z))*Z;
    for rule = {'minimum_mean', 'one_standard_error'}
        for orders = {[1 2], []}
            opts = struct('rule', rule{1});
            if ~isempty(orders{1})
                opts.penalty_orders = orders{1};
            end
            milli = select_lambda_cv(freq, 1e3*ohm, struct(), opts);
            in_ohm = select_lambda_cv(freq, ohm, struct(), opts);
            verifySameSelection(testCase, in_ohm, milli, 1e-3);
        end
    end
end

%% Repeatability and order (ported from testInputOrderInvarianceAndExactRepeatability)

function testInputOrderInvarianceAndExactRepeatability(testCase)
    [freq, Z, tau] = zarc_fixture();
    sd = linspace(1, 3, numel(freq)).';
    fo = struct('tau_grid', tau, 'weights', sd);
    opts = struct('rho_grid', logspace(-3, 0, 4), 'fold_count', 4);
    before = rng;
    first = select_lambda_cv(freq, Z, fo, opts);
    again = select_lambda_cv(freq, Z, fo, opts);
    p = randperm(RandStream('twister', 'Seed', 5), numel(freq));
    permuted = select_lambda_cv(freq(p), Z(p), struct('tau_grid', flipud(tau), ...
        'weights', sd(p)), opts);
    testCase.verifyEqual(rng, before);
    testCase.verifyEqual(again, first);
    testCase.verifyEqual(permuted.scores, first.scores);
    testCase.verifyEqual([permuted.rho, permuted.lambda], [first.rho, first.lambda]);
    testCase.verifyEqual(permuted.fold_index, first.fold_index);
    testCase.verifyEqual(first.fit_options.weights, sd);
end

%% Selection rules

function testSmoothSyntheticWinnerBeatsRegularizationBoundaries(testCase)
    freq = logspace(4, -2, 18).';
    tau = logspace(-5, 2, 14).';
    epsilon = compute_epsilon(tau, 0.5, 'Piecewise linear', 'FWHM Coefficient');
    [A_re, A_im] = assemble_A(freq, tau, epsilon, 'Piecewise linear');
    A_re(:, 2) = 1;
    u = log(tau);
    x = [0; 2.5; 1.4*exp(-((u - mean(u))/(0.24*(u(end) - u(1)))).^2)];
    noise = RandStream('twister', 'Seed', 9321);
    Z = complex(A_re*x, A_im*x) + 0.12*complex(randn(noise, 18, 1), randn(noise, 18, 1));
    fo = struct('tau_grid', tau, 'rbf_type', 'Piecewise linear');
    % The base fit at lambda = 1e-3 has a noise peak pinned to the fast end
    % of this short grid. 2.1.3 hid it; since 2.1.4 select_lambda_cv reports
    % it (DRTtools:SelectionGridSupport). This test is about the scores.
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
        'DRTtools:SelectionGridSupport'));
    sel = testCase.verifyWarningFree(@() select_lambda_cv(freq, Z, fo, ...
        struct('rho_grid', [1e-12, 1e-5, 1e-2, 1e1, 1e12], 'fold_count', 3)));
    testCase.verifyFalse(sel.boundary);
    testCase.verifyLessThan(min(sel.mean), min(sel.mean([1, end])));
    testCase.verifyEqual(sel.lambda, sel.rho*sel.lambda_reference, 'RelTol', 1e-15);
end

function testRulesMinimumMeanAndOneStandardError(testCase)
    % The minimum of this fixture is the first rho: without the fallback,
    % 'minimum_mean' keeps it.
    [freq, Z, tau] = zarc_fixture();
    opts = struct('rho_grid', logspace(-4, 2, 13), 'fold_count', 4, ...
        'fallback_on_boundary', false);
    minimum = select_lambda_cv(freq, Z, struct('tau_grid', tau), opts);
    opts.rule = 'one_standard_error';
    one_se = select_lambda_cv(freq, Z, struct('tau_grid', tau), opts);
    testCase.verifyEqual(one_se.scores, minimum.scores);
    testCase.verifyEqual(minimum.se, std(minimum.scores, 0, 1)/2, 'RelTol', 1e-14);
    [best, at] = min(minimum.mean);
    testCase.verifyEqual(minimum.rho, minimum.rho_grid(at));
    eligible = minimum.rho_grid(minimum.mean <= best + minimum.se(at));
    testCase.verifyEqual(one_se.rho, max(eligible));
    testCase.verifyGreaterThan(one_se.rho, minimum.rho);
    testCase.verifyEqual(one_se.fit_options.lambda, one_se.rho*one_se.lambda_reference, ...
        'RelTol', 1e-15);
end

function testPenaltyOrdersAreScoredJointly(testCase)
    % The minimum is on the first rho; the check below is of the plain
    % minimum, without the lower-end fallback.
    [freq, Z, tau] = zarc_fixture();
    opts = struct('rho_grid', [1e-1, 1e-3, 1e-2, 1e-2], 'fold_count', 3, ...
        'fallback_on_boundary', false);
    first = select_lambda_cv(freq, Z, struct('tau_grid', tau), opts);
    testCase.verifyEqual(first.rho_grid, [1e-3, 1e-2, 1e-1]);
    testCase.verifyEqual(first.penalty_orders, 1);
    opts.penalty_orders = [2, 1];
    both = select_lambda_cv(freq, Z, struct('tau_grid', tau), opts);
    testCase.verifyEqual(both.penalty_orders, [1, 2]);
    testCase.verifySize(both.scores, [3, 3, 2]);
    testCase.verifySize(both.mean, [2, 3]);
    testCase.verifyEqual(both.scores(:, :, 1), first.scores);
    [~, at] = min(both.mean(:));
    [o, j] = ind2sub(size(both.mean), at);
    names = {'1st-order L2', '2nd-order L2'};
    testCase.verifyEqual(both.penalty_type, names{o});
    testCase.verifyEqual(both.fit_options.penalty_type, names{o});
    testCase.verifyEqual(both.rho, both.rho_grid(j));
end

function testOneStandardErrorPrefersLargerRhoThenHigherOrder(testCase)
    [freq, Z, tau] = zarc_fixture();
    sel = select_lambda_cv(freq, Z, struct('tau_grid', tau), struct('rho_grid', ...
        logspace(-4, 2, 13), 'fold_count', 4, 'penalty_orders', [1, 2], ...
        'rule', 'one_standard_error'));
    [best, at] = min(sel.mean(:));
    [o, j] = find(sel.mean <= best + sel.se(at));
    j_max = max(j);
    o_max = max(o(j == j_max));
    names = {'1st-order L2', '2nd-order L2'};
    testCase.verifyEqual(sel.rho, sel.rho_grid(j_max));
    testCase.verifyEqual(sel.penalty_type, names{o_max});
    testCase.verifyEqual(sel.lambda_reference*sel.rho, sel.lambda);
end

function testBoundaryWarning(testCase)
    % A choice on the first or last rho that is kept warns about the
    % boundary; a lower-end minimum replaced by the larger one-SE choice
    % warns about the fallback instead, naming both rho.
    [freq, Z, tau] = zarc_fixture();
    warning('on', 'DRTtools:SelectionAtGridBoundary');
    warning('on', 'DRTtools:SelectionFallback');
    run = @(opts) select_lambda_cv(freq, Z, struct('tau_grid', tau), opts);
    sel = testCase.verifyWarning(@() run(struct('rho_grid', 1e-2, 'fold_count', 3)), ...
        'DRTtools:SelectionAtGridBoundary');
    testCase.verifyTrue(sel.boundary);
    testCase.verifyFalse(sel.fallback);
    sel = testCase.verifyWarning(@() run(struct('rho_grid', [1e-12, 1e-11], ...
        'fold_count', 3)), 'DRTtools:SelectionAtGridBoundary');
    testCase.verifyEqual(sel.rho, 1e-11);

    grid = logspace(-3, -1, 5);
    sel = testCase.verifyWarning(@() run(struct('rho_grid', grid, 'fold_count', 4)), ...
        'DRTtools:SelectionFallback');
    [message, id] = lastwarn;
    testCase.verifyEqual(id, 'DRTtools:SelectionFallback');
    testCase.verifySubstring(message, sprintf('rho = %g', grid(1)));
    testCase.verifySubstring(message, sprintf('rho = %g', sel.rho));
    testCase.verifyGreaterThan(sel.rho, grid(1));
    testCase.verifyFalse(sel.boundary);
    sel = testCase.verifyWarning(@() run(struct('rho_grid', grid, 'fold_count', 4, ...
        'fallback_on_boundary', false)), 'DRTtools:SelectionAtGridBoundary');
    testCase.verifyEqual(sel.rho, grid(1));
end

%% Lower-end fallback

function [freq, Z, fo] = sample_spectrum(name)
% A bundled sample with the GUI defaults (Gaussian, shape 0.5, legacy grid).
    root = fileparts(fileparts(mfilename('fullpath')));
    [freq, Z] = read_eis_file(fullfile(root, 'import file samples', 'csv files', name));
    fo = struct('rbf_type', 'Gaussian', 'penalty_type', '2nd-order L2');
end

function testLowerEndFallbackOnBundledSample(testCase)
    % zarc_data.csv: the minimum-mean score is on the first rho; 'auto'
    % (and true) take the one-SE choice of the same scores, which is larger.
    [freq, Z, fo] = sample_spectrum('zarc_data.csv');
    opts = struct('penalty_orders', [1, 2]);
    run = @(changes) select_lambda_cv(freq, Z, fo, merge(opts, changes));
    warning('on', 'DRTtools:SelectionFallback');
    auto = testCase.verifyWarning(@() run(struct()), 'DRTtools:SelectionFallback');
    warning('off', 'DRTtools:SelectionFallback');
    kept = run(struct('fallback_on_boundary', false));
    one_se = run(struct('rule', 'one_standard_error'));
    testCase.verifyEqual(kept.rho, kept.rho_grid(1));
    testCase.verifyEqual([kept.rule, kept.rule_applied], ['minimum_mean', 'minimum_mean']);
    testCase.verifyFalse(kept.fallback);
    testCase.verifyTrue(kept.boundary);
    testCase.verifyGreaterThan(one_se.rho, kept.rho);

    testCase.verifyEqual(auto.rule, 'minimum_mean');
    testCase.verifyEqual(auto.rule_applied, 'one_standard_error');
    testCase.verifyTrue(auto.fallback);
    testCase.verifyFalse(auto.boundary);
    testCase.verifyEqual(auto.scores, kept.scores);
    for field = {'rho', 'lambda', 'lambda_reference', 'penalty_type', 'fit_options'}
        testCase.verifyEqual(auto.(field{1}), one_se.(field{1}), field{1});
    end
    testCase.verifyEqual(run(struct('fallback_on_boundary', true)), auto);
    testCase.verifyEqual(run(struct('fallback_on_boundary', "auto")), auto);
end

function testFallbackOffKeepsLowerEndChoice(testCase)
    % fallback_on_boundary = false returns the choice of 2.1.1 before the
    % fallback: the lowest mean score, here the first rho, lambda 1.779e-6.
    [freq, Z, fo] = sample_spectrum('zarc_data.csv');
    sel = select_lambda_cv(freq, Z, fo, struct('penalty_orders', [1, 2], ...
        'fallback_on_boundary', false));
    [~, at] = min(sel.mean(:));
    [o, j] = ind2sub(size(sel.mean), at);
    testCase.verifyEqual([o, j], [2, 1]);
    testCase.verifyEqual(sel.rho, 1e-4);
    testCase.verifyEqual(sel.lambda, 1.779e-6, 'RelTol', 1e-3);
    testCase.verifyEqual(sel.penalty_type, '2nd-order L2');
    testCase.verifyTrue(sel.boundary);
    testCase.verifyEqual(sel.lambda, sel.rho*sel.lambda_reference, 'RelTol', 1e-15);
end

function testFallbackLeavesOtherChoicesUnchanged(testCase)
    [freq, Z, tau] = zarc_fixture();
    fo = struct('tau_grid', tau);
    both = @(opts) {select_lambda_cv(freq, Z, fo, opts), select_lambda_cv(freq, Z, fo, ...
        merge(opts, struct('fallback_on_boundary', false)))};
    % an interior minimum (quickstart_two_rc.csv)
    [qf, qZ, qo] = sample_spectrum('quickstart_two_rc.csv');
    interior = testCase.verifyWarningFree(@() select_lambda_cv(qf, qZ, qo, ...
        struct('penalty_orders', [1, 2])));
    testCase.verifyGreaterThan(interior.rho, interior.rho_grid(1));
    % Since 2.1.4 sel records the resolved option itself
    % (fallback_on_boundary); everything else is identical.
    off = select_lambda_cv(qf, qZ, qo, struct('penalty_orders', [1, 2], ...
        'fallback_on_boundary', false));
    testCase.verifyEqual([interior.fallback_on_boundary, off.fallback_on_boundary], [true, false]);
    testCase.verifyEqual(rmfield(off, 'fallback_on_boundary'), ...
        rmfield(interior, 'fallback_on_boundary'));
    testCase.verifyFalse(interior.fallback);
    % the upper end, the one-SE choice on the first rho as well, and the
    % one-SE rule itself
    for opts = {struct('rho_grid', [1e-12, 1e-11], 'fold_count', 3), ...
            struct('rho_grid', logspace(-1, 2, 7), 'fold_count', 4), ...
            struct('rho_grid', logspace(-4, 2, 13), 'fold_count', 4, ...
            'rule', 'one_standard_error')}
        pair = both(opts{1});
        testCase.verifyEqual(rmfield(pair{1}, 'fallback_on_boundary'), ...
            rmfield(pair{2}, 'fallback_on_boundary'));
        testCase.verifyFalse(pair{1}.fallback);
        testCase.verifyEqual(pair{1}.rule_applied, pair{1}.rule);
    end
end

%% Failures (ported from testFailureIsRetainedWithoutCorruptingOtherScores)

function testFailureScoresInfWithoutCorruptingOtherScores(testCase)
    % rho = realmax overflows lambda (lambda_ref >> 1 for small std), so its
    % fits fail.
    [freq, Z, tau] = zarc_fixture();
    fo = struct('tau_grid', tau, 'weights', 1e-3);
    opts = struct('rho_grid', [1e-3, 1e-1], 'fold_count', 3);
    clean = select_lambda_cv(freq, Z, fo, opts);
    opts.rho_grid = [1e-3, 1e-1, realmax];
    failed = select_lambda_cv(freq, Z, fo, opts);
    testCase.verifyEqual(failed.scores(:, 3), Inf(3, 1));
    testCase.verifyEqual([failed.mean(3), failed.se(3)], [Inf, Inf]);
    testCase.verifyEqual(failed.scores(:, 1:2), clean.scores);
    testCase.verifyEqual(failed.rho, clean.rho);
    opts.rho_grid = realmax;
    testCase.verifyError(@() select_lambda_cv(freq, Z, fo, opts), 'DRTtools:SelectionFailed');
end

%% Output and options

function testFitOptionsAreReadyForFitDrt(testCase)
    [freq, Z, tau] = zarc_fixture();
    fo = struct('tau_grid', tau, 'inductance', true, 'lambda', 5);
    sel = select_lambda_cv(freq, Z, fo, struct('rho_grid', logspace(-3, 0, 4), 'fold_count', 3));
    testCase.verifyEqual(rmfield(sel.fit_options, {'lambda', 'penalty_type'}), ...
        rmfield(fo, 'lambda'));
    fit = fit_drt(freq, Z, sel.fit_options);
    testCase.verifyEqual(fit.lambda, sel.lambda);
    testCase.verifyEqual(fit.penalty_type, '1st-order L2');
    testCase.verifyEqual(fit.tau_basis, tau);
end

function testRelativeWeightsSelectionInAnyUnitAndItsFit(testCase)
    % The same rho for Z and 1e-3*Z with relative weights, and fit_options
    % gives in fit_drt the fit of the selected candidate: the solve at
    % sel.lambda on the rows divided by |Z| scaled to unit mean square of
    % the weights.
    [freq, Z] = two_arc_spectrum();
    fo = struct('weights', 'relative');
    opts = struct('rho_grid', logspace(-4, 0, 9));
    sel = select_lambda_cv(freq, Z, fo, opts);
    milli = select_lambda_cv(freq, 1e-3*Z, fo, opts);
    testCase.verifyEqual(milli.rho, sel.rho);
    testCase.verifyEqual(milli.lambda, sel.lambda, 'RelTol', 1e-8);
    fit = fit_drt(freq, Z, sel.fit_options);
    testCase.verifyEqual(fit.lambda, sel.lambda);
    sd = abs(Z)*sqrt(mean(1./abs(Z).^2));
    order = find(strcmp(sel.penalty_type, {'0th-order L2', '1st-order L2', '2nd-order L2'})) - 1;
    [A_re, A_im] = assemble_A(freq, fit.tau_basis, fit.epsilon, fit.rbf_type);
    A_re(:, 2) = 1;
    M = assemble_penalty(fit.tau_basis, fit.epsilon, fit.rbf_type, order);
    active = fit.active;
    A = [A_re(:, active); A_im(:, active)]./[sd; sd];
    b = [real(Z); imag(Z)]./[sd; sd];
    H = 2*(A.'*A + sel.lambda*M(active, active));
    qp = optimoptions('quadprog', 'Display', 'off', 'OptimalityTolerance', 1e-12, ...
        'ConstraintTolerance', 1e-12, 'StepTolerance', 1e-14);
    direct = quadprog((H + H.')/2, -2*A.'*b, [], [], [], [], zeros(nnz(active), 1), ...
        [], [], qp);
    objective = @(x) sum((A*x - b).^2) + sel.lambda*(x.'*M(active, active)*x);
    testCase.verifyEqual(objective(fit.x(active)), objective(direct), 'RelTol', 1e-8);
    testCase.verifyLessThanOrEqual(norm(A*(fit.x(active) - direct))/norm(A*direct), 1e-6);
end

function testInvalidOptions(testCase)
    [freq, Z, tau] = zarc_fixture();
    fo = struct('tau_grid', tau);
    run = @(o) select_lambda_cv(freq, Z, fo, o);
    testCase.verifyError(@() run(struct('fold', 3)), 'DRTtools:UnknownOption');
    testCase.verifyError(@() select_lambda_cv(freq, Z, struct('lamda', 1)), ...
        'DRTtools:UnknownOption');
    for bad = {struct('fold_count', 1), struct('fold_count', 2.5), ...
            struct('folds', 'random'), struct('rule', 'gcv'), struct('rho_grid', []), ...
            struct('rho_grid', [1, -1]), struct('penalty_orders', 3), struct('fold_count', 32), ...
            struct('fallback_on_boundary', 'on'), struct('fallback_on_boundary', 1), ...
            struct('fallback_on_boundary', [true, false])}
        testCase.verifyError(@() run(bad{1}), 'DRTtools:InvalidSelectionOptions');
    end
    % 12 points in 3 folds leave 8 training frequencies; fit_drt needs 10.
    testCase.verifyError(@() select_lambda_cv(freq(1:12), Z(1:12), fo, ...
        struct('fold_count', 3)), 'DRTtools:InvalidSelectionOptions');
end

%% Grid and lambda as separate decisions (2.1.4)

function sel = select_case(id, fit_opts)
% cv_min as the GUI calls it, on a Boundary-20 case.
    [freq, Z] = boundary20_case(id);
    sel = select_lambda_cv(freq, Z, fit_opts, struct('rule', 'minimum_mean', ...
        'penalty_orders', [1 2]));
end

function testSelectionFieldsStateRequestAndChoice(testCase)
    [freq, Z, tau] = zarc_fixture();
    sel = select_lambda_cv(freq, Z, struct('tau_grid', tau), struct('rho_grid', ...
        logspace(-3, 0, 4), 'fold_count', 3, 'fallback_on_boundary', false));
    names = fieldnames(sel).';
    testCase.verifyEqual(names(end-5:end), {'fit_options', 'fallback_on_boundary', ...
        'extend_on_edge_peak', 'grid_extended', 'grid_extension', 'grid_diagnostics'});
    testCase.verifyEqual(sel.fallback_on_boundary, false);
    testCase.verifyEqual(sel.extend_on_edge_peak, false);
    testCase.verifyFalse(sel.grid_extended);
    testCase.verifyEmpty(sel.grid_extension);
    testCase.verifyFalse(isfield(sel.fit_options, 'extend_on_edge_peak'));
    for mode = {'auto', true}
        sel = select_lambda_cv(freq, Z, struct('tau_grid', tau), struct('rho_grid', ...
            logspace(-3, 0, 4), 'fold_count', 3, 'fallback_on_boundary', mode{1}));
        testCase.verifyEqual(sel.fallback_on_boundary, true);
    end
end

function testExtensionSelectsLambdaOnTheSuggestedGrid(testCase)
    % C07: a 1 ohm process in the fast gap. lambda selected on tau = 1/f and
    % reused on the extended grid gave R_inf = 0.52 ohm (truth 2) in 2.1.3;
    % selected on the extended grid it is within 15 % of 2 ohm.
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
        'DRTtools:GridSupport', 'DRTtools:RinfTradeOff', 'DRTtools:SelectionGridSupport'}));
    [freq, Z] = boundary20_case('C07');
    sel = select_case('C07', struct('extend_on_edge_peak', true));
    first = fit_drt(freq, Z, struct());
    testCase.verifyTrue(sel.extend_on_edge_peak);
    testCase.verifyTrue(sel.grid_extended);
    testCase.verifyEqual(fieldnames(sel.grid_extension).', ...
        {'first_grid', 'first_peaks', 'grid', 'reason', 'lambda_reselected'});
    testCase.verifyEqual(sel.grid_extension.reason, 'both');
    testCase.verifyTrue(sel.grid_extension.lambda_reselected);
    testCase.verifyEqual(sel.grid_extension.first_grid, first.grid_description);
    testCase.verifyEqual(sel.grid_extension.first_peaks, ...
        first.diagnostics.peaks(first.diagnostics.pinned, :));
    testCase.verifyEqual(sel.grid_extension.grid, first.diagnostics.suggested_grid);
    testCase.verifyEqual(sel.fit_options.tau_grid, sel.grid_extension.grid);
    testCase.verifyEqual(sel.fit_options.extend_on_edge_peak, false);
    % the search is the one on the suggested grid passed as tau_grid
    direct = select_case('C07', struct('tau_grid', sel.grid_extension.grid));
    for field = {'rho', 'lambda', 'lambda_reference', 'penalty_type', 'scores'}
        testCase.verifyEqual(sel.(field{1}), direct.(field{1}), field{1});
    end
    fit = fit_drt(freq, Z, sel.fit_options);
    testCase.verifyFalse(fit.grid_extended);
    testCase.verifyEqual(fit.lambda, sel.lambda);
    testCase.verifyEqual(fit.R_inf, 2, 'RelTol', 0.15);
    % the old route, asked for explicitly: lambda from tau = 1/f, reused
    plain = select_case('C07', struct());
    testCase.verifyGreaterThan(plain.rho, sel.rho);
    options = plain.fit_options;
    options.extend_on_edge_peak = true;
    old = fit_drt(freq, Z, options);
    testCase.verifyTrue(old.grid_extended);
    testCase.verifyFalse(old.grid_extension.lambda_reselected);
    testCase.verifyEqual(old.lambda, plain.lambda);
end

function testSpectrumWithoutGridProblemIsUnaffected(testCase)
    % C01: no pinned peak and no flagged check, so the extension changes
    % nothing in the selection.
    plain = testCase.verifyWarningFree(@() select_case('C01', struct()));
    asked = testCase.verifyWarningFree(@() select_case('C01', ...
        struct('extend_on_edge_peak', true)));
    testCase.verifyFalse(asked.grid_extended);
    testCase.verifyEmpty(asked.grid_extension);
    testCase.verifyEqual(asked.rho, plain.rho);
    testCase.verifyEqual(asked.lambda, plain.lambda);
    testCase.verifyEqual(asked.penalty_type, plain.penalty_type);
    testCase.verifyEqual(asked.scores, plain.scores);
    testCase.verifyEqual(asked.grid_diagnostics, plain.grid_diagnostics);
    testCase.verifyEqual(asked.fit_options.extend_on_edge_peak, false);
    testCase.verifyFalse(isfield(asked.fit_options, 'tau_grid'));
end

function testGridDiagnosticsAreThoseOfTheBaseFit(testCase)
    % The diagnostics of a direct fit_drt at fit_opts.lambda, grid check
    % included, on a flagged (C10), a pinned (C05) and a clean case (C01).
    state = warning('off', 'all');
    restore = onCleanup(@() warning(state));
    for id = {'C10', 'C05', 'C01'}
        [freq, Z] = boundary20_case(id{1});
        for fo = {struct(), struct('lambda', 1e-5), struct('grid_check', false)}
            sel = select_case(id{1}, fo{1});
            base = fit_drt(freq, Z, fo{1});
            testCase.verifyEqual(sel.grid_diagnostics, base.diagnostics, id{1});
        end
        % with the extension the diagnostics are those of the requested grid
        sel = select_case(id{1}, struct('extend_on_edge_peak', true));
        testCase.verifyEqual(sel.grid_diagnostics, fit_drt(freq, Z).diagnostics, id{1});
    end
end

function testFlaggedGridWarnsOnce(testCase)
    % One DRTtools:SelectionGridSupport, and no GridSupport or GridEdgePeak
    % of the base fit, for a flagged check (C10) and for a pinned peak with
    % a flagged check (C05). With the extension there is nothing to report.
    import matlab.unittest.constraints.IssuesWarnings
    state = warning;
    restore = onCleanup(@() warning(state));
    warning('on', 'DRTtools:SelectionGridSupport');
    warning('error', 'DRTtools:GridSupport');
    warning('error', 'DRTtools:GridEdgePeak');
    once = IssuesWarnings({'DRTtools:SelectionGridSupport'}, 'RespectingCount', true);
    for id = {'C10', 'C05'}
        testCase.verifyThat(@() select_case(id{1}, struct()), once, id{1});
        % the message names the side and the remedy
        warning('error', 'DRTtools:SelectionGridSupport');
        raised = struct('identifier', '', 'message', '');
        try
            select_case(id{1}, struct());
        catch err
            raised = err;
        end
        warning('on', 'DRTtools:SelectionGridSupport');
        testCase.verifyEqual(raised.identifier, 'DRTtools:SelectionGridSupport', id{1});
        testCase.verifySubstring(raised.message, 'extend_on_edge_peak = true', id{1});
        testCase.verifySubstring(raised.message, 'fast side', id{1});
        lastwarn('');
        select_case(id{1}, struct('extend_on_edge_peak', true));
        [~, last] = lastwarn;
        testCase.verifyNotEqual(last, 'DRTtools:SelectionGridSupport', id{1});
    end
end

function s = merge(s, changes)
    for name = fieldnames(changes).'
        s.(name{1}) = changes.(name{1});
    end
end


function testNumericOptionsOfAnotherClassGiveTheDoubleSelection(testCase)
    [freq, Z, tau] = zarc_fixture();
    fo = struct('tau_grid', tau);
    rho = [0.01 0.1 1];
    pairs = {
        struct('rho_grid', single(rho)), struct('rho_grid', double(single(rho)))
        struct('fold_count', int32(5)), struct('fold_count', 5)
        struct('penalty_orders', int8([1 2])), struct('penalty_orders', [1 2])};
    for k = 1:size(pairs, 1)
        testCase.verifyEqual(select_lambda_cv(freq, Z, fo, pairs{k, 1}), ...
            select_lambda_cv(freq, Z, fo, pairs{k, 2}), sprintf('case %d', k));
    end
end

function testSilencedBaseFitWarningsLeaveLastwarn(testCase)
    % The base fit at lambda = 0 on 81 nodes raises FitNotIdentifiable and
    % NoiseScaleUndefined, silenced; 2.1.5 left them in lastwarn, where the
    % GUI showed them as a warning of the run.
    [freq, Z] = zarc_fixture();
    fit_opts = struct('tau_grid', logspace(-6, 2, 81).', 'lambda', 0, 'grid_check', false);
    lastwarn('before', 'Test:Before');
    testCase.verifyWarningFree(@() select_lambda_cv(freq, Z, fit_opts, ...
        struct('fold_count', 3)));
    [message, id] = lastwarn;
    testCase.verifyEqual({message, id}, {'before', 'Test:Before'});
end
