function tests = test_tau_grid
%TEST_TAU_GRID Kernel table, shape factor epsilon, tau grids and margins.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.golden = fullfile(root, 'tests', 'golden');
    testCase.TestData.data = load(fullfile(testCase.TestData.golden, 'datasets.mat'));
    % display_tau_grid is private to src/.
    testCase.applyFixture(matlab.unittest.fixtures.CurrentFolderFixture( ...
        fullfile(root, 'src', 'private')));
end

%% Kernel table

function testKernelListMatchesReferenceRegistry(testCase)
    % the kernels of the GUI, in GUI order
    expected = {'Gaussian', 'C0 Matern', 'C2 Matern', 'C4 Matern', 'C6 Matern', ...
        'Inverse quadratic', 'Piecewise linear'};
    testCase.verifyEqual({drt_kernels().name}, expected);
end

function testKernelShapeAndWidth(testCase)
    for k = drt_kernels().'
        testCase.verifyEqual(k.phi(0), 1, k.name);
        testCase.verifyEqual(k.phi([-1, 1]*k.fwhm/2), [0.5, 0.5], 'AbsTol', 1e-12, k.name);
        if isfinite(k.tail_bound)
            testCase.verifyLessThan(k.phi(k.tail_bound), 1e-19, k.name);
        end
    end
    closed = struct('Gaussian', 2*sqrt(log(2)), 'C0_Matern', 2*log(2), ...
        'Inverse_quadratic', 2, 'Piecewise_linear', 1);
    for name = fieldnames(closed).'
        k = drt_kernels(strrep(name{1}, '_', ' '));
        testCase.verifyEqual(k.fwhm, closed.(name{1}), 'RelTol', 1e-12, name{1});
    end
end

function testDivergentKernelsAreRemoved(testCase)
    for name = {'Inverse quadric', 'Cauchy'}
        testCase.verifyError(@() drt_kernels(name{1}), 'DRTtools:UnexpectedRBF');
        testCase.verifyError(@() compute_epsilon(logspace(-4, 2, 7), 0.5, name{1}, ...
            'FWHM Coefficient'), 'DRTtools:UnexpectedRBF');
    end
    testCase.verifyEqual(drt_kernels('C0 Matern').orders, [0, 1]);
end

%% compute_epsilon

function testGaussianFwhmCoefficient(testCase)
    tau_basis = logspace(-4, 2, 37).';
    expected = 0.65*2*sqrt(log(2))/mean(diff(log(tau_basis)));
    testCase.verifyEqual(compute_epsilon(tau_basis, 0.65, 'Gaussian', 'FWHM Coefficient'), ...
        expected, 'RelTol', 1e-12);
end

function testC0MaternFwhmCoefficient(testCase)
    tau_basis = logspace(-4, 2, 37).';
    expected = 0.65*2*log(2)/mean(diff(log(tau_basis)));
    testCase.verifyEqual(compute_epsilon(tau_basis, 0.65, 'C0 Matern', 'FWHM Coefficient'), ...
        expected, 'RelTol', 1e-12);
end

function testShapeFactorIsUnchanged(testCase)
    testCase.verifyEqual(compute_epsilon(logspace(-4, 2, 37).', 1.2345, 'Gaussian', ...
        'Shape Factor'), 1.2345);
end

function testAscendingAndDescendingSpacingAgree(testCase)
    tau_descending = logspace(2, -4, 29).';
    descending = compute_epsilon(tau_descending, 0.5, 'Gaussian', 'FWHM Coefficient');
    ascending = compute_epsilon(flipud(tau_descending), 0.5, 'Gaussian', 'FWHM Coefficient');
    testCase.verifyEqual(ascending, descending, 'RelTol', 1e-14);
    testCase.verifyGreaterThan(ascending, 0);
end

function testPiecewiseLinearNominalEpsilonIsPositive(testCase)
    actual = compute_epsilon(logspace(-4, 2, 19).', 0.5, 'Piecewise linear', 'FWHM Coefficient');
    testCase.verifyTrue(isfinite(actual));
    testCase.verifyGreaterThan(actual, 0);
end

function testFwhmRejectsZeroLogIntervals(testCase)
    testCase.verifyError(@() compute_epsilon([100; 10; 10; 1], 0.5, 'Gaussian', ...
        'FWHM Coefficient'), 'DRTtools:InvalidEpsilonGrid');
end

function testNonuniformGridUsesMeanLogSpacing(testCase)
    log_tau = [-4; -3.6; -2.1; -1.8; 0.4; 1.2];
    expected = 0.7*2*sqrt(log(2))/mean(diff(log_tau));
    testCase.verifyEqual(compute_epsilon(exp(log_tau), 0.7, 'Gaussian', 'FWHM Coefficient'), ...
        expected, 'RelTol', 8*eps);
end

function testEpsilonDoesNotDependOnFrequencies(testCase)
    % epsilon comes from the basis spacing, not the frequency spacing: on a
    % custom grid only the basis spacing may enter.
    tau = make_tau_grid([], struct('mode', 'custom_range', 'tau_min_s', 1e-6, ...
        'tau_max_s', 1e2, 'points_per_decade', 4));
    testCase.verifyEqual(compute_epsilon(tau, 0.5, 'Gaussian', 'FWHM Coefficient'), ...
        0.5*2*sqrt(log(2))/(log(10)/4), 'RelTol', 1e-12);
end

function testFwhmDecades(testCase)
    tau = logspace(-4, 2, 61).';   % 0.1 decade spacing
    for k = drt_kernels().'
        [~, fwhm] = compute_epsilon(tau, 0.5, k.name, 'FWHM Coefficient');
        if strcmp(k.name, 'Piecewise linear')
            testCase.verifyEqual(fwhm, 0.1, 'RelTol', 1e-12, k.name);   % hat width
        else
            testCase.verifyEqual(fwhm, 0.2, 'RelTol', 1e-12, k.name);   % spacing/coeff
        end
    end
    [epsilon, fwhm] = compute_epsilon(tau, 3, 'Gaussian', 'Shape Factor');
    testCase.verifyEqual(fwhm, 2*sqrt(log(2))/(epsilon*log(10)), 'RelTol', 1e-12);
end

function testEpsilonMatchesReferenceGoldens(testCase)
    for name = {'quickstart', 'lib', 'zarc', 'zarc_noisy', 'rc_pinned'}
        cases = load(fullfile(testCase.TestData.golden, ['fit_drt_' name{1} '.mat'])).cases;
        for c = reshape(cases(strcmp({cases.grid}, 'extended_window')), 1, [])
            % Same FWHM roots and spacing formula as the goldens: bit-identical.
            testCase.verifyEqual(compute_epsilon(c.tau_basis, 0.5, c.rbf_type, ...
                'FWHM Coefficient'), c.epsilon, [name{1} ' ' c.rbf_type]);
        end
    end
end

%% make_tau_grid

function testLegacyAndCharacteristicGridsMatchReference(testCase)
    data = testCase.TestData.data;
    for name = fieldnames(data).'
        ds = data.(name{1});
        testCase.verifyEqual(make_tau_grid(ds.freq, 'reciprocal_frequency'), ...
            ds.tau_reciprocal_frequency, name{1});
        testCase.verifyEqual(make_tau_grid(ds.freq, struct()), ...
            ds.tau_reciprocal_frequency, name{1});
        % the stored extended-window grid continues 1/(2*pi*f) by one decade;
        % its interior is the characteristic-time grid.
        tau = make_tau_grid(ds.freq, 'characteristic_time');
        index = find(ds.tau_extended_window == tau(1));
        testCase.verifyEqual(ds.tau_extended_window(index:index+numel(tau)-1), tau, name{1});
    end
end

function testMarginsForEachPolicy(testCase)
    f = logspace(5, -2, 71).';   % 10 points per decade
    window = log10(1./(2*pi*[1e5, 1e-2]));
    [~, d] = make_tau_grid(f, 'reciprocal_frequency');
    testCase.verifyEqual([d.fast_margin_decades, d.slow_margin_decades], ...
        [-1, 1]*log10(2*pi), 'AbsTol', 1e-12);
    testCase.verifyEqual(d.policy, 'reciprocal_frequency');
    [~, d] = make_tau_grid(f, 'characteristic_time');
    testCase.verifyEqual([d.fast_margin_decades, d.slow_margin_decades], [0, 0], 'AbsTol', 1e-12);
    testCase.verifyEqual(d.fwhm_decades, 0.2, 'RelTol', 1e-12);
    testCase.verifyEqual(d.points_per_decade, 10, 'RelTol', 1e-12);
    [tau, d] = make_tau_grid(f, struct('mode', 'custom_range', 'tau_min_s', 1e-8, ...
        'tau_max_s', 1e3, 'points_per_decade', 8));
    testCase.verifyEqual(numel(tau), 89);
    testCase.verifyEqual(tau([1, end]).', [1e-8, 1e3]);
    testCase.verifyEqual([d.fast_margin_decades, d.slow_margin_decades], ...
        [window(1) + 8, 3 - window(2)], 'AbsTol', 1e-12);
    [~, d] = make_tau_grid([], struct('mode', 'custom_range', 'tau_min_s', 1e-8, ...
        'tau_max_s', 1e3, 'points_per_decade', 8));
    testCase.verifyTrue(isnan(d.fast_margin_decades) && isnan(d.slow_margin_decades));
end

function testInvalidPolicies(testCase)
    f = logspace(5, -2, 71).';
    testCase.verifyError(@() make_tau_grid(f, struct('mode', 'characteristic_time', 'margin', 1)), ...
        'DRTtools:UnknownOption');
    % 'extended_window' is not a policy; a custom range gives an extended grid
    testCase.verifyError(@() make_tau_grid(f, 'extended_window'), 'DRTtools:InvalidTauGridPolicy');
    testCase.verifyError(@() make_tau_grid(f, 'log_uniform'), 'DRTtools:InvalidTauGridPolicy');
    testCase.verifyError(@() make_tau_grid(f, struct('mode', 'custom_range', 'tau_min_s', 1)), ...
        'DRTtools:InvalidTauGridPolicy');
    testCase.verifyError(@() make_tau_grid(f, struct('extension_decades', 1)), ...
        'DRTtools:UnknownOption');
    testCase.verifyError(@() make_tau_grid([], 'characteristic_time'), ...
        'DRTtools:InvalidTauGridPolicy');
end

function testCustomRangeInfiniteTauMaxNamesField(testCase)
    f = logspace(5, -2, 71).';
    policy = struct('mode', 'custom_range', 'tau_min_s', 1e-4, 'tau_max_s', Inf, ...
        'points_per_decade', 10);
    testCase.verifyError(@() make_tau_grid(f, policy), 'DRTtools:InvalidTauGridPolicy');
    testCase.verifySubstring(caught(@() make_tau_grid(f, policy)).message, 'tau_max_s');
end

function testCustomRangeVectorTauMinNamesField(testCase)
    f = logspace(5, -2, 71).';
    policy = struct('mode', 'custom_range', 'tau_min_s', [1e-4 1e-3], 'tau_max_s', 1, ...
        'points_per_decade', 10);
    testCase.verifyError(@() make_tau_grid(f, policy), 'DRTtools:InvalidTauGridPolicy');
    testCase.verifySubstring(caught(@() make_tau_grid(f, policy)).message, 'tau_min_s');
end

function err = caught(fn)
    err = MException('DRTtools:None', 'no error');
    try
        fn();
    catch err
    end
end

%% Private helpers

function testDisplayGridSpansBasisRange(testCase)
    f = testCase.TestData.data.lib.freq;
    tau = make_tau_grid(f, 'reciprocal_frequency');
    epsilon = compute_epsilon(tau, 0.5, 'Gaussian', 'FWHM Coefficient');
    fine = display_tau_grid(tau, epsilon, 'Gaussian');
    testCase.verifyEqual(log(fine([1, end])).', log(tau([1, end])).' + [-3, 3]/epsilon, ...
        'AbsTol', 1e-9);
    h = diff(log(fine));
    target = mean(diff(log(tau)))/10;
    testCase.verifyLessThanOrEqual(max(h), target*(1 + 1e-9));
    testCase.verifyGreaterThan(min(h), 0.9*target);
end

function testDisplayGridResolvesKernelTails(testCase)
    % The outermost basis functions must have decayed to exp(-9) (1e-2 for
    % the algebraic inverse quadratic) at the ends of the display grid.
    tau = logspace(-4, 2, 61).';
    floors = struct('C0_Matern', exp(-9), 'C2_Matern', exp(-9), 'C4_Matern', exp(-9), ...
        'C6_Matern', exp(-9), 'Inverse_quadratic', 1e-2);
    for name = fieldnames(floors).'
        rbf_type = strrep(name{1}, '_', ' ');
        k = drt_kernels(rbf_type);
        epsilon = compute_epsilon(tau, 0.5, rbf_type, 'FWHM Coefficient');
        fine = display_tau_grid(tau, epsilon, rbf_type);
        pad = epsilon*[log(tau(1)/fine(1)), log(fine(end)/tau(end))];
        testCase.assertLessThanOrEqual(pad/epsilon, 3*log(10)*(1 + 1e-12), rbf_type);
        testCase.verifyLessThanOrEqual(k.phi(pad), floors.(name{1}) + 1e-12, rbf_type);
        % and no wider than needed
        testCase.verifyGreaterThan(k.phi(0.99*pad), floors.(name{1}), rbf_type);
    end
end

function testDisplayGridPaddingIsCapped(testCase)
    tau = logspace(-4, 2, 61).';
    for k = drt_kernels().'
        fine = display_tau_grid(tau, 1e-2, k.name);
        testCase.verifyEqual([log10(tau(1)/fine(1)), log10(fine(end)/tau(end))], [3, 3], ...
            'AbsTol', 1e-9, k.name);
    end
end


function testCustomRangeNeedsOnePointPerDecade(testCase)
    % fewer than 1 point per decade (0.5 would give 5 nodes on 8 decades,
    % 0.01 only 2) is refused, as in pyDRTtools
    f = logspace(4, 0, 17).';
    for ppd = [0.5, 0.01]
        policy = struct('mode', 'custom_range', 'tau_min_s', 1e-6, 'tau_max_s', 1e2, ...
            'points_per_decade', ppd);
        testCase.verifyError(@() make_tau_grid(f, policy), 'DRTtools:InvalidTauGridPolicy');
        testCase.verifyEqual(caught(@() make_tau_grid(f, policy)).message, ...
            sprintf('custom_range needs at least 1 point per decade; got %g.', ppd));
    end
    for ppd = [1, 2.5]
        policy = struct('mode', 'custom_range', 'tau_min_s', 1e-6, 'tau_max_s', 1e2, ...
            'points_per_decade', ppd);
        testCase.verifyNumElements(make_tau_grid(f, policy), round(8*ppd) + 1);
    end
end

function testCustomRangeHasAtMost2000Nodes(testCase)
    % 1000 per decade would give 8001 nodes on 8 decades and 600001 on 600
    % decades; the count is checked before the grid is allocated
    f = logspace(4, 0, 17).';
    for entry = {1e-6, 1e2, 8001; 1e-300, 1e300, 600001}'
        policy = struct('mode', 'custom_range', 'tau_min_s', entry{1}, ...
            'tau_max_s', entry{2}, 'points_per_decade', 1000);
        testCase.verifyError(@() make_tau_grid(f, policy), 'DRTtools:InvalidTauGridPolicy');
        testCase.verifyEqual(caught(@() make_tau_grid(f, policy)).message, sprintf( ...
            ['custom_range would have %d nodes; at most 2000 are allowed. Narrow the ' ...
            'range or lower the points per decade.'], entry{3}));
    end
    policy = struct('mode', 'custom_range', 'tau_min_s', 1e-7, 'tau_max_s', 1e3, ...
        'points_per_decade', 199);
    testCase.verifyNumElements(make_tau_grid(f, policy), 1991);
    % an explicit grid is not limited
    tau = logspace(-7, 3, 2501).';
    testCase.verifyEqual(resolve_tau_grid(f, struct('tau_grid', tau)), tau);
end

%% tau_extension: node-preserving extension

function f = nonuniform_frequencies()
% 40 frequencies from 1e-2 to 1e5 Hz with uneven log spacing.
    f = flipud(10.^(linspace(-2, 5, 40).' + 0.08*sin((1:40).')));
end

function testExtensionKeepsEveryNode(testCase)
    for f = {logspace(5, -2, 71).', nonuniform_frequencies()}
        for mode = {'reciprocal_frequency', 'characteristic_time'}
            tau = make_tau_grid(f{1}, mode{1});
            [extended, d] = make_tau_grid(f{1}, struct('mode', mode{1}, ...
                'tau_extension', [1.5, 0.7]));
            testCase.verifyTrue(all(ismember(tau, extended)), mode{1});
            n = d.extension_nodes;
            testCase.verifyEqual(extended(n(1)+1:n(1)+numel(tau)), tau, mode{1});
            testCase.verifyNumElements(extended, numel(tau) + sum(n), mode{1});
            testCase.verifyTrue(all(diff(extended) > 0), mode{1});
            step = mean(diff(log(tau)));
            testCase.verifyEqual(n, round([1.5, 0.7]*log(10)/step), mode{1});
        end
    end
end

function testExtensionKeepsEpsilon(testCase)
    for f = {logspace(5, -2, 71).', nonuniform_frequencies()}
        for rbf = {'Gaussian', 'C2 Matern'}
            policy = struct('mode', 'reciprocal_frequency', 'rbf_type', rbf{1});
            [tau, d] = make_tau_grid(f{1}, policy);
            policy.tau_extension = [1.5, 1];
            [extended, d_ext] = make_tau_grid(f{1}, policy);
            testCase.verifyEqual(compute_epsilon(extended, 0.5, rbf{1}, 'FWHM Coefficient'), ...
                compute_epsilon(tau, 0.5, rbf{1}, 'FWHM Coefficient'), 'RelTol', 1e-12, rbf{1});
            testCase.verifyEqual(d_ext.fwhm_decades, d.fwhm_decades, 'RelTol', 1e-12, rbf{1});
        end
    end
    % and so does the fit
    [freq, Z] = make_zarc_data(4);
    fit = fit_drt(freq, Z, struct());
    fit_ext = fit_drt(freq, Z, struct('tau_grid', struct('mode', 'reciprocal_frequency', ...
        'tau_extension', 1)));
    testCase.verifyEqual(fit_ext.epsilon, fit.epsilon, 'RelTol', 1e-12);
    testCase.verifyGreaterThan(numel(fit_ext.tau_basis), numel(fit.tau_basis));
end

function testExtensionScalarAndPairForms(testCase)
    f = logspace(5, -2, 71).';   % 10 points per decade
    tau = make_tau_grid(f, 'reciprocal_frequency');
    [both, d_both] = make_tau_grid(f, struct('tau_extension', 1));
    [pair, d_pair] = make_tau_grid(f, struct('tau_extension', [1, 1]));
    testCase.verifyEqual({both, d_both}, {pair, d_pair});
    testCase.verifyEqual(d_both.tau_extension, [1, 1]);
    testCase.verifyEqual(d_both.extension_nodes, [10, 10]);
    testCase.verifyEqual(d_both.N_taus, numel(tau) + 20);
    testCase.verifyEqual([d_both.tau_min_s, d_both.tau_max_s], [both(1), both(end)]);
    testCase.verifyEqual(log10([d_both.tau_min_s, d_both.tau_max_s]), [-6, 3], 'AbsTol', 1e-12);
    testCase.verifyEqual([d_both.fast_margin_decades, d_both.slow_margin_decades], ...
        [1, 1] + [-1, 1]*log10(2*pi), 'AbsTol', 1e-12);
    testCase.verifyEqual(d_both.points_per_decade, 10, 'RelTol', 1e-12);
    testCase.verifyEqual(d_both.policy, 'reciprocal_frequency');
    % zero on one side: that end stays where it is
    [slow, d_slow] = make_tau_grid(f, struct('mode', 'characteristic_time', ...
        'tau_extension', [0, 2]));
    tau_char = make_tau_grid(f, 'characteristic_time');
    testCase.verifyEqual(d_slow.extension_nodes, [0, 20]);
    testCase.verifyEqual(slow(1:numel(tau_char)), tau_char);
    testCase.verifyEqual([d_slow.fast_margin_decades, d_slow.slow_margin_decades], ...
        [0, 2], 'AbsTol', 1e-12);
    [fast, d_fast] = make_tau_grid(f, struct('tau_extension', single([0.5, 0])));
    testCase.verifyEqual(d_fast.tau_extension, [0.5, 0]);
    testCase.verifyEqual(d_fast.extension_nodes, [5, 0]);
    testCase.verifyEqual(fast(end-numel(tau)+1:end), tau);
end

function testExtensionValidation(testCase)
    f = logspace(5, -2, 71).';
    for value = {-1, NaN, Inf, [1, 2, 3], [], [1; 6], 5.5, '1.5', true, 1i}
        testCase.verifyError(@() make_tau_grid(f, struct('tau_extension', value{1})), ...
            'DRTtools:InvalidTauGridPolicy', value_text(value{1}));
    end
    testCase.verifySubstring(caught(@() make_tau_grid(f, ...
        struct('tau_extension', 15))).message, 'tau_extension');
    % the upper limit itself is allowed
    [~, d] = make_tau_grid(f, struct('tau_extension', [5, 0]));
    testCase.verifyEqual(d.extension_nodes, [50, 0]);
    % a custom range is explicit: only zero is accepted
    custom = struct('mode', 'custom_range', 'tau_min_s', 1e-8, 'tau_max_s', 1e3, ...
        'points_per_decade', 8);
    for value = {1, [0, 0.5]}
        custom.tau_extension = value{1};
        testCase.verifyError(@() make_tau_grid(f, custom), 'DRTtools:InvalidTauGridPolicy');
    end
    testCase.verifySubstring(caught(@() make_tau_grid(f, custom)).message, 'custom_range');
    custom.tau_extension = [0, 0];
    [tau, d] = make_tau_grid(f, custom);
    testCase.verifyNumElements(tau, 89);
    testCase.verifyEqual(d.extension_nodes, [0, 0]);
    % through fit_drt
    [freq, Z] = make_zarc_data(4);
    testCase.verifyError(@() fit_drt(freq, Z, struct('tau_grid', ...
        struct('mode', 'reciprocal_frequency', 'tau_extension', -1))), ...
        'DRTtools:InvalidTauGridPolicy');
end

function testNoExtensionIsThePlainGrid(testCase)
    % Without an extension the description has these fields, in this order,
    % then tau_extension and extension_nodes.
    baseFields = {'policy', 'tau_min_s', 'tau_max_s', 'N_taus', 'points_per_decade', ...
        'measurement_tau_min_s', 'measurement_tau_max_s', 'fast_margin_decades', ...
        'slow_margin_decades', 'fwhm_decades'};
    data = testCase.TestData.data;
    for name = fieldnames(data).'
        f = data.(name{1}).freq;
        for mode = {'reciprocal_frequency', 'characteristic_time'}
            [tau, d] = make_tau_grid(f, mode{1});
            testCase.verifyEqual(fieldnames(d).', [baseFields, {'tau_extension', 'extension_nodes'}]);
            testCase.verifyEqual([d.tau_extension, d.extension_nodes], [0, 0, 0, 0]);
            % the formulas of the description
            window = [1/((2*pi)*max(f)), 1/((2*pi)*min(f))];
            [~, fwhm] = compute_epsilon(tau, 0.5, 'Gaussian', 'FWHM Coefficient');
            expected = struct('policy', mode{1}, 'tau_min_s', tau(1), 'tau_max_s', tau(end), ...
                'N_taus', numel(tau), ...
                'points_per_decade', (numel(tau)-1)/log10(tau(end)/tau(1)), ...
                'measurement_tau_min_s', window(1), 'measurement_tau_max_s', window(2), ...
                'fast_margin_decades', log10(window(1)) - log10(tau(1)), ...
                'slow_margin_decades', log10(tau(end)) - log10(window(2)), ...
                'fwhm_decades', fwhm);
            testCase.verifyEqual(rmfield(d, {'tau_extension', 'extension_nodes'}), expected, ...
                [name{1} ' ' mode{1}]);
            for zero = {0, [0, 0], int8(0)}
                [tau0, d0] = make_tau_grid(f, struct('mode', mode{1}, 'tau_extension', zero{1}));
                testCase.verifyEqual({tau0, d0}, {tau, d}, [name{1} ' ' mode{1}]);
            end
        end
        testCase.verifyEqual(make_tau_grid(f, 'reciprocal_frequency'), ...
            data.(name{1}).tau_reciprocal_frequency, name{1});
    end
    % a fit with tau_extension = 0 is the default fit
    [freq, Z] = make_zarc_data(4);
    fit = fit_drt(freq, Z, struct());
    fit0 = fit_drt(freq, Z, struct('tau_grid', struct('mode', 'reciprocal_frequency', ...
        'tau_extension', 0)));
    for field = {'tau_basis', 'x', 'gamma_fine', 'Z_fit', 'R_inf', 'L', 'lambda', 'sigma_noise'}
        testCase.verifyEqual(fit0.(field{1}), fit.(field{1}), field{1});
    end
end

%% Numeric arguments of another class and wrong types

function testEpsilonAndGridOfAnotherClassAreDouble(testCase)
    tau = logspace(-6, 2, 17).';
    [epsilon, fwhm] = compute_epsilon(single(tau), single(0.5), 'Gaussian', 'FWHM Coefficient');
    [epsilon_ref, fwhm_ref] = compute_epsilon(double(single(tau)), double(single(0.5)), ...
        'Gaussian', 'FWHM Coefficient');
    testCase.verifyEqual({epsilon, fwhm}, {epsilon_ref, fwhm_ref});
    policy = struct('mode', 'custom_range', 'tau_min_s', single(1e-6), ...
        'tau_max_s', int32(10), 'points_per_decade', uint8(10));
    reference = struct('mode', 'custom_range', 'tau_min_s', double(single(1e-6)), ...
        'tau_max_s', 10, 'points_per_decade', 10);
    f = logspace(5, -2, 71).';
    [grid, description] = make_tau_grid(f, policy);
    [grid_ref, description_ref] = make_tau_grid(f, reference);
    testCase.verifyEqual({grid, description}, {grid_ref, description_ref});
end

function testShapeControlRbfTypeAndPolicyMustBeText(testCase)
    tau = logspace(-6, 2, 17).';
    f = logspace(5, -2, 71).';
    testCase.verifyError(@() compute_epsilon(tau, 0.5, 'Gaussian', []), ...
        'DRTtools:UnexpectedShapeControl');
    testCase.verifyError(@() compute_epsilon(tau, 0.5, 'Gaussian', 1), ...
        'DRTtools:UnexpectedShapeControl');
    testCase.verifyError(@() compute_epsilon(tau, 0.5i, 'Gaussian', 'Shape Factor'), ...
        'DRTtools:InvalidEpsilon');
    testCase.verifyError(@() drt_kernels(1), 'DRTtools:UnexpectedRBF');
    testCase.verifyError(@() drt_kernels({'Gaussian'}), 'DRTtools:UnexpectedRBF');
    testCase.verifyError(@() make_tau_grid(f, struct('mode', true)), ...
        'DRTtools:InvalidTauGridPolicy');
    [freq, Z] = make_zarc_data(4);
    testCase.verifyError(@() fit_drt(freq, Z, struct('tau_grid', true)), ...
        'DRTtools:InvalidTauGridPolicy');
    testCase.verifyError(@() fit_drt(freq, Z, struct('tau_grid', {{'1/f'}})), ...
        'DRTtools:InvalidTauGridPolicy');
end

function testExtendedGridStaysWithin2000Nodes(testCase)
    % The density is capped after the range is rounded to 4 digits: for this
    % narrow explicit grid (fast end pinned) the suggested custom_range stays
    % within 2000 nodes and MAKE_TAU_GRID accepts it.
    freq = logspace(0, 0.3, 31).';
    tau = logspace(log10(0.013154), log10(0.013495), 24).';
    policy = extended_tau_grid(freq, tau, -1);
    testCase.verifyEqual([policy.tau_min_s, policy.tau_max_s], [0.001315, 0.0135]);
    [grid, description] = testCase.verifyWarningFree(@() make_tau_grid(freq, policy));
    testCase.verifyLessThanOrEqual(numel(grid), 2000);
    testCase.verifyEqual(description.N_taus, numel(grid));
    % a range that rounds without crossing the limit keeps its density
    wide = extended_tau_grid(freq, logspace(-3, 1, 81).', 1);
    testCase.verifyEqual([wide.tau_min_s, wide.tau_max_s, wide.points_per_decade], ...
        [0.001, 100, 20]);
end
