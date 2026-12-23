function tests = test_grid_limits
%TEST_GRID_LIMITS Generated basis sizes and display of narrow basis functions.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.applyFixture(matlab.unittest.fixtures.CurrentFolderFixture( ...
        fullfile(root, 'src', 'private')));
end

function testGeneratedBasisLimitIncludesBothExtensions(testCase)
    % 1000 nodes per decade. Count both ends before allocating either one.
    freq = logspace(3, 2, 1001).';
    for mode = {'reciprocal_frequency', 'characteristic_time'}
        policy = struct('mode', mode{1}, 'tau_extension', [0.5, 0.499]);
        [tau, desc] = make_tau_grid(freq, policy);
        testCase.verifyNumElements(tau, 2000);
        testCase.verifyEqual(desc.extension_nodes, [500, 499]);
        testCase.verifyEqual(tau(501:1501), make_tau_grid(freq, mode{1}));
        policy.tau_extension = [0.5, 0.5];
        testCase.verifyError(@() make_tau_grid(freq, policy), ...
            'DRTtools:InvalidTauGridPolicy');
        testCase.verifyError(@() make_tau_grid(logspace(3, 2, 2001), mode{1}), ...
            'DRTtools:InvalidTauGridPolicy');
    end
end

function testNarrowBandRefusesLargeExtension(testCase)
    f = 100 + 0.001*(9:-1:0).';
    grid = struct('mode', 'characteristic_time', 'tau_extension', [0, 0.8]);
    testCase.verifyError(@() make_tau_grid(f, grid), ...
        'DRTtools:InvalidTauGridPolicy');
end

function testOversizedAdvisoryRefitKeepsTheOriginalFit(testCase)
    f = logspace(2.1, 2, 51).';
    Z = 1 + 5./(1 + 2i*pi*f*0.001);
    fit = fit_drt(f, Z, struct('grid_check', false, 'rbf_type', 'Piecewise linear'));
    c = check_tau_grid(fit, struct('tau_extension', [5, 0], 'return_fit', true));
    testCase.verifyTrue(c.needed && c.failed && ~c.flagged);
    testCase.verifySubstring(c.failure, '2000');
    testCase.verifyEqual(c.extension_nodes, [2500, 0]);
    testCase.verifyEmpty(c.tau_basis);
    testCase.verifyEmpty(c.fit);
    testCase.verifyTrue(isfinite(c.rss(1)) && isnan(c.rss(2)));
end

function testNarrowHatAndEndKnotsAreRepresented(testCase)
    % The normalized hat has a 1000-ohm apex and a one-ohm integral.
    tau = exp([-9; -6; -4.001; -4; -3.999; -2; 2]);
    x = zeros(7, 2);
    x(4, 1) = 1000;
    x([1, end], 2) = [1; 2];
    for name = {'Piecewise linear', 'PWL'}
        epsilon = compute_epsilon(tau, 0.5, name{1}, 'FWHM Coefficient');
        fine = display_tau_grid(flipud(tau), epsilon, name{1});
        y = map_array_to_gamma(fine, tau, x, epsilon, name{1});
        testCase.verifyTrue(all(diff(log(fine)) > 0));
        testCase.verifyTrue(all(ismember(tau, fine)));
        testCase.verifyEqual(max(y(:, 1)), 1000, 'AbsTol', 1e-9);
        testCase.verifyEqual(trapz(log(fine), y), [1, 5.5], 'AbsTol', 1e-10);
    end
end

function testNarrowGaussianAreaAndSpacing(testCase)
    tau = exp(linspace(-9, 2, 15).');
    for coeff = [0.5, 20, 50, 100]
        epsilon = compute_epsilon(tau, coeff, 'Gaussian', 'FWHM Coefficient');
        fine = display_tau_grid(tau, epsilon, 'Gaussian');
        if coeff == 0.5
            % The default Gaussian output grid remains identical.
            u = log(tau);
            step = (u(end) - u(1))/(numel(u) - 1)/10;
            range = [u(1) - 3/epsilon, u(end) + 3/epsilon];
            expected = exp(linspace(range(1), range(2), ceil(diff(range)/step) + 1)).';
            testCase.verifyEqual(fine, expected);
        end
        testCase.verifyLessThanOrEqual(max(diff(log(fine))), ...
            2*sqrt(log(2))/epsilon/5*(1 + 1e-9));
        x = zeros(size(tau));
        x(5) = epsilon/sqrt(pi);
        y = map_array_to_gamma(fine, tau, x, epsilon, 'Gaussian');
        testCase.verifyEqual(trapz(log(fine), y), 1, 'AbsTol', 1e-9);
        testCase.verifyGreaterThan(max(y)/x(5), 0.97);
    end
end

function testDisplayLimitWarnsForExtremeWidths(testCase)
    fine = testCase.verifyWarning(@() display_tau_grid([1; 2], 1e8, 'Gaussian'), ...
        'DRTtools:DisplayGridCapped');
    testCase.verifyNumElements(fine, 100000);
end

function testCuspHeightAndArea(testCase)
    tau = exp(linspace(-9, 2, 15).');
    x = zeros(size(tau));
    x(8) = 1;
    for k = [20, 50, 100]
        e = compute_epsilon(tau, k, 'C0 Matern', 'FWHM Coefficient');
        fine = display_tau_grid(tau, e, 'C0 Matern');
        y = map_array_to_gamma(fine, tau, x, e, 'C0 Matern');
        testCase.verifyTrue(all(diff(log(fine)) > 0));
        testCase.verifyTrue(all(ismember(tau, fine)));
        testCase.verifyEqual(max(y), 1, 'AbsTol', 1e-12);
        testCase.verifyEqual(trapz(log(fine), y)*e/2, 1, 'AbsTol', 0.002);
    end
end

function testCappedCuspHeightAndArea(testCase)
    for n = [201, 501, 1001, 1999, 2000]
        tau = exp(linspace(-9, 2, n).');
        e = compute_epsilon(tau, 100, 'C0 Matern', 'FWHM Coefficient');
        fine = testCase.verifyWarning(@() display_tau_grid(tau, e, 'C0 Matern'), ...
            'DRTtools:DisplayGridCapped');
        testCase.verifyLessThanOrEqual(numel(fine), 75*n + 2);
        testCase.verifyTrue(all(diff(log(fine)) > 0));
        testCase.verifyTrue(all(ismember(tau, fine)));
        % Evaluate the three nonzero basis functions independently. A full
        % dense map of all the zero coefficients would dominate this test.
        centres = tau([1, ceil(n/2), end]);
        y = map_array_to_gamma(fine, centres, eye(3), e, 'C0 Matern');
        testCase.verifyEqual(max(y), ones(1, 3), 'AbsTol', 1e-10);
        testCase.verifyEqual(trapz(log(fine), y)*e/2, ones(1, 3), 'AbsTol', 0.002);
    end
end

function testCappedCuspsOnUnevenGrid(testCase)
    % Both overlapping flanks and very wide gaps. The long gaps must
    % start where the exponential is negligible, well past exp(-9).
    tau = exp([-9; -5; -4.000001; -4; -3.999999; -1; 2]);
    e = 1e6;
    fine = testCase.verifyWarning(@() display_tau_grid(flipud(tau), e, 'C0 Matern'), ...
        'DRTtools:DisplayGridCapped');
    testCase.verifyTrue(all(diff(log(fine)) > 0));
    testCase.verifyTrue(all(ismember(tau, fine)));
    testCase.verifyEqual(log(fine([1, end])), log(tau([1, end])) + [-9; 9]/e, ...
        'AbsTol', 1e-12);
    y = map_array_to_gamma(fine, tau, eye(numel(tau)), e, 'C0 Matern');
    testCase.verifyEqual(max(y), ones(1, numel(tau)), 'AbsTol', 1e-8);
    testCase.verifyEqual(trapz(log(fine), y)*e/2, ones(1, numel(tau)), 'AbsTol', 0.002);
end

function testCappedCuspBudgetForExplicitGrids(testCase)
    % Explicit tau_grid vectors can exceed the generated grid limit.
    for n = [5000, 30000]
        tau = exp(linspace(-9, 2, n).');
        fine = testCase.verifyWarning(@() display_tau_grid(tau, 1e6, 'C0 Matern'), ...
            'DRTtools:DisplayGridCapped');
        testCase.verifyLessThanOrEqual(numel(fine), n + 148002);
        testCase.verifyTrue(all(diff(log(fine)) > 0));
        testCase.verifyTrue(all(ismember(tau, fine)));
    end
end

function testFineLogTimesRemainDistinctAtMachineResolution(testCase)
    f = 1e8 + 1.2e-4*(9:-1:0).';
    tau = sort(1./f);
    e = compute_epsilon(tau, 100, 'Gaussian', 'FWHM Coefficient');
    fine = display_tau_grid(tau, e, 'Gaussian');
    testCase.verifyTrue(all(diff(log(fine)) > 0));
    testCase.verifyEqual(interp1(log(fine), ones(size(fine)), log(tau)), ones(size(tau)));
end

function testBlockMappingPreservesAllRowsAndColumns(testCase)
    % More than four million entries in the basis matrix. A final row
    % alone at the end of the second block checks the tail indexing.
    tau = logspace(-6, 2, 100).';
    fine = logspace(-7, 3, 40001).';
    x = zeros(100, 2);
    x(3, 1) = 1;
    x(99, 2) = 2;
    actual = map_array_to_gamma(fine, tau, x, 0.5, 'Gaussian');
    expected = exp(-(0.5*(log(fine) - log(tau([3, 99])).')).^2).*[1, 2];
    testCase.verifyEqual(actual, expected, 'AbsTol', 2e-14);
end
