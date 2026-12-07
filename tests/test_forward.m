function tests = test_forward
%TEST_FORWARD Forward matrices: RBF quadrature, PWL hat integrals, goldens.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.golden = fullfile(root, 'tests', 'golden');
    testCase.TestData.data = load(fullfile(testCase.TestData.golden, 'datasets.mat'));
end

%% Reconstruction of an analytic ZARC (ported from test_assemble_A)

function testGaussianReproducesZarc(testCase)
    verifyZarcReconstruction(testCase, 'Gaussian');
end

function testPiecewiseLinearReproducesZarc(testCase)
    verifyZarcReconstruction(testCase, 'Piecewise linear');
end

%% RBF quadrature against adaptive integration

function testQuadratureMatchesAdaptiveOnLibGrid(testCase)
    verifyQuadrature(testCase, testCase.TestData.data.lib.freq);
end

function testQuadratureMatchesAdaptiveOnLogspaceGrid(testCase)
    verifyQuadrature(testCase, logspace(4, -2, 11).');
end

function testQuadratureMatchesAdaptiveOnJitteredGrid(testCase)
    clean = logspace(4, -2, 11).';
    verifyQuadrature(testCase, clean.*(1 + 0.003*sin((1:11).'*sqrt(2))));
end

function testRectangularGridMatchesAdaptive(testCase)
    % Extended basis with more nodes than frequencies, for the cusped C0
    % and the algebraic Inverse quadratic tail.
    freq = logspace(3, -1, 9).';
    tau = logspace(-6, 3, 19).';
    for name = {'C0 Matern', 'Inverse quadratic'}
        epsilon = compute_epsilon(tau, 0.5, name{1}, 'FWHM Coefficient');
        [A_re, A_im] = assemble_A(freq, tau, epsilon, name{1});
        [R_re, R_im] = adaptive_rbf(freq, tau, epsilon, drt_kernels(name{1}).phi);
        testCase.verifySize(A_re, [9, 21]);
        testCase.verifyLessThanOrEqual(scaled_error(A_re(:, 3:end), R_re), 1e-9, name{1});
        testCase.verifyLessThanOrEqual(scaled_error(A_im(:, 3:end), R_im), 1e-9, name{1});
    end
end

function testExtremeFiniteRatiosRemainFinite(testCase)
    freq = [realmax; 1; realmin];
    tau = (1./freq)/(2*pi);
    for k = drt_kernels().'
        [A_re, A_im] = assemble_A(freq, tau, 1.1, k.name);
        testCase.verifyTrue(all(isfinite([A_re(:); A_im(:)])), k.name);
        testCase.verifyGreaterThanOrEqual(min(A_re(:)), 0, k.name);
        testCase.verifyLessThanOrEqual(max(A_im(:)), 0, k.name);
    end
end

function testColumnLayoutAndSign(testCase)
    freq = [100; 10; 1];
    tau = [1e-4; 1e-3; 1e-2; 1e-1];
    for name = {'Gaussian', 'Piecewise linear'}
        [A_re, A_im] = assemble_A(freq, tau, 1, name{1});
        testCase.verifySize(A_re, [3, 6]);
        testCase.verifySize(A_im, [3, 6]);
        testCase.verifyEqual([A_re(:, 1:2), A_im(:, 1:2)], zeros(3, 4));
        testCase.verifyGreaterThan(min(A_re(:, 3:end), [], 'all'), 0);
        testCase.verifyLessThan(max(A_im(:, 3:end), [], 'all'), 0);
    end
    % Row vectors and integer frequencies give the same matrix.
    testCase.verifyEqual(assemble_A(int32(freq.'), tau.', 1, 'Gaussian'), ...
        assemble_A(freq, tau, 1, 'Gaussian'));
end

function testReusedColumnsAreThoseComputedAnew(testCase)
    % assemble_A reuses the columns of its previous call for the nodes they
    % share (the grid check refits on the nodes of the fit plus nodes past
    % both ends). Every column is the one computed from scratch, to the bit,
    % for each RBF kernel; other frequencies or another epsilon reuse nothing.
    freq = logspace(5, -1, 61);
    tau = 1./freq;
    extended = [tau(1)*exp(-0.23*(8:-1:1)), tau, tau(end)*exp(0.23*(1:5))];
    kernels = drt_kernels();
    for name = setdiff({kernels.name}, {'Piecewise linear'})
        clear assemble_A
        [fresh_re, fresh_im] = assemble_A(freq, extended, 2.4, name{1});
        clear assemble_A
        assemble_A(freq, tau, 2.4, name{1});
        [re, im] = assemble_A(freq, extended, 2.4, name{1});
        verifyTrue(testCase, isequal(re, fresh_re) && isequal(im, fresh_im), name{1});
        [re, im] = assemble_A(freq, fliplr(tau(10:20)), 2.4, name{1});
        verifyTrue(testCase, isequal(re(:, 3:end), fliplr(fresh_re(:, 2 + 8 + (10:20)))) && ...
            isequal(im(:, 3:end), fliplr(fresh_im(:, 2 + 8 + (10:20)))), name{1});
    end
    clear assemble_A
    reference = assemble_A(freq(1:40), tau, 2.5, 'Gaussian');
    assemble_A(freq, tau, 2.4, 'Gaussian');
    verifyTrue(testCase, isequal(assemble_A(freq(1:40), tau, 2.5, 'Gaussian'), reference));
end

function testInvalidInputsAreRejected(testCase)
    freq = [100; 10; 1];
    tau = 1./(2*pi*freq);
    for epsilon = {0, -1, Inf, NaN, [1 2]}
        testCase.verifyError(@() assemble_A(freq, tau, epsilon{1}, 'Gaussian'), ...
            'DRTtools:InvalidEpsilon');
    end
    testCase.verifyError(@() assemble_A([1; -1], tau, 1, 'Gaussian'), ...
        'DRTtools:InvalidAssemblyFrequency');
    testCase.verifyError(@() assemble_A(freq, [tau; Inf], 1, 'Gaussian'), ...
        'DRTtools:InvalidAssemblyTauGrid');
    for name = {'Inverse quadric', 'Cauchy'}
        testCase.verifyError(@() assemble_A(freq, tau, 1, name{1}), 'DRTtools:UnexpectedRBF');
    end
    testCase.verifyError(@() assemble_A(freq, [1; 2; 2; 4], 1, 'Piecewise linear'), ...
        'DRTtools:InvalidPWLGrid');
    testCase.verifyError(@() assemble_A(freq, [1; 4; 2; 8], 1, 'Piecewise linear'), ...
        'DRTtools:InvalidPWLGrid');
    testCase.verifyError(@() assemble_A(freq, 1, 1, 'Piecewise linear'), ...
        'DRTtools:InvalidPWLGrid');
end

%% Piecewise linear (ported from test_forward_basis_consistency)

function testEveryPwlColumnMatchesIndependentAdaptiveQuadrature(testCase)
    freq = [3e5; 17; 0.004];
    nodes = [-9; -8.7; -2.1; 1.6; 7];
    [A_re, A_im] = assemble_A(freq, exp(nodes), 1, 'Piecewise linear');
    expected_re = reference_pwl_matrix(freq, nodes, 'real');
    expected_im = reference_pwl_matrix(freq, nodes, 'imaginary');
    testCase.verifyEqual(A_re(:, 3:end), expected_re, 'RelTol', 3e-9, 'AbsTol', 3e-11);
    testCase.verifyEqual(A_im(:, 3:end), expected_im, 'RelTol', 3e-9, 'AbsTol', 3e-11);
    % The comparison includes the one-sided end hats.
    testCase.verifyGreaterThan(min(expected_re(:, [1, end]), [], 'all'), 0);
    testCase.verifyLessThan(max(expected_im(:, [1, end]), [], 'all'), 0);
end

function testPwlExtremeLogCoordinates(testCase)
    nodes = [-700; -4; 2; 700];
    freq = exp([690; 0; -690])/(2*pi);
    [A_re, A_im] = assemble_A(freq, exp(nodes), 1, 'Piecewise linear');
    testCase.verifyTrue(all(isfinite([A_re(:); A_im(:)])));
    testCase.verifyEqual(A_re(:, 3:end), reference_pwl_matrix(freq, nodes, 'real'), ...
        'RelTol', 2e-9, 'AbsTol', 2e-11);
    testCase.verifyEqual(A_im(:, 3:end), reference_pwl_matrix(freq, nodes, 'imaginary'), ...
        'RelTol', 2e-9, 'AbsTol', 2e-11);
end

function testPwlConstantCoefficientsIntegrateWholeSupport(testCase)
    freq = [250; 1.3; 0.007];
    nodes = [-7; -6.6; -0.8; 0.5; 3.2];
    [A_re, A_im] = assemble_A(freq, exp(nodes), 1, 'Piecewise linear');
    for n = 1:numel(freq)
        s = log(2*pi*freq(n));
        testCase.verifyEqual(sum(A_re(n, 3:end)), integral(@(u) debye(s + u, 'real'), ...
            nodes(1), nodes(end), 'RelTol', 2e-13, 'AbsTol', 1e-14), 'RelTol', 3e-9);
        testCase.verifyEqual(sum(A_im(n, 3:end)), integral(@(u) debye(s + u, 'imaginary'), ...
            nodes(1), nodes(end), 'RelTol', 2e-13, 'AbsTol', 1e-14), 'RelTol', 3e-9);
    end
end

function testPwlOrientationInvariance(testCase)
    freq = [1e8; 4.2; 3e-9];
    tau = exp([-18; -2.4; -2.1; 5; 17]);
    [up_re, up_im] = assemble_A(freq, tau, 1, 'Piecewise linear');
    [down_re, down_im] = assemble_A(freq, flipud(tau), 1, 'Piecewise linear');
    testCase.verifyEqual(down_re(:, 3:end), up_re(:, end:-1:3), 'AbsTol', 2e-12);
    testCase.verifyEqual(down_im(:, 3:end), up_im(:, end:-1:3), 'AbsTol', 2e-12);
end

function testCoarseIrregularGridCannotRegressToMassLumping(testCase)
    nodes = [-6; -5.8; 0; 0.2; 6];
    freq = 1/(2*pi);   % ln(omega) = 0
    A_re = assemble_A(freq, exp(nodes), 1, 'Piecewise linear');
    actual = A_re(:, 3:end);
    expected = reference_pwl_matrix(freq, nodes, 'real');

    widths = diff(nodes);
    half_cells = 0.5*[widths(1); widths(1:end-1) + widths(2:end); widths(end)];
    lumped = half_cells.'.*debye(nodes.', 'real');
    testCase.verifyEqual(actual, expected, 'RelTol', 3e-9, 'AbsTol', 3e-11);
    testCase.verifyGreaterThan(abs(lumped(4) - expected(4))/expected(4), 3.3);
    testCase.verifyGreaterThan(abs(lumped(4) - actual(4)), 0.9);
end

%% Coordinates (ported from test_coordinate_contract)

function testSingleRcPeakAndDirectKernelQuadrature(testCase)
    tau_0 = 0.025;
    f_0 = 1/(2*pi*tau_0);
    f = f_0*logspace(3, -3, 121).';
    Z = 4 + 27./(1 + 1i*2*pi*f*tau_0);
    [~, peak] = max(-imag(Z));
    testCase.verifyEqual(f(peak), f_0, 'RelTol', 8*eps);

    % One Gaussian column against direct integration in u = ln(tau).
    f_obs = [0.37; 8.2];
    epsilon = 1.3;
    [A_re, A_im] = assemble_A(f_obs, tau_0, epsilon, 'Gaussian');
    for n = 1:numel(f_obs)
        s = log(2*pi*f_obs(n)*tau_0);
        direct_re = integral(@(x) debye(s + x, 'real').*exp(-(epsilon*x).^2), ...
            -inf, inf, 'RelTol', 1e-12, 'AbsTol', 1e-14);
        direct_im = integral(@(x) debye(s + x, 'imaginary').*exp(-(epsilon*x).^2), ...
            -inf, inf, 'RelTol', 1e-12, 'AbsTol', 1e-14);
        testCase.verifyEqual(A_re(n, 3), direct_re, 'RelTol', 1e-10);
        testCase.verifyEqual(A_im(n, 3), direct_im, 'RelTol', 1e-10);
    end

    % A symmetric basis column centred at tau_0 has its -Z'' apex at
    % f = 1/(2*pi*tau_0), the same as the single RC.
    for name = {'Gaussian', 'C2 Matern', 'Inverse quadratic'}
        [~, A_im] = assemble_A(f, tau_0, 1.3, name{1});
        [~, apex] = min(A_im(:, 3));
        testCase.verifyEqual(apex, peak, name{1});
        testCase.verifyEqual(A_im(peak - 5, 3), A_im(peak + 5, 3), 'RelTol', 1e-12, name{1});
    end
end

function testIndependentJacobiansAndResistanceConservation(testCase)
    u = linspace(-8, 6, 100001).';
    tau = exp(u);
    f_char = 1./(2*pi*tau);
    gamma = 3.25*ones(size(u));
    R = trapz(u, gamma);
    testCase.verifyEqual(trapz(tau, gamma./tau), R, 'RelTol', 2e-8);
    % f_char decreases as u increases, so the limits reverse the sign.
    testCase.verifyEqual(-trapz(f_char, gamma./f_char), R, 'RelTol', 2e-8);

    % At omega -> 0 each column of A_re tends to the basis resistance
    % int phi_m du: sqrt(pi)/epsilon for a Gaussian, the hat area for PWL.
    epsilon = 1.7;
    A_re = assemble_A(1e-12, [1e-3; 1; 1e3], epsilon, 'Gaussian');
    testCase.verifyEqual(A_re(3:end), sqrt(pi)/epsilon*ones(1, 3), 'RelTol', 1e-10);
    nodes = [-3; -1; 0.5; 4];
    A_re = assemble_A(1e-12, exp(nodes), 1, 'Piecewise linear');
    h = diff(nodes).';
    testCase.verifyEqual(A_re(3:end), [h, 0]/2 + [0, h]/2, 'RelTol', 1e-10);
end

%% 2.0.10 goldens

function testForwardMatricesMatchReference(testCase)
    % forward.mat holds the 2.0.10 DRT blocks, rebuilt here from the
    % stored grid and epsilon.
    forward = load(fullfile(testCase.TestData.golden, 'forward.mat')).forward;
    testCase.verifyNumElements(forward, 16);
    for c = forward.'
        ds = testCase.TestData.data.(c.dataset);
        tau = ds.(['tau_' c.grid]);
        label = sprintf('%s %s %s', c.dataset, c.grid, c.rbf_type);
        testCase.verifyEqual(compute_epsilon(tau, 0.5, c.rbf_type, 'FWHM Coefficient'), ...
            c.epsilon, 'RelTol', 1e-15, label);
        [A_re, A_im] = assemble_A(ds.freq, tau, c.epsilon, c.rbf_type);
        testCase.verifyLessThan(scaled_error(A_re(:, 3:end), c.A_re), 1e-10, label);
        testCase.verifyLessThan(scaled_error(A_im(:, 3:end), c.A_im), 1e-10, label);
    end
end

function testGoldenFitsAreReproducedByForwardModel(testCase)
    % Z_fit = A*x for all 300 stored 2.0.10 fits (5 datasets, 2 grids,
    % Gaussian, C2, C4, PWL).
    for name = fieldnames(testCase.TestData.data).'
        ds = testCase.TestData.data.(name{1});
        cases = load(fullfile(testCase.TestData.golden, ['fit_drt_' name{1} '.mat'])).cases;
        built = containers.Map();
        for c = cases.'
            key = [c.grid c.rbf_type];
            if ~isKey(built, key)
                [A_re, A_im] = assemble_A(ds.freq, c.tau_basis, c.epsilon, c.rbf_type);
                A_re(:, 2) = 1;
                built(key) = {A_re, A_im};
            end
            A = built(key);
            A_im = A{2};
            if c.inductance
                A_im(:, 1) = 2*pi*ds.freq;
            end
            label = sprintf('%s %s %s %s L=%d', name{1}, c.grid, c.rbf_type, ...
                c.data_used, c.inductance);
            Z_fit = [c.Z_fit_re; c.Z_fit_im];
            testCase.verifyLessThan(norm([A{1}*c.x; A_im*c.x] - Z_fit)/norm(Z_fit), ...
                1e-10, label);
        end
    end
end

%% Helpers

function verifyQuadrature(testCase, freq)
    % Legacy square grid tau = 1/f, as in the 2.0.10 test.
    tau = 1./freq;
    for k = drt_kernels().'
        if strcmp(k.name, 'Piecewise linear')
            continue
        end
        epsilon = compute_epsilon(tau, 0.5, k.name, 'FWHM Coefficient');
        [A_re, A_im] = assemble_A(freq, tau, epsilon, k.name);
        [R_re, R_im] = adaptive_rbf(freq, tau, epsilon, k.phi);
        testCase.verifyLessThanOrEqual(scaled_error(A_re(:, 3:end), R_re), 1e-9, k.name);
        testCase.verifyLessThanOrEqual(scaled_error(A_im(:, 3:end), R_im), 1e-9, k.name);
    end
end

function [R_re, R_im] = adaptive_rbf(freq, tau, epsilon, phi)
    % int K(ln(omega*tau_m) + y) phi(epsilon*y) dy for all pairs at once,
    % split at y = 0 for the C0 Matern cusp.
    s = log(2*pi*freq(:)) + log(tau(:)).';
    R = cell(1, 2);
    kinds = {'real', 'imaginary'};
    for p = 1:2
        g = @(y) debye(s(:) + y, kinds{p})*phi(epsilon*y);
        R{p} = integral(g, -inf, 0, 'ArrayValued', true, 'RelTol', 1e-12, 'AbsTol', 1e-14) + ...
            integral(g, 0, inf, 'ArrayValued', true, 'RelTol', 1e-12, 'AbsTol', 1e-14);
        R{p} = reshape(R{p}, size(s));
    end
    [R_re, R_im] = R{:};
end

function value = scaled_error(actual, reference)
    value = max(abs(actual(:) - reference(:)))/max(abs(reference(:)));
end

function verifyZarcReconstruction(testCase, rbf_type)
    [freq, Z, gamma, tau] = make_zarc_data();
    epsilon = compute_epsilon(tau, 0.5, rbf_type, 'FWHM Coefficient');
    if strcmp(rbf_type, 'Gaussian')
        % Interpolate gamma at the nodes.
        coefficients = exp(-(epsilon*(log(tau) - log(tau).')).^2)\gamma;
    else
        coefficients = gamma;
    end
    x = [0; 0; coefficients];
    [A_re, A_im] = assemble_A(freq, tau, epsilon, rbf_type);
    predicted_re = A_re*x;
    predicted_im = A_im*x;

    if strcmp(rbf_type, 'Piecewise linear')
        % The PWL model integrates the nodal interpolant of gamma exactly.
        n = 61;
        [direct_re, direct_im] = interpolant_impedance(freq(n), log(tau), gamma);
        testCase.verifyEqual(predicted_re(n), direct_re, 'RelTol', 2e-8, 'AbsTol', 2e-9);
        testCase.verifyEqual(predicted_im(n), direct_im, 'RelTol', 2e-8, 'AbsTol', 2e-9);
        bound = [5e-4, 8e-4];
    else
        bound = [0.03, 0.03];
    end

    log_tau10 = log10(tau);
    interior = log_tau10 >= min(log_tau10) + 0.5 & log_tau10 <= max(log_tau10) - 0.5;
    target_re = real(Z) - 5;   % R_inf = 5
    target_im = imag(Z);
    testCase.verifyLessThan(norm(predicted_re(interior) - target_re(interior)) ...
        /norm(target_re(interior)), bound(1));
    testCase.verifyLessThan(norm(predicted_im(interior) - target_im(interior)) ...
        /norm(target_im(interior)), bound(2));
end

function [z_re, z_im] = interpolant_impedance(freq, nodes, values)
    % Impedance of the piecewise-linear interpolant of VALUES on NODES.
    s = log(2*pi*freq);
    z_re = 0;
    z_im = 0;
    for j = 1:numel(nodes) - 1
        a = nodes(j);
        b = nodes(j+1);
        g = @(u) values(j) + (values(j+1) - values(j))*(u - a)/(b - a);
        z_re = z_re + integral(@(u) g(u).*debye(s + u, 'real'), a, b, ...
            'RelTol', 2e-13, 'AbsTol', 1e-14);
        z_im = z_im + integral(@(u) g(u).*debye(s + u, 'imaginary'), a, b, ...
            'RelTol', 2e-13, 'AbsTol', 1e-14);
    end
end

function matrix = reference_pwl_matrix(freq, nodes, kind)
    % Each hat integrated on its own, one side at a time.
    matrix = zeros(numel(freq), numel(nodes));
    for n = 1:numel(freq)
        s = log(2*pi*freq(n));
        for m = 1:numel(nodes)
            if m > 1
                a = nodes(m-1);
                c = nodes(m);
                matrix(n, m) = matrix(n, m) + integral(@(u) (u - a)/(c - a) ...
                    .*debye(s + u, kind), a, c, 'RelTol', 2e-13, 'AbsTol', 1e-14);
            end
            if m < numel(nodes)
                c = nodes(m);
                b = nodes(m+1);
                matrix(n, m) = matrix(n, m) + integral(@(u) (b - u)/(b - c) ...
                    .*debye(s + u, kind), c, b, 'RelTol', 2e-13, 'AbsTol', 1e-14);
            end
        end
    end
end

function value = debye(t, kind)
    % Independent of src/private/debye_factors: 1/(1 + exp(2t)) and
    % -1/(2 cosh t), written with exp of non-positive arguments.
    switch kind
        case 'real'
            value = zeros(size(t));
            positive = t > 0;
            e = exp(-2*t(positive));
            value(positive) = e./(1 + e);
            value(~positive) = 1./(1 + exp(2*t(~positive)));
        case 'imaginary'
            e = exp(-abs(t));
            value = -e./(1 + e.^2);
    end
end


function testAssembleAOfAnotherClassIsDouble(testCase)
    freq = logspace(5, -2, 29).';
    tau = logspace(-6, 2, 17).';
    for kernel = {'Gaussian', 'Piecewise linear'}
        [A_re, A_im] = assemble_A(single(freq), single(tau), single(3), kernel{1});
        [R_re, R_im] = assemble_A(double(single(freq)), double(single(tau)), ...
            double(single(3)), kernel{1});
        testCase.verifyEqual({A_re, A_im}, {R_re, R_im}, kernel{1});
    end
    testCase.verifyError(@() assemble_A(freq, tau, 3i, 'Gaussian'), 'DRTtools:InvalidEpsilon');
end
