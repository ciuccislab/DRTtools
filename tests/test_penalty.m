function tests = test_penalty
%TEST_PENALTY Penalty matrices: inner products, PWL operators, refinement, goldens.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.root = root;
    testCase.TestData.golden = fullfile(root, 'tests', 'golden');
end

%% RBF inner products against direct quadrature (ported from test_inner_products)

function testZerothOrderInnerProducts(testCase)
    verifySupportedCombinations(testCase, rbf_names(0), 0, 1e-12);
end

function testFirstOrderInnerProducts(testCase)
    verifySupportedCombinations(testCase, rbf_names(1), 1, 1e-6);
end

function testSecondOrderInnerProducts(testCase)
    verifySupportedCombinations(testCase, rbf_names(2), 2, 1e-6);
end

function testClosedFormInnerProductsAreConsistent(testCase)
    % ip0(0) is the squared L2 norm of phi, and -ip0'' = ip1, -ip1'' = ip2
    % (for b > 0 on the cusped C0 Matern), so the closed forms cannot drift
    % apart. They are analytic in b within distance 2 of the real axis (the
    % Inverse quadratic poles sit at b = +-2i), so the 2nd derivative is the
    % Cauchy integral on a circle of radius r about b, which the trapezoidal
    % rule evaluates to round-off.
    b = [0.05, 0.4, 1, 1.7, 3.2, 6.5];
    r = 0.5;
    theta = 2*pi*(0:63).'/64;
    second = @(f) real(2/(numel(theta)*r^2)* ...
        sum(f(b + r*exp(1i*theta)).*exp(-2i*theta), 1));
    for name = rbf_names(0)
        k = drt_kernels(name{1});
        norm2 = 2*integral(@(z) k.phi(z).^2, 0, Inf, 'RelTol', 1e-13, 'AbsTol', 1e-15);
        testCase.verifyEqual(k.ip0(0), norm2, 'RelTol', 1e-12, name{1});
        testCase.verifyEqual(-second(k.ip0), k.ip1(b), 'RelTol', 1e-11, 'AbsTol', 1e-13, ...
            sprintf('%s: -ip0'''' vs ip1', name{1}));
        if any(k.orders == 2)
            testCase.verifyEqual(-second(k.ip1), k.ip2(b), 'RelTol', 1e-11, 'AbsTol', 1e-13, ...
                sprintf('%s: -ip1'''' vs ip2', name{1}));
        end
    end
    testCase.verifyEmpty(drt_kernels('Piecewise linear').ip0);
end

function testCuspKernelsRejectSecondOrderPenalty(testCase)
    testCase.verifyError(@() assemble_penalty(logspace(-2, 2, 9), 1.1, 'C0 Matern', 2), ...
        'DRTtools:InvalidSecondOrderPenalty');
    testCase.verifyEqual(rbf_names(2), {'Gaussian', 'C2 Matern', 'C4 Matern', ...
        'C6 Matern', 'Inverse quadratic'});
end

function testExtremeFiniteCentreRatiosUseLogDifference(testCase)
    epsilon = 1e-3;
    tau = [realmin('double'), realmax('double')];
    a = epsilon*(log(tau(2)) - log(tau(1)));
    overlap = exp(-a^2/2)*sqrt(pi/2);
    expected = [overlap/epsilon, -epsilon*(-1 + a^2)*overlap, ...
        epsilon^3*(3 - 6*a^2 + a^4)*overlap];
    relTol = [2e-11, 2e-14, 2e-14];
    for order = 0:2
        for t = {tau, fliplr(tau)}
            M = assemble_penalty(t{1}, epsilon, 'Gaussian', order);
            testCase.verifyEqual(M(3, 4), expected(order+1), 'RelTol', relTol(order+1), ...
                'AbsTol', relTol(order+1)/10);
        end
    end
end

function testNonfiniteScaledCentreSeparationFailsClearly(testCase)
    for order = 0:2
        testCase.verifyError(@() assemble_penalty([1 4], realmax('double'), 'Gaussian', order), ...
            'DRTtools:InvalidKernelInput');
    end
end

%% Penalty family (ported from test_penalty_family)

function testLegacyLambdaMappingFactorsArePinned(testCase)
    % C4/C6 Matern derivative inner products are 9 and 225 times smaller
    % than the legacy formulas; the uniform-grid PWL stiffness is 1/h times
    % the legacy squared-difference matrix.
    epsilon = 1.7;
    for a = [0.3, 1.9, 4.6]
        tau = [exp(-a/epsilon), 1];
        legacy = [epsilon/30*(105+105*a+30*a^2-5*a^3-5*a^4-a^5)*exp(-a), ...
            epsilon/140*(10395+10395*a+3780*a^2+315*a^3-210*a^4-84*a^5-14*a^6-a^7)*exp(-a), ...
            epsilon^3/30*(45+45*a-15*a^3-5*a^4+a^5)*exp(-a), ...
            epsilon^3/140*(2835+2835*a+630*a^2-315*a^3-210*a^4-42*a^5+a^7)*exp(-a)];
        actual = [9*entry(tau, epsilon, 'C4 Matern', 1), 225*entry(tau, epsilon, 'C6 Matern', 1), ...
            9*entry(tau, epsilon, 'C4 Matern', 2), 225*entry(tau, epsilon, 'C6 Matern', 2)];
        testCase.verifyEqual(actual, legacy, 'RelTol', 1e-12);
    end

    h = 0.4;
    u = (0:4).'*h;
    nodal = [0.7; -0.4; 1.9; 0.2; -1.1];
    energy = nodal.'*pwl_block(u, 1)*nodal;
    testCase.verifyEqual(energy, sum(diff(nodal).^2/h), 'RelTol', 1e-13);
    testCase.verifyEqual(sum(diff(nodal).^2/h^2), energy/h, 'RelTol', 1e-13);
end

function testExactPwlMassMatrices(testCase)
    M = assemble_penalty(exp([0; 1; 2]), 1, 'Piecewise linear', 0);
    testCase.verifyTrue(issparse(M));
    testCase.verifyEqual(full(M(3:end, 3:end)), ...
        [1/3, 1/6, 0; 1/6, 2/3, 1/6; 0, 1/6, 1/3], 'AbsTol', 2e-15);

    u = [-4; -3.99; -1.2; 3.8];
    expected = zeros(4);
    for k = 1:3
        expected(k:k+1, k:k+1) = expected(k:k+1, k:k+1) + diff(u(k:k+1))/6*[2, 1; 1, 2];
    end
    testCase.verifyEqual(full(pwl_block(u, 0)), expected, 'AbsTol', 4e-15);
end

function testSymmetryPsdNullspacesAndOrdering(testCase)
    % Null spaces: none for the RBF Grams and the PWL mass; constants for
    % the PWL stiffness; constants and linear functions for PWL order 2.
    u = [-2.5; -2.2; -0.4; 0.1; 1.9];
    for order = 0:2
        verify_penalty(testCase, exp(u), 1, 'Piecewise linear', order, order);
    end
    tau = exp([-2; -0.7; 0.4; 1.8]);
    for order = 0:2
        verify_penalty(testCase, tau, 1.15, 'Gaussian', order, 0);
    end
end

%% PWL energies (ported from test_pwl_penalty; order 2 is new)

function testUniformFirstOrderEnergyIsAnalytic(testCase)
    u = linspace(-1, 2, 31).';
    slope = 1.75;
    x = slope*u - 0.4;
    testCase.verifyEqual(x.'*pwl_block(u, 1)*x, slope^2*(u(end) - u(1)), 'AbsTol', 1e-11);
end

function testIrregularFirstOrderEnergyIsExact(testCase)
    u = [-3; -2.8; -0.7; 0.15; 2.4; 2.6];
    x = [0.2; 1.1; 0.7; 2.3; 1.8; 3.2];
    testCase.verifyEqual(x.'*pwl_block(u, 1)*x, sum(diff(x).^2./diff(u)), ...
        'RelTol', 2e-13, 'AbsTol', 2e-13);
end

function testPwlSecondOrderIsExactForQuadraticsOnDualCells(testCase)
    % gamma'' = 2a for gamma = a*u^2 + b*u + c, integrated over the dual
    % cells of the interior nodes, [u_1 + h_1/2, u_N - h_N-1/2].
    u = [-3; -2.8; -0.7; 0.15; 2.4; 2.6];
    h = diff(u);
    a = 0.65;
    x = a*u.^2 - 1.3*u + 0.4;
    expected = 4*a^2*(u(end) - u(1) - (h(1) + h(end))/2);
    testCase.verifyEqual(x.'*pwl_block(u, 2)*x, expected, 'RelTol', 1e-12);
    testCase.verifyEqual(flipud(x).'*pwl_block(flipud(u), 2)*flipud(x), expected, ...
        'RelTol', 1e-12);
end

function testPwlSecondOrderUniformScalingAndRefinement(testCase)
    % On a uniform grid x'*M*x = sum (2nd difference)^2 / h^3, so the energy
    % of a fixed gamma does not grow with the grid density.
    u = linspace(-1, 2, 25).';
    x = sin(1.3*u) + 0.2*u.^3;
    testCase.verifyEqual(x.'*pwl_block(u, 2)*x, sum(diff(x, 2).^2)/(u(2) - u(1))^3, ...
        'RelTol', 1e-11);
    for irregular = [false, true]
        errors = pwl_energy_errors(2, irregular);
        testCase.verifyTrue(all(diff(errors) < 0), mat2str(errors, 4));
        testCase.verifyLessThan(errors(end), 2e-4);
    end
end

function testFirstOrderEnergyConverges(testCase)
    for irregular = [false, true]
        errors = pwl_energy_errors(1, irregular);
        testCase.verifyTrue(all(diff(errors) < 0), mat2str(errors, 4));
        testCase.verifyLessThan(errors(end), 2e-4);
    end
end

%% Grid refinement (ported from test_grid_refinement)

function testPwlUniformAndIrregularRefinement(testCase)
    for irregular = [false, true]
        verify_refinement(testCase, pwl_study(irregular), 0.35, 0.35, 0.4);
    end
end

function testGaussianUniformAndIrregularRefinement(testCase)
    for irregular = [false, true]
        verify_refinement(testCase, gaussian_study(irregular), 0.55, 0.55, 0.65);
    end
end

%% Structure and inputs

function testToeplitzPathMatchesGeneralPath(testCase)
    % A uniform grid takes the Toeplitz shortcut; a jitter far above
    % round-off forces the general path. The two must agree.
    u = linspace(-9, 2, 34).';
    jittered = u + 1e-10*sin(7*u);
    for name = rbf_names(0)
        for order = drt_kernels(name{1}).orders
            epsilon = compute_epsilon(exp(u), 0.5, name{1}, 'FWHM Coefficient');
            M = assemble_penalty(exp(u), epsilon, name{1}, order);
            R = assemble_penalty(exp(jittered), epsilon, name{1}, order);
            testCase.verifyLessThan(scaled_error(M, R), 1e-8, sprintf('%s %d', name{1}, order));
            testCase.verifyEqual(M, M.', sprintf('%s %d', name{1}, order));
        end
    end
end

function testNuisanceRowsAndColumnsAreZero(testCase)
    tau = logspace(-5, 1, 13);
    for k = drt_kernels().'
        for order = k.orders
            M = assemble_penalty(tau, 2.3, k.name, order);
            testCase.verifySize(M, [15 15]);
            testCase.verifyEqual(nnz(M(1:2, :)) + nnz(M(:, 1:2)), 0);
            testCase.verifyEqual(issparse(M), strcmp(k.name, 'Piecewise linear'));
        end
    end
end

function testInvalidInputsAreRejected(testCase)
    tau = logspace(-3, 1, 9);
    testCase.verifyError(@() assemble_penalty(1, 1, 'Gaussian', 1), 'DRTtools:InvalidPenaltyTauGrid');
    testCase.verifyError(@() assemble_penalty([1 3 2], 1, 'Gaussian', 1), 'DRTtools:InvalidPenaltyTauGrid');
    testCase.verifyError(@() assemble_penalty([1 1 2], 1, 'Gaussian', 1), 'DRTtools:InvalidPenaltyTauGrid');
    testCase.verifyError(@() assemble_penalty([-1 1 2], 1, 'Gaussian', 1), 'DRTtools:InvalidPenaltyTauGrid');
    testCase.verifyError(@() assemble_penalty(tau, 0, 'Gaussian', 1), 'DRTtools:InvalidEpsilon');
    testCase.verifyError(@() assemble_penalty(tau, NaN, 'Gaussian', 1), 'DRTtools:InvalidEpsilon');
    testCase.verifyError(@() assemble_penalty(tau, 1, 'Gaussian', 3), 'DRTtools:InvalidPenaltyOrder');
    testCase.verifyError(@() assemble_penalty(tau, 1, 'Gaussian', [1 2]), 'DRTtools:InvalidPenaltyOrder');
    testCase.verifyError(@() assemble_penalty(tau, 1, 'Cauchy', 1), 'DRTtools:UnexpectedRBF');
end

%% Square root (src/private/penalty_sqrt)

function testPenaltySquareRootReconstructsAndDropsNullSpace(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.CurrentFolderFixture( ...
        fullfile(testCase.TestData.root, 'src', 'private')));
    tau = exp([-3; -2.8; -0.7; 0.15; 2.4; 2.6; 3.5]);
    N = numel(tau);
    % rank = N for the Gaussian Grams and the PWL mass, N-1 and N-2 for the
    % PWL derivatives; the two nuisance rows never contribute.
    cases = {'Gaussian', 0, N; 'Gaussian', 1, N; 'Gaussian', 2, N; ...
        'Piecewise linear', 0, N; 'Piecewise linear', 1, N-1; 'Piecewise linear', 2, N-2};
    for k = 1:size(cases, 1)
        M = assemble_penalty(tau, 1.3, cases{k, 1}, cases{k, 2});
        R = penalty_sqrt(M);
        label = sprintf('%s %d', cases{k, 1:2});
        testCase.verifySize(R, [cases{k, 3}, N+2], label);
        testCase.verifyLessThan(norm(R.'*R - M, 'fro')/norm(M, 'fro'), 1e-13, label);
        testCase.verifyEqual(R(:, 1:2), zeros(cases{k, 3}, 2), 'AbsTol', 1e-12, label);
    end
    testCase.verifySize(penalty_sqrt(zeros(4)), [0 4]);
end

%% 2.0.10 goldens

function testPenaltyMatchesReference(testCase)
    % penalty.mat holds the 2.0.10 DRT blocks for every kernel and order
    % 2.0.10 accepts on both quickstart grids, and a LIB subset. PWL order 2
    % is new in 2.1.0 and has no golden.
    data = load(fullfile(testCase.TestData.golden, 'datasets.mat'));
    penalty = load(fullfile(testCase.TestData.golden, 'penalty.mat')).penalty;
    testCase.verifyNumElements(penalty, 45);
    for c = penalty.'
        tau = data.(c.dataset).(['tau_' c.grid]);
        label = sprintf('%s %s %s %d', c.dataset, c.grid, c.rbf_type, c.order);
        testCase.verifyEqual(compute_epsilon(tau, 0.5, c.rbf_type, 'FWHM Coefficient'), ...
            c.epsilon, 'RelTol', 1e-15, label);
        M = assemble_penalty(tau, c.epsilon, c.rbf_type, c.order);
        testCase.verifyLessThan(scaled_error(full(M(3:end, 3:end)), c.M), 1e-10, label);
    end
end

%% Helpers

function names = rbf_names(order)
    k = drt_kernels();
    keep = arrayfun(@(e) ~strcmp(e.name, 'Piecewise linear') && any(e.orders == order), k);
    names = {k(keep).name};
end

function value = entry(tau, epsilon, rbf_type, order)
    % One Gram entry: the off-diagonal of a two-node grid, or a diagonal
    % entry when the centres coincide.
    if tau(1) == tau(2)
        M = assemble_penalty([tau(1), 2*tau(1)], epsilon, rbf_type, order);
        value = M(3, 3);
    else
        M = assemble_penalty(tau, epsilon, rbf_type, order);
        value = M(3, 4);
    end
end

function block = pwl_block(u, order)
    M = assemble_penalty(exp(u), 1, 'Piecewise linear', order);
    block = M(3:end, 3:end);
end

function value = scaled_error(actual, reference)
    value = max(abs(actual(:) - reference(:)))/max(abs(reference(:)));
end

function verifySupportedCombinations(testCase, names, order, tolerance)
    % The 2.0.10 frequency triples (f_n, f_m, epsilon), with tau = 1/f.
    triples = [1, 1, 0.9; 2, 0.8, 0.7; 8, 1.3, 1.1; 0.25, 3.2, 1.6];
    for name = names
        for t = triples.'
            actual = entry(1./t(1:2), t(3), name{1}, order);
            expected = direct_product(-log(t(1)), -log(t(2)), t(3), name{1}, order);
            testCase.verifyLessThanOrEqual(abs(actual - expected)/max(abs(expected), 1e-12), ...
                tolerance, sprintf('%s, order %d, triple %s', name{1}, order, mat2str(t.')));
        end
    end
end

function value = direct_product(c_n, c_m, epsilon, name, order)
    integrand = @(y) derivative(epsilon*(y - c_n), epsilon, name, order).* ...
        derivative(epsilon*(y - c_m), epsilon, name, order);
    edges = [-Inf, unique([c_n, c_m]), Inf];
    value = 0;
    for k = 1:numel(edges) - 1
        value = value + integral(integrand, edges(k), edges(k+1), 'RelTol', 1e-12, 'AbsTol', 1e-14);
    end
end

function d = derivative(z, epsilon, name, order)
    % d^k/dy^k of phi(epsilon*(y - c)), written out independently of drt_kernels.
    a = abs(z);
    s = sign(z);
    switch name
        case 'Gaussian'
            f = {exp(-z.^2), -2*z.*exp(-z.^2), (4*z.^2 - 2).*exp(-z.^2)};
        case 'C0 Matern'
            f = {exp(-a), -s.*exp(-a)};
        case 'C2 Matern'
            f = {(1 + a).*exp(-a), -s.*a.*exp(-a), (a - 1).*exp(-a)};
        case 'C4 Matern'
            f = {(3 + 3*a + a.^2).*exp(-a)/3, -s.*a.*(1 + a).*exp(-a)/3, ...
                (a.^2 - a - 1).*exp(-a)/3};
        case 'C6 Matern'
            f = {(15 + 15*a + 6*a.^2 + a.^3).*exp(-a)/15, ...
                -s.*a.*(3 + 3*a + a.^2).*exp(-a)/15, (a.^3 - 3*a - 3).*exp(-a)/15};
        case 'Inverse quadratic'
            f = {1./(1 + z.^2), -2*z./(1 + z.^2).^2, (6*z.^2 - 2)./(1 + z.^2).^3};
    end
    d = epsilon^order*f{order+1};
end

function verify_penalty(testCase, tau, epsilon, rbf_type, order, nullity)
    ascending = assemble_penalty(tau, epsilon, rbf_type, order);
    descending = assemble_penalty(flipud(tau), epsilon, rbf_type, order);
    block = full(ascending(3:end, 3:end));
    lambda = eig((block + block.')/2);
    tolerance = 1e3*numel(tau)*eps(max(1, max(abs(lambda))));
    label = sprintf('%s %d', rbf_type, order);
    testCase.verifyEqual(full(ascending), full(ascending.'), 'AbsTol', tolerance, label);
    testCase.verifyGreaterThanOrEqual(min(lambda), -tolerance, label);
    testCase.verifyEqual(sum(abs(lambda) <= tolerance), nullity, label);
    testCase.verifyEqual(full(descending(3:end, 3:end)), rot90(block, 2), ...
        'RelTol', 2e-10, 'AbsTol', 2e-11, label);
end

function errors = pwl_energy_errors(order, irregular)
    % gamma = sin(pi*u) on [0, 1]: int gamma'^2 = pi^2/2, int gamma''^2 = pi^4/2.
    exact = pi^(2*order)/2;
    sizes = [17, 33, 65, 129];
    errors = zeros(size(sizes));
    for k = 1:numel(sizes)
        u = linspace(0, 1, sizes(k)).';
        if irregular
            u = u + 0.12*sin(2*pi*u)/(2*pi);
        end
        x = sin(pi*u);
        errors(k) = abs(x.'*pwl_block(u, order)*x - exact)/exact;
    end
end

function study = pwl_study(irregular)
    domain = [-4, 4];
    log_omega = linspace(3, -3, 9).';
    freq = exp(log_omega)/(2*pi);
    target = manufactured_forward(log_omega, domain);
    target_integral = integral(@manufactured_gamma, domain(1), domain(2), ...
        'RelTol', 2e-13, 'AbsTol', 2e-14);
    target_energy = integral(@(u) manufactured_derivative(u).^2, domain(1), domain(2), ...
        'RelTol', 2e-13, 'AbsTol', 2e-14);
    sizes = [9, 17, 33, 65];
    study = empty_study(sizes, numel(freq));
    for k = 1:numel(sizes)
        u = refinement_grid(domain, sizes(k), irregular);
        c = manufactured_gamma(u);
        [A_re, A_im] = assemble_A(freq, exp(u), 1, 'Piecewise linear');
        reconstruction = A_re(:, 3:end)*c + 1i*(A_im(:, 3:end)*c);
        energy = c.'*pwl_block(u, 1)*c;
        study = record(study, k, reconstruction, target, trapz(u, c), target_integral, ...
            energy, target_energy);
    end
end

function study = gaussian_study(irregular)
    % A fixed epsilon*spacing gives a self-similar Gaussian interpolant with
    % a saturation error, so the overlap grows with refinement.
    shape_coefficients = [0.8, 0.7, 0.6, 0.5];
    domain = [-5, 5];
    log_omega = linspace(3, -3, 9).';
    freq = exp(log_omega)/(2*pi);
    target = manufactured_forward(log_omega, [-Inf, Inf]);
    sizes = [9, 17, 33, 65];
    study = empty_study(sizes, numel(freq));
    for k = 1:numel(sizes)
        u = refinement_grid(domain, sizes(k), irregular);
        tau = exp(u);
        epsilon = compute_epsilon(tau, shape_coefficients(k), 'Gaussian', 'FWHM Coefficient');
        c = exp(-(epsilon*(u - u.')).^2)\manufactured_gamma(u);
        [A_re, A_im] = assemble_A(freq, tau, epsilon, 'Gaussian');
        reconstruction = A_re(:, 3:end)*c + 1i*(A_im(:, 3:end)*c);
        M = assemble_penalty(tau, epsilon, 'Gaussian', 1);
        study = record(study, k, reconstruction, target, sqrt(pi)/epsilon*sum(c), ...
            sqrt(2*pi), c.'*M(3:end, 3:end)*c, sqrt(pi)/2);
    end
end

function target = manufactured_forward(log_omega, domain)
    % Z = int gamma(u) [1 - i*omega*tau]/(1 + (omega*tau)^2) du, t = ln(omega*tau)
    target = zeros(size(log_omega));
    for k = 1:numel(log_omega)
        re = @(u) manufactured_gamma(u).*(1 - tanh(log_omega(k) + u))/2;
        im = @(u) -manufactured_gamma(u).*sech(log_omega(k) + u)/2;
        target(k) = integral(re, domain(1), domain(2), 'RelTol', 2e-12, 'AbsTol', 2e-13) + ...
            1i*integral(im, domain(1), domain(2), 'RelTol', 2e-12, 'AbsTol', 2e-13);
    end
end

function value = manufactured_gamma(u)
    value = exp(-0.5*u.^2);
end

function value = manufactured_derivative(u)
    value = -u.*exp(-0.5*u.^2);
end

function u = refinement_grid(domain, count, irregular)
    p = linspace(0, 1, count).';
    if irregular
        p = p + 0.08*sin(2*pi*p)/(2*pi);
    end
    u = domain(1) + (domain(2) - domain(1))*p;
end

function study = empty_study(sizes, observation_count)
    study = struct('forward_error', zeros(size(sizes)), ...
        'resistance_error', zeros(size(sizes)), 'regularizer_error', zeros(size(sizes)), ...
        'reconstruction', zeros(observation_count, numel(sizes)), ...
        'reconstruction_change', NaN(size(sizes)));
end

function study = record(study, k, reconstruction, target, resistance, ...
        target_integral, energy, target_energy)
    study.reconstruction(:, k) = reconstruction;
    study.forward_error(k) = norm(reconstruction - target)/norm(target);
    study.resistance_error(k) = abs(resistance - target_integral)/abs(target_integral);
    study.regularizer_error(k) = abs(energy - target_energy)/abs(target_energy);
    if k > 1
        study.reconstruction_change(k) = norm(reconstruction - study.reconstruction(:, k-1))/ ...
            norm(target);
    end
end

function verify_refinement(testCase, study, forward_ratio, resistance_ratio, regularizer_ratio)
    for field = {'forward_error', 'resistance_error', 'regularizer_error'}
        testCase.verifyTrue(all(diff(study.(field{1})) < 0), ...
            sprintf('%s: %s', field{1}, mat2str(study.(field{1}), 6)));
    end
    testCase.verifyLessThan(study.forward_error(end), forward_ratio*study.forward_error(1));
    testCase.verifyLessThan(study.resistance_error(end), resistance_ratio*study.resistance_error(1));
    testCase.verifyLessThan(study.regularizer_error(end), regularizer_ratio*study.regularizer_error(1));
    changes = study.reconstruction_change(2:end);
    testCase.verifyLessThan(changes(end), changes(1));
end


function testPenaltyArgumentsOfAnotherClass(testCase)
    tau = logspace(-6, 2, 17).';
    for kernel = {'Gaussian', 'Piecewise linear'}
        testCase.verifyEqual(assemble_penalty(single(tau), single(3), kernel{1}, int32(1)), ...
            assemble_penalty(double(single(tau)), double(single(3)), kernel{1}, 1), kernel{1});
    end
    for bad = {true, 1i, '1'}
        testCase.verifyError(@() assemble_penalty(tau, 1, 'Gaussian', bad{1}), ...
            'DRTtools:InvalidPenaltyOrder');
    end
    testCase.verifyError(@() assemble_penalty(tau, 1i, 'Gaussian', 1), 'DRTtools:InvalidEpsilon');
end
