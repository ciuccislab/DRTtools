function [A_re, A_im] = assemble_A(freq, tau_basis, epsilon, rbf_type)
%ASSEMBLE_A Forward matrices of the DRT model.
%   [A_RE, A_IM] = ASSEMBLE_A(FREQ, TAU_BASIS, EPSILON, RBF_TYPE) returns the
%   N_freq x (2+N_tau) matrices that map the coefficients
%   x = [L; R_inf; gamma_1..gamma_N] to Z' and Z'' (signed, < 0 for a
%   capacitive arc) at the frequencies FREQ [Hz]. Column 2+m holds the
%   impedance of basis function m centred at TAU_BASIS(m) [s]:
%
%     A_re(n,2+m) + i*A_im(n,2+m) = int phi_m(u) / (1 + i*omega_n*exp(u)) du,
%
%   with u = ln(tau/1 s) and omega_n = 2*pi*FREQ(n). The columns of L and
%   R_inf are returned as zeros; the caller sets A_re(:,2) = 1
%   and, when the inductance is fitted, A_im(:,1) = omega.
%
%   RBF columns, phi_m(u) = phi(EPSILON*(u - ln tau_m)), use a fixed-node
%   Gauss-Legendre rule on the whole line. Piecewise-linear columns are hat
%   functions on the nodes ln(TAU_BASIS) and are integrated element by
%   element; EPSILON is not used for them.
%
%   RBF columns of the previous call are reused for the nodes they share
%   when FREQ, EPSILON and the kernel are the same; a column is computed on
%   its own, so a reused column is the one computed anew, to the bit. The
%   grid check of FIT_DRT thereby computes only the columns of the nodes it
%   adds. CLEAR ASSEMBLE_A forgets the stored columns.
%
%   FREQ, TAU_BASIS and EPSILON may be of any real numeric class; they are
%   used as double, so A_RE and A_IM are double. Complex values are refused.
%
%   See also DRT_KERNELS, COMPUTE_EPSILON, MAKE_TAU_GRID.

    check_positive(freq, 'freq', 'DRTtools:InvalidAssemblyFrequency');
    check_positive(tau_basis, 'tau_basis', 'DRTtools:InvalidAssemblyTauGrid');
    epsilon = check_number(epsilon, 'epsilon', 'DRTtools:InvalidEpsilon', ...
        'a real finite positive scalar', @(v) isscalar(v) && isfinite(v) && v > 0);
    kernel = drt_kernels(rbf_type);

    log_omega = log(2*pi) + log(double(freq(:)));
    log_tau = log(double(tau_basis(:))).';
    if strcmp(kernel.name, 'Piecewise linear')
        [G_re, G_im] = pwl_columns(log_omega, log_tau);
    else
        [G_re, G_im] = reused_rbf_columns(log_omega, log_tau, epsilon, kernel);
    end
    A_re = [zeros(numel(freq), 2), G_re];
    A_im = [zeros(numel(freq), 2), -G_im];
end


function [G_re, G_im] = reused_rbf_columns(log_omega, log_tau, epsilon, kernel)
% RBF_COLUMNS for the nodes LOG_TAU, reusing the columns of the previous
% call. A column depends only on its own node, the frequencies, EPSILON and
% the kernel, and RBF_COLUMNS computes it element by element, so a column
% computed before is the column computed now, to the bit. The grid check of
% FIT_DRT refits on the nodes of the fit plus nodes past both ends (same
% frequencies and shape factor): only the added columns are computed then
% (computing them all would be half the cost of a default fit with the
% check). The last call
% is kept (frequencies, EPSILON, kernel name, nodes and columns); any other
% frequencies, EPSILON or kernel compute every column.
    persistent last
    reused = false(size(log_tau));
    from = zeros(size(log_tau));
    if ~isempty(last) && isequal(last.log_omega, log_omega) && ...
            last.epsilon == epsilon && strcmp(last.kernel, kernel.name)
        [reused, from] = ismember(log_tau, last.log_tau);
    end
    G_re = zeros(numel(log_omega), numel(log_tau));
    G_im = G_re;
    if any(reused)
        G_re(:, reused) = last.G_re(:, from(reused));
        G_im(:, reused) = last.G_im(:, from(reused));
    end
    if ~all(reused)
        [G_re(:, ~reused), G_im(:, ~reused)] = rbf_columns(log_omega + log_tau(~reused), ...
            epsilon, kernel);
    end
    last = struct('log_omega', log_omega, 'epsilon', epsilon, 'kernel', kernel.name, ...
        'log_tau', log_tau, 'G_re', G_re, 'G_im', G_im);
end


function [G_re, G_im] = rbf_columns(log_omega_tau, epsilon, kernel)
% Substituting u = ln tau_m + z/epsilon gives (1/epsilon) * int phi(z)
% K(ln(omega*tau_m) + z/epsilon) dz. phi is negligible past its tail bound,
% so [-T, 0] and [0, T] each get 1000 Gauss-Legendre nodes; the split puts
% the C0 Matern cusp on a panel edge. The algebraic Inverse quadratic tail
% is mapped by z = tan(theta) on (-pi/2, pi/2), where phi(z) dz = d(theta).
    [x, w] = gauss_legendre_1000();
    if isfinite(kernel.tail_bound)
        T = kernel.tail_bound;
        z = [(x - 1)*T/2; (x + 1)*T/2];
        w = [w; w]*T/2;
        w = w.*kernel.phi(z);
    else
        theta = [(x - 1)*pi/4; (x + 1)*pi/4];
        z = tan(theta);
        w = [w; w]*pi/4;
    end
    G_re = zeros(size(log_omega_tau));
    G_im = G_re;
    for k = 1:numel(z)
        [re, im] = debye_factors(log_omega_tau + z(k)/epsilon);
        G_re = G_re + w(k)*re;
        G_im = G_im + w(k)*im;
    end
    G_re = G_re/epsilon;
    G_im = G_im/epsilon;
end


function [G_re, G_im] = pwl_columns(log_omega, log_tau)
% Exact hat integrals: on each element [u_j, u_j+1] the two hats that
% overlap it are (u_j+1 - u)/h and (u - u_j)/h. One adaptive array-valued
% integral per element gives both moments of both Debye factors. Lumping
% the hat to 0.5*K(u_m)*(h_left + h_right) is O(h^2) and fails on coarse
% grids.
    if numel(log_tau) < 2 || ~(all(diff(log_tau) > 0) || all(diff(log_tau) < 0))
        error('DRTtools:InvalidPWLGrid', ['Piecewise-linear assembly needs at ' ...
            'least two strictly monotone tau_basis nodes.']);
    end
    descending = log_tau(1) > log_tau(end);
    if descending
        log_tau = fliplr(log_tau);
    end
    N = numel(log_omega);
    G_re = zeros(N, numel(log_tau));
    G_im = G_re;
    for j = 1:numel(log_tau) - 1
        a = log_tau(j);
        h = log_tau(j+1) - a;
        moments = integral(@(u) element_moments(u, log_omega, a, h), a, a + h, ...
            'ArrayValued', true, 'RelTol', 1e-10, 'AbsTol', 1e-12);
        moments = reshape(moments, N, 4);
        G_re(:, j:j+1) = G_re(:, j:j+1) + moments(:, 1:2);
        G_im(:, j:j+1) = G_im(:, j:j+1) + moments(:, 3:4);
    end
    if descending
        G_re = fliplr(G_re);
        G_im = fliplr(G_im);
    end
end


function v = element_moments(u, log_omega, a, h)
    [re, im] = debye_factors(log_omega + u);
    r = (u - a)/h;
    v = [(1 - r)*re; r*re; (1 - r)*im; r*im];
end


function [x, w] = gauss_legendre_1000()
% Golub-Welsch nodes and weights on [-1, 1]; a constant, built once.
    persistent nodes weights
    if isempty(nodes)
        k = (1:999).';
        beta = k./sqrt(4*k.^2 - 1);
        [V, D] = eig(diag(beta, 1) + diag(beta, -1), 'vector');
        [nodes, order] = sort(D);
        weights = 2*V(1, order).'.^2;
    end
    x = nodes;
    w = weights;
end


function check_positive(v, name, id)
    if ~isnumeric(v) || ~isreal(v) || ~isvector(v) || isempty(v) || ...
            ~all(isfinite(v)) || any(v <= 0)
        error(id, '%s must be a vector of finite positive numbers.', name);
    end
end
