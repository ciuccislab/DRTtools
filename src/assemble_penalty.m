function M = assemble_penalty(tau_basis, epsilon, rbf_type, order)
%ASSEMBLE_PENALTY L2 penalty matrix of a derivative of the DRT.
%   M = ASSEMBLE_PENALTY(TAU_BASIS, EPSILON, RBF_TYPE, ORDER) returns the
%   (2+N_tau) x (2+N_tau) matrix M such that, for the coefficients
%   x = [L; R_inf; gamma_1..gamma_N],
%
%     x'*M*x = int (d^k gamma / du^k)^2 du,   u = ln(tau/1 s), k = ORDER,
%
%   with ORDER 0, 1 or 2. Rows and columns 1-2 (L, R_inf) are zero.
%
%   RBF bases, gamma(u) = sum_m x_m phi(EPSILON*(u - ln tau_m)), are
%   integrated over the whole line. Orders 0, 1 and 2 all use the
%   closed-form inner products ip0, ip1 and ip2 of DRT_KERNELS. On a grid
%   uniform in ln(tau) the Gram matrix is Toeplitz and only its first
%   column is evaluated. M is full.
%
%   Piecewise-linear bases (hats on the nodes ln TAU_BASIS, element widths
%   h_j) give exact sparse finite-element matrices; EPSILON is not used:
%     order 0  exact hat mass matrix, h_j/6*[2 1; 1 2] per element;
%     order 1  stiffness, x'*M*x = sum_j (x_j+1 - x_j)^2 / h_j;
%     order 2  gamma'' of the hat interpolant is a sum of Dirac deltas, so
%              its L2 norm does not exist. M is the discrete 2nd difference
%              s_i = (x_i+1 - x_i)/h_i - (x_i - x_i-1)/h_i-1 (the slope
%              jump at interior node i), scaled as
%                x'*M*x = sum_i 2*s_i^2/(h_i-1 + h_i),
%              i.e. the midpoint rule for int gamma''^2 on the dual cell
%              (h_i-1 + h_i)/2 of node i, with gamma'' = 2*s_i/(h_i-1 + h_i).
%              On a uniform grid this is sum (x_i+1 - 2x_i + x_i-1)^2 / h^3,
%              which, like orders 0 and 1, does not depend on the grid
%              density. Quadratics in u give the exact value on the dual
%              cells; constants and linear functions are its null space.
%
%   The C0 Matern cusp has no square-integrable 2nd derivative, so order 2
%   is rejected for it (DRTtools:InvalidSecondOrderPenalty).
%
%   TAU_BASIS, EPSILON and ORDER may be of any real numeric class; they are
%   used as double. Complex values are refused.
%
%   See also DRT_KERNELS, ASSEMBLE_A, COMPUTE_EPSILON.

    if ~isnumeric(tau_basis) || ~isreal(tau_basis) || ~isvector(tau_basis) || ...
            numel(tau_basis) < 2 || ~all(isfinite(tau_basis)) || any(tau_basis <= 0)
        error('DRTtools:InvalidPenaltyTauGrid', ...
            'tau_basis must hold at least two finite positive nodes.');
    end
    u = log(double(tau_basis(:)));
    if ~(all(diff(u) > 0) || all(diff(u) < 0))
        error('DRTtools:InvalidPenaltyTauGrid', 'tau_basis must be strictly monotone.');
    end
    epsilon = check_number(epsilon, 'epsilon', 'DRTtools:InvalidEpsilon', ...
        'a real finite positive scalar', @(v) isscalar(v) && isfinite(v) && v > 0);
    if ~isfinite(epsilon*(max(u) - min(u)))
        error('DRTtools:InvalidKernelInput', ['epsilon times the ln(tau) span is not ' ...
            'finite; reduce epsilon or the grid range.']);
    end
    kernel = drt_kernels(rbf_type);
    order = check_number(order, 'order', 'DRTtools:InvalidPenaltyOrder', '0, 1 or 2', ...
        @(v) isscalar(v) && any(v == 0:2));
    if ~any(order == kernel.orders)
        error('DRTtools:InvalidSecondOrderPenalty', ['The 2nd-order penalty is not ' ...
            'defined for the %s basis: its cusp makes the 2nd derivative a Dirac ' ...
            'delta. Use order 0 or 1.'], kernel.name);
    end

    if strcmp(kernel.name, 'Piecewise linear')
        block = pwl_block(abs(diff(u)), order);
    else
        switch order
            case 0
                gram = @(b) kernel.ip0(b)/epsilon;
            case 1
                gram = @(b) epsilon*kernel.ip1(b);
            case 2
                gram = @(b) epsilon^3*kernel.ip2(b);
        end
        block = rbf_block(u, epsilon, gram);
    end
    M = blkdiag(zeros(2), block);
end


function block = rbf_block(u, epsilon, gram)
% Entries depend only on b = epsilon*|u_n - u_m|. On a grid uniform in u
% (to round-off, as in 2.0.10) the matrix is Toeplitz.
    N = numel(u);
    step = (u(end) - u(1))/(N - 1);
    if max(abs(u - (u(1) + (0:N-1).'*step))) <= 16*eps(max(1, max(abs(u))))
        block = toeplitz(gram(epsilon*abs(u - u(1))));
    else
        [b, ~, index] = unique(epsilon*abs(u - u.'));
        values = gram(b);
        block = reshape(values(index), N, N);
    end
end


function block = pwl_block(h, order)
% Element matrices of the hats; h holds the N-1 element widths.
    N = numel(h) + 1;
    e = (1:N-1).';
    switch order
        case 0
            block = sparse([e; e+1; e; e+1], [e; e+1; e+1; e], [h/3; h/3; h/6; h/6], N, N);
        case 1
            block = sparse([e; e+1; e; e+1], [e; e+1; e+1; e], [1./h; 1./h; -1./h; -1./h], N, N);
        case 2
            i = (1:N-2).';
            w = sqrt(2./(h(i) + h(i+1)));
            D = sparse([i; i; i], [i; i+1; i+2], ...
                [w./h(i); -w.*(1./h(i) + 1./h(i+1)); w./h(i+1)], N-2, N);
            block = D.'*D;
    end
end
