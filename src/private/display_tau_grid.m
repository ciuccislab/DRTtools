function tau_fine = display_tau_grid(tau_basis, epsilon, rbf_type)
%DISPLAY_TAU_GRID Fine relaxation-time grid on which gamma is drawn.
%   TAU_FINE = DISPLAY_TAU_GRID(TAU_BASIS, EPSILON, RBF_TYPE) returns
%   increasing, log-uniform times (s) covering the basis range widened on
%   each side until the outermost basis functions have decayed, with 10
%   points per mean basis interval. The widening is X_PAD/EPSILON in
%   ln(tau), capped at 3 decades, where PHI(X_PAD) = exp(-9) for the
%   exponential kernels, 1e-2 for the inverse quadratic, and X_PAD = 3 for
%   the Gaussian and piecewise linear bases.

    log_tau = log(sort(tau_basis(:)));
    step = (log_tau(end) - log_tau(1))/(numel(log_tau) - 1)/10;
    pad = min(kernel_half_width(rbf_type)/epsilon, 3*log(10));
    range = [log_tau(1) - pad, log_tau(end) + pad];
    tau_fine = exp(linspace(range(1), range(2), ceil(diff(range)/step) + 1)).';
end

function x_pad = kernel_half_width(rbf_type)
% Dimensionless half-width beyond which the basis function is negligible.
    persistent cache
    if isempty(cache)
        cache = containers.Map('KeyType', 'char', 'ValueType', 'double');
    end
    kernel = drt_kernels(rbf_type);
    if isKey(cache, kernel.name)
        x_pad = cache(kernel.name);
        return
    end
    switch kernel.name
        case {'Gaussian', 'Piecewise linear'}
            x_pad = 3;   % phi(3) = exp(-9) for the Gaussian; 2.1.1 parity
        otherwise
            if isfinite(kernel.tail_bound)
                x_pad = fzero(@(x) kernel.phi(x) - exp(-9), [0, kernel.tail_bound]);
            else
                x_pad = sqrt(99);   % algebraic tail: phi = 1e-2
            end
    end
    cache(kernel.name) = x_pad;
end
