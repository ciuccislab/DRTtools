function [gamma, tau_eval] = map_array_to_gamma(tau_eval, tau_basis, x, epsilon, rbf_type)
%MAP_ARRAY_TO_GAMMA Evaluate the DRT from its basis coefficients.
%   [GAMMA, TAU_EVAL] = MAP_ARRAY_TO_GAMMA(TAU_EVAL, TAU_BASIS, X, EPSILON,
%   RBF_TYPE) returns gamma(ln tau) [ohm] at the relaxation times TAU_EVAL
%   [s], one row per evaluation point:
%
%     gamma(u) = sum_m X(m,:) * phi(EPSILON*(u - ln TAU_BASIS(m))),  u = ln tau.
%
%   X has one row per basis node (a vector, or one column per coefficient
%   set, e.g. posterior draws). For 'Piecewise linear' the coefficients are
%   nodal values of the hat interpolant, which is zero outside
%   [min(TAU_BASIS), max(TAU_BASIS)]; EPSILON is not used. TAU_BASIS may be
%   in either order. The second output returns TAU_EVAL unchanged.
%
%   TAU_EVAL and TAU_BASIS must hold real, finite, positive times, and
%   EPSILON (for the RBF bases) must be a real finite positive scalar;
%   anything else raises DRTtools:InvalidDRTCoefficients with a message
%   that names the argument. All may be of any real numeric class; the
%   evaluation is in double.
%
%   See also FIT_DRT, DRT_KERNELS, DRT_DISPLAY.

    check_times(tau_eval, 'tau_eval');
    check_times(tau_basis, 'tau_basis');
    if isvector(x) && numel(x) == numel(tau_basis)
        x = x(:);
    end
    if ~isnumeric(x) || ~isreal(x) || size(x, 1) ~= numel(tau_basis) || ...
            any(~isfinite(x(:)))
        error('DRTtools:InvalidDRTCoefficients', ['DRT coefficients must be finite ' ...
            'and real, with one row per basis node.']);
    end
    u = log(double(tau_eval(:)));
    [u_basis, order] = sort(log(double(tau_basis(:))));
    x = double(x(order, :));

    kernel = drt_kernels(rbf_type);
    if strcmp(kernel.name, 'Piecewise linear')
        gamma = interp1(u_basis, x, u, 'linear', 0);
        gamma = reshape(gamma, numel(u), size(x, 2));
    else
        epsilon = check_number(epsilon, 'epsilon', 'DRTtools:InvalidDRTCoefficients', ...
            'a real finite positive scalar', @(v) isscalar(v) && isfinite(v) && v > 0);
        % Fine grids for narrow kernels can require 100000 rows. Bound
        % each temporary basis matrix to about 32 MB, even for a single
        % coefficient vector. Small maps keep their original evaluation.
        block = max(1, floor(4e6/numel(u_basis)));
        if numel(u) <= block
            gamma = kernel.phi(epsilon*(u - u_basis.'))*x;
        else
            gamma = zeros(numel(u), size(x, 2));
            for first = 1:block:numel(u)
                rows = first:min(first + block - 1, numel(u));
                gamma(rows, :) = kernel.phi(epsilon*(u(rows) - u_basis.'))*x;
            end
        end
    end
end


function check_times(tau, name)
% A logarithm of a complex, negative or zero time is not a relaxation time.
    if ~isnumeric(tau) || ~isreal(tau) || any(~isfinite(tau(:)) | tau(:) <= 0)
        error('DRTtools:InvalidDRTCoefficients', ['%s must hold real, finite, ' ...
            'positive relaxation times [s].'], name);
    end
end
