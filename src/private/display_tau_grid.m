function tau_fine = display_tau_grid(tau_basis, epsilon, rbf_type)
%DISPLAY_TAU_GRID Fine relaxation-time grid on which gamma is drawn.
%   TAU_FINE = DISPLAY_TAU_GRID(TAU_BASIS, EPSILON, RBF_TYPE) returns
%   increasing times (s) covering the basis range widened on
%   each side until the outermost basis functions have decayed, with 10
%   points per mean basis interval. The widening is X_PAD/EPSILON in
%   ln(tau), capped at 3 decades, where PHI(X_PAD) = exp(-9) for the
%   exponential kernels, 1e-2 for the inverse quadratic, and X_PAD = 3 for
%   the Gaussian and piecewise linear bases.
%   For smooth and cusped RBFs use at least five intervals per FWHM
%   on a uniform log grid, up to 100000 points. For piecewise linear
%   gamma the grid also contains every knot, including on uneven grids.
%   Narrow C0 Matern kernels retain their centres and use 12 intervals
%   per FWHM. Above the uniform limit, sample both flanks of each cusp
%   instead, with at most 148000 extra samples plus the two endpoints.
%   If an explicit grid leaves fewer than three samples per flank,
%   keep the capped uniform grid and the centres.

    tau = sort(double(tau_basis(:)));
    log_tau = log(tau);
    kernel = drt_kernels(rbf_type);
    pwl = strcmp(kernel.name, 'Piecewise linear');
    step = (log_tau(end) - log_tau(1))/(numel(log_tau) - 1)/10;
    cusp = strcmp(kernel.name, 'C0 Matern') && kernel.fwhm/epsilon < 5*step;
    if cusp
        step = min(step, kernel.fwhm/epsilon/12);
    elseif ~pwl
        step = min(step, kernel.fwhm/epsilon/5);
    end
    pad = min(kernel_half_width(kernel)/epsilon, 3*log(10));
    range = [log_tau(1) - pad, log_tau(end) + pad];
    count = ceil(diff(range)/step) + 1;
    limit = 100000;
    flank = 0;
    if cusp && count > limit
        % Allow 37 points per side for up to 2000 basis nodes. Larger
        % explicit grids share that budget. If even the two tail points
        % and one interior point do not fit, keep the capped uniform grid.
        flank = min(37, floor(74000/numel(tau)));
    end
    if flank >= 3
        warning('DRTtools:DisplayGridCapped', ['The uniform display grid would ' ...
            'need %g points (limit %d). Sampling up to %d points on each ' ...
            'side of each C0 Matern centre. Check narrow peak areas.'], ...
            count, limit, flank);
        % For exp(-x), trapezoidal error on a short interval of width h
        % scales as exp(-x)*h^3. Equal steps in exp(-x/3) therefore keep
        % the error nearly constant. At x = 14 the peak has fallen below
        % 1e-6. Continue to the kernel tail bound before spanning long gaps.
        n = flank - 1;
        x = [-3*log1p(-(1:n-1)/n), 14, kernel.tail_bound];
        u = log_tau + [-x, x]/epsilon;
        u = u(u > range(1) & u < range(2));
        tau_fine = exp([range(:); u(:)]);
    else
        if count > limit
            warning('DRTtools:DisplayGridCapped', ['The display grid would need %g ' ...
                'points. Using %d uniform samples may miss narrow peaks. Check the ' ...
                'fitted coefficients and basis widths.'], count, limit);
            count = limit;
        end
        tau_fine = exp(linspace(range(1), range(2), count)).';
    end
    if pwl
        % A uniform grid can step over both sides of a narrow hat. Retain
        % the actual knot times, plus a zero just outside each end so that
        % trapz does not extend a nonzero end value into the padding.
        ends = log_tau([1, end]);
        outside = exp(ends + [-1; 1].*(8*eps(max(1, abs(ends)))));
        joined = [tau; outside; tau_fine];
    elseif cusp
        joined = [tau; tau_fine];
    elseif any(diff(log(tau_fine)) <= 0)
        % Adjacent log times can round to the same double on a narrow band.
        joined = tau_fine;
    else
        return
    end
    % Keep log-times distinct for interpolation in DRT_DIAGNOSTICS.
    [~, first] = unique(log(joined), 'first');
    tau_fine = joined(first);
end

function x_pad = kernel_half_width(kernel)
% Dimensionless half-width beyond which the basis function is negligible.
    persistent cache
    if isempty(cache)
        cache = containers.Map('KeyType', 'char', 'ValueType', 'double');
    end
    if isKey(cache, kernel.name)
        x_pad = cache(kernel.name);
        return
    end
    switch kernel.name
        case {'Gaussian', 'Piecewise linear'}
            x_pad = 3;   % phi(3) = exp(-9) for the Gaussian
        otherwise
            if isfinite(kernel.tail_bound)
                x_pad = fzero(@(x) kernel.phi(x) - exp(-9), [0, kernel.tail_bound]);
            else
                x_pad = sqrt(99);   % algebraic tail: phi = 1e-2
            end
    end
    cache(kernel.name) = x_pad;
end
