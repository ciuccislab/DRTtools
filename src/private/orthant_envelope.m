function model = orthant_envelope(P, r, map)
%ORTHANT_ENVELOPE Set up independent rejection sampling on the positive orthant.
%   The positive MAP entries choose a Gaussian block A. Conditional on the
%   remaining coordinates u, draw A from its full Gaussian conditional.
%   Before imposing positivity on A, the log marginal of u has Hessian -H
%   (the Schur complement). Its tangent at t is a product of exponential
%   densities if all rates are positive. The log acceptance correction is
%   exactly -||C*(u-t)||^2/2, where C'*C = H. Changing A or t changes only
%   efficiency. Return [] if a usable tangent cannot be found numerically.

    model = [];
    map = map(:);
    r = r(:);
    % Work in conditional-standard-deviation units. The lower-right block
    % of this single Cholesky gives the Schur factor without a subtraction.
    if any(~isfinite(P), 'all') || any(diag(P) <= 0) || ...
            any(~isfinite(r)) || any(~isfinite(map))
        return
    end
    scale = 1./sqrt(diag(P));
    Q = (scale.*P).*scale.';
    gaussian = find(map > max(map)*1e-8);
    exponential = find(map <= max(map)*1e-8);
    order = [gaussian; exponential];
    [U, failed] = chol(Q(order, order));
    if failed
        return
    end
    a = numel(gaussian);
    R = U(1:a, 1:a);
    cross = U(1:a, a+1:end);
    C = U(a+1:end, a+1:end);
    % Center at the supplied MAP for accuracy even when the unrestricted
    % Gaussian center lies far outside the orthant. No KKT condition or
    % exact zero at the MAP is required for this expansion.
    u0 = reshape(map(exponential)./scale(exponential), [], 1);
    derivative = scale.*(P*map - r);
    mean0 = map(gaussian)./scale(gaussian);
    slope = derivative(exponential);
    if any(~isfinite(u0)) || any(~isfinite(derivative))
        return
    end
    if a > 0
        grad = R.'\derivative(gaussian);
        mean0 = mean0 - R\grad;
        slope = slope - cross.'*grad;
    end
    t = zeros(size(u0));
    rates = t;
    if ~isempty(u0)
        [t, rates] = tangent_point(C, u0, slope);
        if any(~isfinite(rates) | rates <= 0) || any(~isfinite(t))
            return
        end
    end
    if any(~isfinite(mean0))
        return
    end
    model = struct('scale', scale, 'gaussian', gaussian, ...
        'exponential', exponential, 'R', R, 'cross', cross, 'C', C, ...
        'u0', u0, 'mean0', mean0, 't', t, 'rates', rates);
end

function [t, rates] = tangent_point(C, u0, slope)
% Minimize the negative log marginal minus sum(log(t)) by damped Newton.
% At its minimum, the tangent exponential's mean equals its point of
% tangency: t .* rates = 1. An approximate minimum is sufficient, since
% acceptance uses the exact tangent and its quadratic remainder.
    curvature = sqrt(sum(C.^2, 1)).';
    t = 1./max(curvature, slope);
    for iteration = 1:80
        rates = slope + C.'*(C*(t-u0));
        residual = t.*rates - 1;
        if norm(residual, inf) < 1e-7
            return
        end
        scaled = C.*t.';
        relative = (eye(numel(t)) + scaled.'*scaled)\residual;
        direction = t.*relative;
        step = min(1, 0.99/max([0; relative]));
        % Armijo using objective differences, without subtracting two
        % large objective values. The fraction-to-boundary step keeps t>0.
        linear = rates.'*direction;
        quadratic = sum((C*direction).^2)/2;
        descent = residual.'*relative;
        while step > eps
            change = -step*linear + step^2*quadratic - sum(log1p(-step*relative));
            if change <= -1e-4*step*descent
                break
            end
            step = step/2;
        end
        if step <= eps
            return
        end
        t = t - step*direction;
    end
    rates = slope + C.'*(C*(t-u0));
end
