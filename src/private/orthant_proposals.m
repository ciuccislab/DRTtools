function [X, indices] = orthant_proposals(model, count)
%ORTHANT_PROPOSALS Generate COUNT independent envelope proposals.
%   X contains exactly the accepted proposals. INDICES gives their positions
%   among the COUNT proposals, in order. Can also be used as a fixed-work
%   pilot to estimate the envelope efficiency before sampling.

    n = numel(model.rates);
    u = -log(rand(n, count))./model.rates;
    % Draw Gaussian coordinates given u using their unrestricted conditional.
    % A negative coordinate rejects the entire candidate.
    a = numel(model.gaussian);
    y = zeros(a, count);
    if a > 0
        y = model.mean0 + model.R\(randn(a, count) - model.cross*(u-model.u0));
    end
    % A Cholesky squared norm keeps log acceptance nonpositive even when
    % the precision is ill conditioned.
    log_weight = -0.5*sum((model.C*(u-model.t)).^2, 1);
    if any(~isfinite(u), 'all') || any(~isfinite(y), 'all') || any(isnan(log_weight))
        error('DRTtools:RejectionNumericalFailure', ...
            'An orthant proposal exceeds the numerical range in scaled coordinates.');
    end
    indices = find(all(y >= 0, 1) & log(rand(1, count)) < log_weight);
    X = zeros(numel(model.scale), numel(indices));
    X(model.gaussian, :) = y(:, indices);
    X(model.exponential, :) = u(:, indices);
    X = model.scale.*X;
    if any(~isfinite(X), 'all')
        error('DRTtools:RejectionNumericalFailure', ...
            'An accepted draw exceeds the numerical range in physical coordinates.');
    end
end
