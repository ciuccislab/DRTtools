function values = sample_quantiles(samples, probabilities)
%SAMPLE_QUANTILES Row-wise sample quantiles, R-5 definition.
%   VALUES = SAMPLE_QUANTILES(SAMPLES, P) returns one row per row of SAMPLES
%   and one column per probability in P. The k-th smallest of N values sits
%   at probability (k - 0.5)/N (MATLAB's QUANTILE); in between the quantile
%   is linear, and outside [0.5/N, 1 - 0.5/N] it is the smallest or largest
%   value.

    sorted = sort(double(samples), 2);
    n = size(sorted, 2);
    position = min(max(n*probabilities(:).' + 0.5, 1), n);
    below = floor(position);
    fraction = position - below;
    above = ceil(position);
    values = sorted(:, below) + (sorted(:, above) - sorted(:, below)).*fraction;
end
