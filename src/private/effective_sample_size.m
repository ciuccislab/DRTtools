function ess = effective_sample_size(samples, chains)
%EFFECTIVE_SAMPLE_SIZE Effective sample size of each row, over one or more chains.
%   ESS = EFFECTIVE_SAMPLE_SIZE(SAMPLES) treats the columns as successive
%   draws of one chain. ESS = N/tau with the integrated autocorrelation time
%   tau = -1 + 2*sum(P_k), where P_k = rho(2k) + rho(2k+1) are adjacent
%   autocorrelation pairs, summed up to the first nonpositive pair and made
%   nonincreasing (Geyer's initial monotone sequence).
%
%   ESS = EFFECTIVE_SAMPLE_SIZE(SAMPLES, CHAINS) splits the columns into
%   CHAINS consecutive blocks of equal length, one per chain, and combines
%   them as in Vehtari et al. (2021): with W the mean within-chain variance
%   and var+ = (n-1)/n*W + B/n (B/n the variance of the chain means),
%   rho(t) = 1 - (W - mean of the chain autocovariances at lag t)/var+, and
%   ESS = CHAINS*n/tau. Chains that disagree inflate var+ and lower the ESS.
%   With one chain this is the single-chain estimate.
%
%   Rows that are constant to roundoff get ESS = 1: a chain that never moved
%   carries one draw's worth of information, so a frozen chain cannot pass
%   for a well-mixed one. Rows that are identically zero by construction (no
%   basis support) must be dropped by the caller. ESS measures Monte Carlo
%   precision; see SPLIT_RHAT for convergence.

    if nargin < 2
        chains = 1;
    end
    [rows, total] = size(samples);
    n = floor(total/chains);
    x = double(samples(:, 1:n*chains));
    scale = max(abs(x), [], 2);
    scale(scale == 0) = 1;
    x = x./scale;                       % ESS is scale-free; avoids overflow
    x = reshape(x, rows, n, chains);
    means = mean(x, 2);                 % rows x 1 x chains
    centred = x - means;
    acov = zeros(rows, n, chains);
    for c = 1:chains
        spectrum = fft(centred(:, :, c), 2^nextpow2(2*n - 1), 2);
        a = real(ifft(spectrum.*conj(spectrum), [], 2));
        acov(:, :, c) = a(:, 1:n)/n;
    end
    mean_acov = mean(acov, 3);
    W = mean_acov(:, 1)*n/(n - 1);      % mean within-chain variance
    if chains > 1
        B_over_n = var(reshape(means, rows, chains), 0, 2);
    else
        B_over_n = zeros(rows, 1);
    end
    var_plus = (n - 1)/n*W + B_over_n;
    constant = var_plus <= eps^2;
    var_plus(constant) = 1;
    rho = 1 - (W - mean_acov)./var_plus;
    m = 2*floor(n/2);
    pairs = rho(:, 1:2:m-1) + rho(:, 2:2:m);
    initial = cumprod(pairs > 0, 2);
    tau = -1 + 2*sum(cummin(pairs, 2).*initial, 2);
    ess = max(1, chains*n./max(tau, 1));
    ess(constant) = 1;
end
