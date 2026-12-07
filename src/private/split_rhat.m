function rhat = split_rhat(samples, chains)
%SPLIT_RHAT Rank-normalized split R-hat of each row (Vehtari et al. 2021).
%   RHAT = SPLIT_RHAT(SAMPLES, CHAINS) splits the columns into CHAINS
%   consecutive blocks of equal length, one per chain, and each chain into
%   halves. The draws of a row are replaced by normal scores of their ranks
%   over all chains, z = Phi^-1((rank - 3/8)/(N + 1/4)), and
%     R-hat = sqrt(var+/W),   var+ = (h-1)/h*W + B/h,
%   with W the mean within-half variance, B/h the variance of the half
%   means and h the half length. The same is computed on the ranks of
%   |x - median(x)| (folded), which detects chains that differ in spread;
%   RHAT is the larger of the two. Values near 1 mean the halves agree;
%   above 1.01 the chains have not mixed, as recommended by Vehtari et al.
%
%   A row that is the same constant in every draw gets RHAT = 1 (it carries
%   no information about mixing; EFFECTIVE_SAMPLE_SIZE gives it ESS = 1). A
%   row constant within every half but not across them gets Inf: the halves
%   are stuck at different values. Fewer than 4 draws per chain give NaN.

    [rows, total] = size(samples);
    h = floor(floor(total/chains)/2);
    if h < 2
        rhat = nan(rows, 1);
        return
    end
    n = floor(total/chains);
    x = double(samples(:, 1:n*chains));
    x = reshape(x, rows, n, chains);
    % halves: first and last h draws of each chain (the middle draw of an odd
    % chain is dropped)
    halves = cat(3, x(:, 1:h, :), x(:, n-h+1:n, :));
    halves = reshape(halves, rows, 2*h*chains);
    bulk = rhat_of(normal_scores(halves), h);
    folded = rhat_of(normal_scores(abs(halves - median(halves, 2))), h);
    rhat = max(bulk, folded);
end


function r = rhat_of(z, h)
% R-hat of the rows of Z, whose columns are 2*chains halves of length H.
    [rows, total] = size(z);
    K = total/h;                         % 2*chains >= 2 halves
    z = reshape(z, rows, h, K);
    means = reshape(mean(z, 2), rows, K);
    W = mean(reshape(var(z, 0, 2), rows, K), 2);
    B_over_h = var(means, 0, 2);
    var_plus = (h - 1)/h*W + B_over_h;
    r = sqrt(var_plus./W);
    % normal scores are of order 1; variances below 1e-20 are round-off of
    % identical values
    no_within = W <= 1e-20;
    r(no_within & B_over_h > 1e-20) = Inf;
    r(no_within & B_over_h <= 1e-20) = 1;
end


function z = normal_scores(x)
% Normal scores of the ranks of each row of X; ties get the mean rank.
    [rows, total] = size(x);
    z = zeros(rows, total);
    for i = 1:rows
        [sorted, order] = sort(x(i, :));
        ranks = zeros(1, total);
        ranks(order) = 1:total;
        % average the ranks of tied values
        [~, first, group] = unique(sorted, 'stable');
        last = [first(2:end) - 1; total];
        mean_rank = (first + last)/2;
        ranks(order) = mean_rank(group);
        p = (ranks - 3/8)/(total + 1/4);
        z(i, :) = -sqrt(2)*erfcinv(2*p);
    end
end
