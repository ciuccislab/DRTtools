function [post, draws] = sample_drt_posterior(fit, opts)
%SAMPLE_DRT_POSTERIOR Bayesian credible bands of the DRT.
%   POST = SAMPLE_DRT_POSTERIOR(FIT, OPTS) samples the posterior of the DRT
%   coefficients of a FIT_DRT result with L and R_inf held fixed at their
%   MAP values FIT.x(1:2),
%
%     p(g | Z, x_F) ~ exp(-g'*P_SS*g/2 + r'*g),   g = gamma >= 0,
%     r = P(S,:)*m - P(S,F)*x_F,
%
%   with P = FIT.posterior_precision, m = FIT.posterior_mean (the joint
%   unconstrained mean), S the fitted gamma entries and F the fitted entries
%   among L and R_inf, by independent rejection sampling or exact HMC. This is
%   the exact Gaussian conditional given x_F = FIT.x(F); slicing
%   m(S) instead would condition on the unconstrained R_inf, not the MAP.
%   L and R_inf are never sampled: basis functions faster than the measured
%   window act as a series resistance, and sampling R_inf with them drains
%   R_inf into a spurious fast plateau. Each retained draw is mapped to
%   gamma on FIT.tau_fine, and the bands are pointwise quantiles of these
%   functions (quantiles of the coefficients, mapped afterwards, are not
%   quantiles of gamma).
%
%   The default sampler tries an orthant rejection envelope on 256 pilot
%   proposals. With at least 8 hits it draws independent posterior samples.
%   Otherwise a second pilot of 16384 proposals estimates the acceptance
%   rate, and rejection is used as well if the run would need at most 2e7
%   proposals (with at least 8 hits; about a minute): on the grids extended
%   past the data at small lambda the acceptance can be well below 8 of 256
%   and still give a converged band in seconds, where HMC bounces for
%   minutes. Otherwise it runs reflected HMC with interior starts and random
%   travel time in (0, pi/2). The pilots are discarded before
%   drawing any chains, and their random stream is fixed, so the choice is a
%   property of the fit and total_draws.
%
%   OPTS fields (all optional):
%     sampler               'auto' (default), 'rejection', or 'hmc'
%     total_draws           transitions over all chains, 4000 to 40000
%                           (default 20000), split evenly over the chains
%     burn_in               transitions discarded over all chains, split
%                           evenly over them (default half); each chain
%                           keeps at least 50. Rejection draws are
%                           independent from the first one, so the
%                           rejection sampler draws only the total_draws -
%                           burn_in retained draws
%     chains                number of chains, 1 to 8 (default 4)
%     max_reflections       reflections allowed per trajectory, 100 to 1e6
%                           (default 10000); a trajectory that reaches it is
%                           a self-transition (DRTtools:HMCReflectionLimit)
%     interval_probability  probability inside the band (default 0.99)
%     seed, generator       RNG seed and generator (default 0, 'twister').
%                           The caller's RNG state is restored afterwards.
%     progress_fn           [] or a function handle called as
%                           PROGRESS_FN(DONE, TOTAL, MESSAGE) about 20
%                           times during sampling; returning true cancels
%                           with DRTtools:OperationCancelled
%   FIT that is not a FIT_DRT result struct, or a progress_fn that is not a
%   function handle, raises DRTtools:InvalidSamplingOptions.
%
%   POST fields:
%     tau_fine                           the grid of the bands [s]
%     gamma_mean_fine                    posterior mean of gamma [ohm]
%     gamma_lower_fine, gamma_upper_fine pointwise R-5 quantiles at
%                                        (1 -/+ interval_probability)/2
%     gamma_mean_measurement, gamma_lower_measurement, gamma_upper_measurement
%                  the same at tau = 1/(2*pi*FIT.freq), for EXPORT_DRT
%     ess_min      smallest effective sample size over the sampled
%                  coefficients and the gamma grid nodes the sampled basis
%                  functions reach (a coefficient that never moved counts
%                  as 1)
%     rhat_max     largest rank-normalized split R-hat over the same
%                  quantities (Vehtari et al. 2021); 1.01 or less means the
%                  chains agree
%     acceptance_rate    fraction of the retained transitions that moved
%     sampler            selected method, 'rejection' or 'hmc'
%     proposal_acceptance_rate  accepted / proposed for rejection (excluding
%                        pilot); NaN for HMC
%     capped_transitions HMC trajectories that reached max_reflections
%     draws_used   retained draws; seed, total_draws, burn_in, chains,
%                  max_reflections, interval_probability: the options used
%
%   [POST, DRAWS] = SAMPLE_DRT_POSTERIOR(...) also returns the retained draws
%   of x, one column each, chain after chain: the fitted L and R_inf rows
%   are constant at FIT.x, and the rows of entries not fitted are zero.
%
%   Warns DRTtools:HMCNotConverged when rhat_max exceeds 1.05 (the band is
%   then not reliable), and DRTtools:LowEffectiveTailSupport when fewer than
%   10 effective draws fall in each tail of the band; raise total_draws
%   then. Errors with DRTtools:UncertaintyUnavailable when FIT has no
%   posterior. DRTtools:HMCChainStuck reports a stalled chain: more than
%   half of the first 100 HMC trajectories capped, fewer than 5 of the
%   first 100 transitions (rejection: draws) moved, no retained transition
%   moved, or rejection sampling failed to obtain a draw in 65536
%   consecutive proposals.
%
%   See also FIT_DRT, HMC_EXACT.

    if nargin < 1
        fit = [];
    end
    if nargin < 2
        opts = [];
    end
    opts = check_options(opts, struct('total_draws', 20000, 'burn_in', [], ...
        'interval_probability', 0.99, 'seed', 0, 'generator', 'twister', ...
        'progress_fn', [], 'chains', 4, 'max_reflections', 10000, 'sampler', 'auto'), ...
        'sample_drt_posterior');
    sampler = opts.sampler;
    if ~((ischar(sampler) && isrow(sampler)) || ...
            (isstring(sampler) && isscalar(sampler) && ~ismissing(sampler))) || ...
            ~any(strcmp(sampler, {'auto', 'rejection', 'hmc'}))
        error('DRTtools:InvalidSamplingOptions', ...
            'sampler must be ''auto'', ''rejection'', or ''hmc''.');
    end
    sampler = char(sampler);
    needed = {'freq', 'x', 'active', 'epsilon', 'rbf_type', 'tau_basis', 'tau_fine', ...
        'posterior_precision', 'posterior_mean', 'uncertainty_available'};
    if ~(isstruct(fit) && isscalar(fit) && all(isfield(fit, needed)))
        error('DRTtools:InvalidSamplingOptions', ['fit must be a result struct of ' ...
            'fit_drt, with the fields %s.'], strjoin(needed, ', '));
    end
    check_progress_fn(opts.progress_fn, 'DRTtools:InvalidSamplingOptions');
    n = opts.total_draws;
    if isempty(opts.burn_in)
        opts.burn_in = floor(n/2);
    end
    tail = (1 - opts.interval_probability)/2;
    count = @(v) isnumeric(v) && isscalar(v) && isreal(v) && v >= 0 && v == fix(v);
    if ~count(n) || n < 4000 || n > 40000 || ~count(opts.burn_in) || ...
            opts.burn_in >= n || ~isscalar(tail) || ~(tail > 0 && tail < 0.5)
        error('DRTtools:InvalidSamplingOptions', ['total_draws must be an ' ...
            'integer from 4000 to 40000, burn_in an integer below it, and ' ...
            'interval_probability in (0, 1).']);
    end
    if ~count(opts.chains) || opts.chains < 1 || opts.chains > 8 || ...
            ~count(opts.max_reflections) || opts.max_reflections < 100 || ...
            opts.max_reflections > 1e6
        error('DRTtools:InvalidSamplingOptions', ['chains must be an integer from ' ...
            '1 to 8 and max_reflections an integer from 100 to 1e6.']);
    end
    M = double(opts.chains);
    n = double(n);
    opts.burn_in = double(opts.burn_in);
    % total_draws and burn_in are split evenly over the chains
    chain_length = floor(n/M) + ((1:M) <= mod(n, M));
    chain_burn = floor(opts.burn_in/M) + ((1:M) <= mod(opts.burn_in, M));
    if any(chain_length - chain_burn < 50)
        error('DRTtools:InvalidSamplingOptions', ['burn_in must leave at least ' ...
            '50 retained transitions in each of the %d chains.'], M);
    end
    if ~fit.uncertainty_available
        error('DRTtools:UncertaintyUnavailable', ['The fit has no posterior ' ...
            '(undefined noise scale); credible bands are unavailable.']);
    end

    % Sampled gamma coefficients S; L and R_inf (F) fixed at the MAP.
    index = (1:numel(fit.x)).';
    S = find(fit.active(:) & index >= 3);
    F = find(fit.active(:) & index <= 2);
    x_F = fit.x(F);
    P = fit.posterior_precision;
    P_SS = (P(S, S) + P(S, S).')/2;
    % Exact conditional linear term P_SS*mu_{S|F}: with P*m = C'*d/sigma^2,
    % this is (A_S'*(b - A_F*x_F))/sigma^2 (the penalty does not couple
    % gamma to L or R_inf).
    r = P(S, :)*fit.posterior_mean - P(S, F)*x_F;
    d = numel(S);
    caller = rng;
    restore = onCleanup(@() rng(caller));
    model = [];
    if ~strcmp(sampler, 'hmc')
        model = orthant_envelope(P_SS, r, fit.x(S));
        if strcmp(sampler, 'auto')
            sampler = 'hmc';
            % A fixed pilot makes the choice a property of the fit. The RNG
            % is seeded again afterwards, so the pilot does not change the
            % random stream of the chains.
            rng(0, 'combRecursive');
            if ~isempty(model)
                try
                    if size(orthant_proposals(model, 256), 2) >= 8 || ...
                            rejection_affordable(model, n)
                        sampler = 'rejection';
                    end
                catch ME
                    if ~strcmp(ME.identifier, 'DRTtools:RejectionNumericalFailure')
                        rethrow(ME);
                    end
                    % This fit cannot use the envelope at working precision.
                end
            end
        elseif isempty(model)
            error('DRTtools:RejectionEnvelopeUnavailable', ...
                'Could not construct the orthant proposal. Use sampler = ''auto'' or ''hmc''.');
        end
    end
    rng(opts.seed, opts.generator);
    use_hmc = strcmp(sampler, 'hmc');
    if use_hmc
        % The HMC starts and random stream depend only on seed and generator.
        % If units spoil the direct factorization, equilibrate the matrix.
        [R, failed] = chol(P_SS);
        if failed
            scale = 1./sqrt(diag(P_SS));
            [R, failed] = chol(scale.*P_SS.*scale.');
            if failed
                error('DRTtools:HMCPrecisionFailure', ...
                    'The conditional precision is not numerically positive definite.');
            end
            R = R./scale.';
        end
        sd = sqrt(sum((R\eye(d)).^2, 2));
        spread = sd;
        if max(fit.x(S)) > 0
            spread = min(sd, max(fit.x(S)));
        end
        x0 = repmat(fit.x(S) + 0.1*sd, 1, M);
        for c = 2:M
            x0(:, c) = x0(:, c) + spread.*abs(randn(d, 1));
        end
    end

    proposed = 0;
    draws_S = cell(1, M);
    accepted = cell(1, M);
    capped = 0;
    done = 0;
    progress_step = ceil(n/20);
    next_progress = progress_step;
    for c = 1:M
        progress = [];
        if ~isempty(opts.progress_fn)
            progress = @notify_progress;
        end
        kept = chain_burn(c)+1:chain_length(c);
        if use_hmc
            try
                [X, ~, stats] = HMC_exact(eye(d), zeros(d, 1), P_SS, r, false, ...
                    chain_length(c), x0(:, c), opts.max_reflections, progress, 100, true);
            catch ME
                if strcmp(ME.identifier, 'DRTtools:HMCChainStuck')
                    stuck_error(fit, sprintf('Chain %d: %s', c, ME.message), opts.max_reflections);
                end
                rethrow(ME);
            end
            moved = stats.accepted;
            capped = capped + stats.capped;
            if ~any(moved(kept))
                stuck_error(fit, sprintf('None of the %d retained HMC transitions of chain %d moved.', ...
                    numel(kept), c), opts.max_reflections);
            end
        else
            % Rejection draws are independent from the first one: draw only
            % the retained ones. Progress is scaled to the chain length.
            retained = numel(kept);
            if ~isempty(progress)
                progress = @(i, ~) notify_progress(floor(i*chain_length(c)/retained));
            end
            [X, attempts] = sample_orthant_rejection(model, retained, progress);
            kept = 1:retained;
            proposed = proposed + attempts;
            moved = [any(X(:, 1) ~= fit.x(S)), any(diff(X, 1, 2) ~= 0, 1)];
            % A chain may hold only 50 draws; this check also covers the
            % one that some retained draw moved.
            if nnz(moved(1:min(100, end))) < 5
                error('DRTtools:HMCChainStuck', ...
                    'Rejection chain %d produced repeated draws at numerical precision.', c);
            end
        end
        draws_S{c} = X(:, kept);
        accepted{c} = moved(kept);
        if ~isempty(opts.progress_fn)
            notify_progress(chain_length(c));
        end
        done = done + chain_length(c);
    end
    clear X restore
    kept_counts = cellfun(@(D) size(D, 2), draws_S);
    total_kept = sum(kept_counts);
    draws = zeros(numel(fit.x), total_kept);
    draws(S, :) = [draws_S{:}];
    draws(F, :) = repmat(x_F, 1, total_kept);
    acceptance = mean([accepted{:}]);
    proposal_acceptance = NaN;
    if ~use_hmc
        proposal_acceptance = (n - opts.burn_in)/proposed;
    end
    % Columns for the diagnostics: the first min(kept) draws of each chain,
    % so that every chain has the same length.
    offsets = [0, cumsum(kept_counts(1:end-1))];
    diagnostic = reshape(offsets + (1:min(kept_counts)).', 1, []);

    % Map every draw to gamma(tau) before taking quantiles, in row blocks to
    % bound the memory: the display grid, then tau = 1/(2*pi*f) at the
    % measured frequencies (for the export).
    n_fine = numel(fit.tau_fine);
    tau = [fit.tau_fine(:); 1./(2*pi*fit.freq(:))];
    [mu, lower, upper] = deal(zeros(size(tau)));
    [ess_fine, rhat_fine] = deal(zeros(n_fine, 1));
    % Compute support in the same blocks. Keeping the whole map of the
    % unit vectors would require n_fine times d doubles on a refined grid.
    unit = zeros(numel(fit.x) - 2, d);
    unit(sub2ind(size(unit), S.' - 2, 1:d)) = 1;
    support = zeros(n_fine, 1);
    for first = 1:100:numel(tau)
        rows = first:min(first + 99, numel(tau));
        G = map_array_to_gamma(tau(rows), fit.tau_basis, draws(3:end, :), ...
            fit.epsilon, fit.rbf_type);
        q = sample_quantiles(G, [tail, 1 - tail]);
        mu(rows) = mean(G, 2);
        lower(rows) = q(:, 1);
        upper(rows) = q(:, 2);
        on_fine = rows <= n_fine;
        ess_fine(rows(on_fine)) = effective_sample_size(G(on_fine, diagnostic), M);
        rhat_fine(rows(on_fine)) = split_rhat(G(on_fine, diagnostic), M);
        if any(on_fine)
            fine_rows = rows(on_fine);
            support(fine_rows) = max(abs(map_array_to_gamma(tau(fine_rows), ...
                fit.tau_basis, unit, fit.epsilon, fit.rbf_type)), [], 2);
        end
    end
    % ESS and R-hat over the sampled coefficients and the grid nodes the
    % sampled basis functions reach. Nodes without support (Gaussian tails
    % below eps of the peak weight, PWL outside tau_basis) are zero in every
    % draw and are left out; a coefficient that never moved keeps ESS = 1.
    reached = support > eps*max(support);
    ess = [effective_sample_size(draws(S, diagnostic), M); ess_fine(reached)];
    rhat = [split_rhat(draws(S, diagnostic), M); rhat_fine(reached)];
    rhat_max = max(rhat);
    if rhat_max > 1.05
        warning('DRTtools:HMCNotConverged', ['The %d %s chains have not mixed: ' ...
            'the largest split R-hat is %.3g (above 1.05; 1.01 is the target). ' ...
            'Interpret the band with caution and increase total_draws.'], M, sampler, rhat_max);
    end
    if min(ess)*tail < 10
        warning('DRTtools:LowEffectiveTailSupport', ['The minimum effective ' ...
            'sample size is %.0f, i.e. %.1f effective draws per %.3g%% tail: ' ...
            'the band edges carry large Monte Carlo error. Increase ' ...
            'total_draws.'], min(ess), min(ess)*tail, 100*tail);
    end

    shape = size(fit.tau_fine);
    fine = 1:n_fine;
    meas = n_fine+1:numel(tau);
    post = struct('tau_fine', fit.tau_fine, 'gamma_mean_fine', reshape(mu(fine), shape), ...
        'gamma_lower_fine', reshape(lower(fine), shape), ...
        'gamma_upper_fine', reshape(upper(fine), shape), ...
        'gamma_mean_measurement', mu(meas), 'gamma_lower_measurement', lower(meas), ...
        'gamma_upper_measurement', upper(meas), 'ess_min', min(ess), ...
        'draws_used', size(draws, 2), 'seed', opts.seed, 'total_draws', n, ...
        'burn_in', opts.burn_in, 'interval_probability', opts.interval_probability, ...
        'chains', M, 'rhat_max', rhat_max, 'acceptance_rate', acceptance, ...
        'sampler', sampler, 'proposal_acceptance_rate', proposal_acceptance, ...
        'capped_transitions', capped, 'max_reflections', double(opts.max_reflections));

    function notify_progress(i, ~)
        % Local chain checkpoints can straddle a global progress interval
        % when total_draws does not divide evenly among the chains.
        while next_progress <= done + i
            report_progress(opts.progress_fn, next_progress, n, ...
                sprintf('transition %d/%d, chain %d/%d', next_progress, n, c, M));
            if next_progress == n
                next_progress = Inf;
            else
                next_progress = min(n, next_progress + progress_step);
            end
        end
    end
end

function stuck_error(fit, detail, max_reflections)
% An HMC chain (almost) never moved: report the settings that cause it.
    error('DRTtools:HMCChainStuck', ['%s The credible band would collapse ' ...
        'onto the MAP. At lambda = %g with the %s basis (epsilon = %g), most ' ...
        'coefficients sit on gamma = 0 and the trajectories bounce between ' ...
        'nearly parallel walls until the limit of %d reflections; this is ' ...
        'typical of sharp, single-arc or noise-free spectra. Use a larger ' ...
        'lambda (such spectra can need lambda near 1; cross-validation may ' ...
        'choose a smaller one), a narrower basis (larger epsilon), or a ' ...
        'larger max_reflections (slower), or try sampler = ''rejection'' for the ' ...
        'same posterior.'], detail, fit.lambda, fit.rbf_type, ...
        fit.epsilon, max_reflections);
end


function affordable = rejection_affordable(model, total_draws)
% Second pilot of the 'auto' sampler: REJECTION_PILOT proposals in blocks
% of 4096 (bounded memory) estimate the acceptance rate of the envelope
% MODEL. The rejection sampler is affordable when the pilot has at least 8
% hits and TOTAL_DRAWS draws need at most REJECTION_MAX_PROPOSALS
% proposals at that rate. A proposal costs about 3 microseconds for 137
% coefficients (C09 of the Boundary-20 study on its extended grid at
% lambda = 1e-3: acceptance 0.47 %, 20000 draws in 13 s, R-hat 1.001,
% where HMC capped 1891 of 4000 trajectories and did not converge).
    pilot = REJECTION_PILOT;
    hits = 0;
    for block = 1:pilot/4096
        hits = hits + size(orthant_proposals(model, 4096), 2);
    end
    affordable = hits >= 8 && total_draws*pilot/hits <= REJECTION_MAX_PROPOSALS;
end


function n = REJECTION_PILOT
% Proposals of the second pilot: enough to see a rate of 0.1 % about 16
% times, the rate at which 20000 draws need REJECTION_MAX_PROPOSALS.
    n = 16384;
end


function n = REJECTION_MAX_PROPOSALS
% Proposals the rejection sampler may need for one run before 'auto'
% prefers HMC: about a minute at 3 microseconds each.
    n = 2e7;
end
