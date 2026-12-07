function sel = select_lambda_cv(freq, Z, fit_opts, opts)
%SELECT_LAMBDA_CV Choose the DRT penalty weight lambda by K-fold cross-validation.
%   SEL = SELECT_LAMBDA_CV(FREQ, Z, FIT_OPTS, OPTS) scores a grid of
%   dimensionless weights rho by K-fold cross-validation of the FIT_DRT
%   solve (the nonnegative least squares only, on the shared rows) and
%   returns the chosen lambda. FIT_OPTS are FIT_DRT options; the kernel,
%   shape, tau grid, data_used, inductance and weights are kept fixed, and
%   FIT_OPTS.lambda is ignored. The tau grid is resolved once on all the data
%   and shared by every fold.
%
%   Grid. Before the search, one base fit of all the data at FIT_OPTS.lambda
%   (default 1e-3) on the requested grid checks that grid as FIT_DRT does:
%   pinned peaks and, unless FIT_OPTS.grid_check is false, the grid check
%   (CHECK_TAU_GRID). Its diagnostics are returned in SEL.grid_diagnostics;
%   its own warnings are not raised. A lambda chosen on a grid that cannot
%   represent the data is too large for a refit on an extended grid, so
%   lambda and grid are decided separately:
%     - FIT_OPTS.extend_on_edge_peak = true: when the base fit suggests an
%       extension (a pinned peak or a flagged grid check, as in FIT_DRT),
%       the whole search runs on diagnostics.suggested_grid of the base fit.
%       SEL.fit_options then holds that grid as tau_grid and
%       extend_on_edge_peak = false, so FIT_DRT(FREQ, Z, SEL.fit_options)
%       fits on the grid lambda was selected for and does not extend again.
%       Without a suggested extension the search runs on the requested grid,
%       and fit_options.extend_on_edge_peak is false as well.
%     - Otherwise a pinned peak or a flagged check of the base fit raises
%       DRTtools:SelectionGridSupport once, naming this remedy; the search
%       runs on the requested grid.
%   The grid decision is taken at FIT_OPTS.lambda, not at the selected
%   lambda, which is unknown until the grid is fixed. That is adequate: the
%   grid check detects missing support at lambda = 1e-3 and 1e-5 alike
%   (Boundary-20 calibration), and the grid check of the final FIT_DRT runs
%   again at the selected lambda and warns on its own if the grid still
%   lacks support there. The grid stays fixed during the search.
%
%   For each fold and rho, the training rows give the reference weight
%
%     lambda_ref = ||A_w||_F^2 / trace(M),
%
%   with A_w the whitened DRT columns of the selected training rows, after
%   projecting out the fitted L and R_inf columns, and M the unit penalty,
%   so that rho = lambda/lambda_ref balances the data and
%   penalty curvatures independently of units, weights and point count.
%   The rows are whitened as in FIT_DRT, by the weights scaled to unit mean
%   square over all frequencies, so the returned lambda is the one FIT_DRT
%   needs with the same weights. The
%   fold is fitted with lambda = rho*lambda_ref and scored by the mean
%   squared whitened prediction error on its held-out rows. The real and
%   imaginary parts of one frequency always lie in the same fold. A fit that
%   fails numerically scores Inf; any other error is raised.
%
%   OPTS fields (all optional):
%     rho_grid        candidate rho, real finite values > 0 (default
%                     logspace(-4,2,13))
%     fold_count      integer K >= 2 (default 5)
%     folds           'interleaved' (default; fold k holds every K-th
%                     frequency from the k-th highest) or 'blocked' (K
%                     contiguous blocks of descending frequency, as 2.0.10)
%     rule            'minimum_mean' (default): the lowest mean score;
%                     'one_standard_error': the largest rho whose mean score
%                     is within one standard error (std/sqrt(K)) of the
%                     minimum
%     fallback_on_boundary
%                     'auto' (default; true means the same) or false. With
%                     'auto', a 'minimum_mean' choice on the first (smallest)
%                     rho is made again from the same scores by the
%                     'one_standard_error' rule, and replaced by that choice,
%                     with its penalty order, when its rho is larger. Such
%                     a minimum means the mean score keeps falling towards
%                     less smoothing, as on spectra with an inductive
%                     high-frequency end or an open low-frequency tail, so
%                     it does not fix lambda. No fold is refitted.
%                     A one-SE choice on the first rho as well, a choice on
%                     the last rho and false keep the choice and its
%                     boundary warning.
%     penalty_orders  penalty orders to compare, from 0, 1, 2 (default: the
%                     order of FIT_OPTS.penalty_type)
%     progress_fn     [] or a function handle called as PROGRESS_FN(DONE,
%                     TOTAL, MESSAGE) about 20 times; returning true cancels
%                     with DRTtools:OperationCancelled
%   rho_grid, fold_count and penalty_orders may be of any numeric class
%   (single, int32, ...) and are used as double; a complex value is refused.
%   Ties go to the smoother candidate: larger rho, then higher order.
%
%   SEL fields: rho, lambda (= rho*lambda_ref on all the data),
%   lambda_reference, penalty_type, rule (as requested), rule_applied (the
%   rule that made the choice: 'one_standard_error' after a fallback, else
%   rule), fallback (true when fallback_on_boundary replaced a lower-end
%   'minimum_mean' choice), rho_grid (sorted), penalty_orders, folds,
%   fold_index (fold of each frequency, by descending frequency), scores
%   (K x N_rho x N_orders), mean and se (N_orders x N_rho), boundary (the
%   choice is the first or last rho) and fit_options (FIT_OPTS with the
%   chosen lambda and penalty_type, ready for FIT_DRT; pyDRTtools spellings
%   in FIT_OPTS, accepted as by FIT_DRT ('1st order', '1st-order', 'PWL',
%   '1/f', ...), are replaced by the DRTtools values; with a grid extension
%   tau_grid is the grid searched, and a requested extend_on_edge_peak is
%   false), fallback_on_boundary (logical, the resolved option: true for
%   'auto'), extend_on_edge_peak (logical, as requested in FIT_OPTS),
%   grid_extended (true when the search ran on the suggested grid),
%   grid_extension ([] or, as in FIT_DRT, a struct with first_grid (the
%   grid_description of the base fit), first_peaks (its pinned peaks, K x 2
%   [tau gamma]), grid (the custom_range policy searched), reason
%   ('pinned_peak', 'grid_check' or 'both') and lambda_reselected (true:
%   lambda was selected on that grid)) and grid_diagnostics (the diagnostics
%   of the base fit on the requested grid, grid_check included, as FIT_DRT
%   returns them at FIT_OPTS.lambda). The request is rule, rho_grid,
%   penalty_orders, folds, fold_count (size(scores, 1)),
%   fallback_on_boundary and extend_on_edge_peak; what was applied is
%   rule_applied, fallback, rho, penalty_type, lambda, boundary,
%   grid_extended and fit_options.tau_grid.
%
%   Warnings: DRTtools:SelectionAtGridBoundary, DRTtools:SelectionFallback
%   (in place of the boundary warning, with both values of rho),
%   DRTtools:SelectionGridSupport (the requested grid lacks support and is
%   searched as it is). Errors:
%   DRTtools:InvalidSelectionOptions, DRTtools:SelectionFailed (every
%   candidate failed).
%
%   See also FIT_DRT, ASSEMBLE_PENALTY.

    if nargin < 3 || isempty(fit_opts)
        fit_opts = struct();
    end
    for name = {'rbf_type', 'penalty_type', 'tau_grid'}
        if isstruct(fit_opts) && isscalar(fit_opts) && isfield(fit_opts, name{1})
            fit_opts.(name{1}) = canonical_option(name{1}, fit_opts.(name{1}));
        end
    end
    % The grid is fixed for the search; extend_on_edge_peak decides it from
    % the base fit, before the search.
    extend = false;
    if isstruct(fit_opts) && isscalar(fit_opts) && isfield(fit_opts, 'extend_on_edge_peak')
        extend = check_flag(fit_opts.extend_on_edge_peak, 'extend_on_edge_peak', ...
            'DRTtools:InvalidSelectionOptions');
    end
    if nargin < 4
        opts = [];
    end
    defaults = struct('rho_grid', logspace(-4, 2, 13), 'fold_count', 5, ...
        'folds', 'interleaved', 'rule', 'minimum_mean', 'penalty_orders', [], ...
        'fallback_on_boundary', 'auto', 'progress_fn', []);
    opts = check_options(opts, defaults, 'select_lambda_cv');
    fallback_mode = opts.fallback_on_boundary;
    if (ischar(fallback_mode) || isstring(fallback_mode)) && isequal(char(fallback_mode), 'auto')
        fallback_mode = true;
    elseif ~isscalar(fallback_mode) || ~islogical(fallback_mode)
        error('DRTtools:InvalidSelectionOptions', ['fallback_on_boundary must be ' ...
            '''auto'', true or false; see help select_lambda_cv.']);
    end
    [freq, Z, perm] = validate_eis(freq, Z);
    if isfield(fit_opts, 'weights')
        sd = observation_std(fit_opts.weights, Z, perm);
    else
        sd = ones(size(Z));
    end

    N = numel(freq);
    rho = check_number(opts.rho_grid, 'rho_grid', 'DRTtools:InvalidSelectionOptions', ...
        'a nonempty array of real finite values > 0', ...
        @(v) ~isempty(v) && all(isfinite(v(:)) & v(:) > 0));
    orders = check_number(opts.penalty_orders, 'penalty_orders', ...
        'DRTtools:InvalidSelectionOptions', 'empty or orders from 0, 1, 2', ...
        @(v) all(ismember(v(:), 0:2)));
    K = check_number(opts.fold_count, 'fold_count', 'DRTtools:InvalidSelectionOptions', ...
        'an integer from 2 to the number of frequencies', ...
        @(v) isscalar(v) && v == round(v) && v >= 2 && v <= N);
    check_progress_fn(opts.progress_fn, 'DRTtools:InvalidSelectionOptions');
    if N - ceil(N/K) < 10 || ~any(strcmp(opts.folds, {'interleaved', 'blocked'})) || ...
            ~any(strcmp(opts.rule, {'minimum_mean', 'one_standard_error'}))
        error('DRTtools:InvalidSelectionOptions', ['Invalid folds or rule, or ' ...
            'fewer than 10 training frequencies per fold (fold_count too ' ...
            'large); see help select_lambda_cv.']);
    end

    % One full-data fit at fit_opts.lambda resolves and checks the fit
    % options and the grid; its diagnostics, grid check included, are kept,
    % its warnings are not raised. With extend_on_edge_peak and a suggested
    % extension, the search runs on the suggested grid, whose matrices come
    % from a second, unchecked base fit.
    quiet = silence_fit_warnings(); %#ok<NASGU> restores the warnings when cleared
    base_opts = fit_opts;
    if isstruct(base_opts) && isscalar(base_opts)
        base_opts.extend_on_edge_peak = false;
    end
    base = fit_drt(freq, Z, base_opts);
    grid_diagnostics = base.diagnostics;
    grid_extension = [];
    if extend && ~isempty(grid_diagnostics.suggested_grid)
        grid_extension = struct('first_grid', base.grid_description, ...
            'first_peaks', grid_diagnostics.peaks(grid_diagnostics.pinned, :), ...
            'grid', grid_diagnostics.suggested_grid, ...
            'reason', extension_reason(grid_diagnostics), 'lambda_reselected', true);
        base_opts.tau_grid = grid_extension.grid;
        base_opts.grid_check = false;
        base = fit_drt(freq, Z, base_opts);
    elseif lacks_support(grid_diagnostics)
        warn_selection_grid(grid_diagnostics, extend, base.lambda);
    end
    names = {'0th-order L2', '1st-order L2', '2nd-order L2'};
    if isempty(orders)
        orders = find(strcmp(base.penalty_type, names)) - 1;
    end
    rho = unique(rho(:)).';
    orders = unique(orders(:)).';
    if strcmp(opts.folds, 'interleaved')
        fold_index = mod((0:N-1).', K) + 1;
    else
        fold_index = repelem((1:K).', floor(N/K) + ((1:K).' <= mod(N, K)));
    end

    % Whitened rows of all frequencies (real block, then imaginary block),
    % reduced to the parts selected by data_used.
    tau = base.tau_basis;
    [A_re, A_im] = assemble_A(freq, tau, base.epsilon, base.rbf_type);
    A_re(:, 2) = 1;
    if base.inductance
        A_im(:, 1) = 2*pi*freq;
    end
    used = [~strcmp(base.data_used, 'Im Data'), ~strcmp(base.data_used, 'Re Data')];
    row_freq = [(1:N).'; (1:N).'];
    keep = repelem(used(:), N);
    A_w = [A_re; A_im]./[sd; sd];
    b_w = [real(Z); imag(Z)]./[sd; sd];
    A_w = A_w(keep, :);
    b_w = b_w(keep);
    row_freq = row_freq(keep);
    active = base.active;
    penalty_trace = zeros(size(orders));
    R = cell(size(orders));
    for o = 1:numel(orders)
        M = assemble_penalty(tau, base.epsilon, base.rbf_type, orders(o));
        penalty_trace(o) = trace(M);
        R{o} = penalty_sqrt(M(active, active));
    end
    lambda_ref = @(rows) reference_weight(A_w(rows, :), active(1:2))./penalty_trace;

    % Each candidate is the FIT_DRT solve on the training rows, done directly
    % on the shared whitened rows: the matrices FIT_DRT would assemble for
    % freq(train) with tau_grid = tau and weights = sd(train), up to the
    % scale of the weights that FIT_DRT would set on the training rows alone
    % (it rescales the data term and lambda_ref alike), without its noise,
    % posterior and diagnostics.
    scores = Inf(K, numel(rho), numel(orders));
    x = zeros(numel(active), 1);
    for k = 1:K
        held = fold_index(row_freq) == k;
        reference = lambda_ref(~held);
        A_train = A_w(~held, active);
        b_train = b_w(~held);
        for o = 1:numel(orders)
            for j = 1:numel(rho)
                lambda = rho(j)*reference(o);
                try
                    % Non-finite lambda is rejected as FIT_DRT would.
                    if isfinite(lambda)
                        [x(active), y, exitflag] = solve_tikhonov_nnls(A_train, ...
                            b_train, R{o}, lambda);
                        if exitflag > 0 && all(isfinite(y))
                            scores(k, j, o) = mean((A_w(held, :)*x - b_w(held)).^2);
                        end
                    end
                catch err
                    % A numerically failed fit leaves its score at Inf;
                    % any other error is not a property of the data.
                    if ~numerical_failure(err)
                        rethrow(err);
                    end
                end
                candidate = (o - 1)*numel(rho) + j;
                count = numel(rho)*numel(orders);
                report_progress(opts.progress_fn, (k - 1)*count + candidate, K*count, ...
                    sprintf('candidate %d/%d, fold %d/%d', candidate, count, k, K));
            end
        end
    end
    mean_score = permute(mean(scores, 1), [3 2 1]);
    se = permute(std(scores, 0, 1), [3 2 1])/sqrt(K);
    se(~isfinite(mean_score)) = Inf;
    clear quiet

    if ~isfinite(min(mean_score(:)))
        error('DRTtools:SelectionFailed', ['Every cross-validation fit failed; ' ...
            'check the data and the fit options.']);
    end
    [o, j] = choose(mean_score, se, orders, opts.rule);
    rule_applied = opts.rule;
    fallback = false;
    if fallback_mode && strcmp(opts.rule, 'minimum_mean') && j == 1
        % The minimum sits on the smallest rho: use the one-SE choice of
        % the same scores when it is smoother.
        [o_se, j_se] = choose(mean_score, se, orders, 'one_standard_error');
        if j_se > j
            [o, j] = deal(o_se, j_se);
            rule_applied = 'one_standard_error';
            fallback = true;
        end
    end

    reference = lambda_ref(true(size(row_freq)));
    fit_options = fit_opts;
    fit_options.lambda = rho(j)*reference(o);
    fit_options.penalty_type = names{orders(o) + 1};
    if extend
        fit_options.extend_on_edge_peak = false;
    end
    if ~isempty(grid_extension)
        fit_options.tau_grid = grid_extension.grid;
    end
    boundary = j == 1 || j == numel(rho);
    if fallback
        note = '';
        if boundary
            note = ', at the upper end of rho_grid; extend the grid';
        end
        warning('DRTtools:SelectionFallback', ['The minimum mean score is at the ' ...
            'lower end of rho_grid, rho = %g; the one-standard-error choice ' ...
            'rho = %g is used instead%s.'], rho(1), rho(j), note);
    elseif boundary
        warning('DRTtools:SelectionAtGridBoundary', ['The selected rho = %g is at ' ...
            'the end of rho_grid [%g, %g]; extend the grid.'], rho(j), rho(1), rho(end));
    end
    sel = struct('rho', rho(j), 'lambda', fit_options.lambda, ...
        'lambda_reference', reference(o), 'penalty_type', fit_options.penalty_type, ...
        'rule', opts.rule, 'rule_applied', rule_applied, 'fallback', fallback, ...
        'rho_grid', rho, 'penalty_orders', orders, ...
        'folds', opts.folds, 'fold_index', fold_index, 'scores', scores, ...
        'mean', mean_score, 'se', se, 'boundary', boundary, 'fit_options', fit_options, ...
        'fallback_on_boundary', fallback_mode, 'extend_on_edge_peak', extend, ...
        'grid_extended', ~isempty(grid_extension), 'grid_extension', grid_extension, ...
        'grid_diagnostics', grid_diagnostics);
end


function lacking = lacks_support(d)
% A pinned peak or a flagged grid check in the diagnostics D of a fit.
    lacking = any(d.pinned) || (~isempty(d.grid_check) && d.grid_check.flagged);
end


function reason = extension_reason(d)
% What set the suggested grid of the base fit, named as in FIT_DRT.
    pinned = any(d.pinned);
    checked = ~isempty(d.grid_check) && d.grid_check.flagged && ~isempty(d.grid_check.sides);
    reasons = {'pinned_peak', 'grid_check', 'both'};
    reason = reasons{pinned + 2*checked};
end


function warn_selection_grid(d, extend, lambda)
% DRTtools:SelectionGridSupport: the grid of the search lacks support. One
% warning in place of the GridEdgePeak and GridSupport of the base fit.
    sides = d.pinned_side(d.pinned_side ~= 0);
    what = {};
    if any(d.pinned)
        what{end + 1} = 'a peak is pinned to the grid end';
    end
    if ~isempty(d.grid_check) && d.grid_check.flagged
        what{end + 1} = 'the grid check is flagged';
        sides = [sides(:); d.grid_check.sides(:)];
    end
    names = {'fast', '', 'slow'};
    side = strjoin(names(unique(sides(:)).' + 2), ' and ');
    if isempty(side)
        side = 'fast or slow';
    end
    remedy = ['Set extend_on_edge_peak = true in fit_opts to select lambda on ' ...
        'sel.grid_diagnostics.suggested_grid, or pass a tau_grid that reaches ' ...
        'past the data.'];
    if extend
        % flagged without a side to extend: nothing to search on
        remedy = 'No extended grid is suggested; pass a tau_grid that reaches past the data.';
    end
    warning('DRTtools:SelectionGridSupport', ['The tau grid of the lambda search ' ...
        'lacks support on the %s side: %s at lambda = %.4g (sel.grid_diagnostics). ' ...
        'A lambda selected on this grid is too large for a refit on an extended ' ...
        'grid. %s'], side, strjoin(what, ' and '), lambda, remedy);
end


function [o, j] = choose(mean_score, se, orders, rule)
% Order and rho indices chosen by RULE; ties go to larger rho, then higher order.
    [best, at] = min(mean_score(:));
    threshold = best + 64*eps*abs(best);
    if strcmp(rule, 'one_standard_error')
        threshold = threshold + se(at);
    end
    [oi, ji] = find(mean_score <= threshold);
    [~, smoothest] = sortrows([ji(:), orders(oi).']);
    o = oi(smoothest(end));
    j = ji(smoothest(end));
end


function curvature = reference_weight(A_w, nuisance)
% ||A_w||_F^2 of the DRT columns after projecting out the fitted, unpenalized
% L and R_inf columns: the part of the data they explain is not traded
% against the penalty.
    [Q, ~] = qr(A_w(:, nuisance), 0);
    A_gamma = A_w(:, 3:end);
    curvature = sum((A_gamma - Q*(Q.'*A_gamma)).^2, 'all');
end


function restore = silence_fit_warnings()
% The base fits would raise the grid and peak warnings of FIT_DRT; the grid
% problems are reported once, by DRTtools:SelectionGridSupport, and the final
% FIT_DRT at the selected lambda raises its own. A disabled warning still
% sets lastwarn: it is restored when the last warning is a silenced one.
    ids = strcat('DRTtools:', {'GridEdgePeak', 'GridSupport', 'RinfTradeOff', ...
        'OpenLowFrequencyTail', 'FitNotIdentifiable', 'NoiseScaleUndefined'});
    [message, id] = lastwarn;
    state = warning;
    restore = onCleanup(@() restore_warnings(state, ids, message, id));
    for k = 1:numel(ids)
        warning('off', ids{k});
    end
end


function restore_warnings(state, ids, message, id)
% Restores the warning state, and lastwarn when a silenced warning set it.
    warning(state);
    [~, last_id] = lastwarn;
    if any(strcmp(last_id, ids))
        lastwarn(message, id);
    end
end
