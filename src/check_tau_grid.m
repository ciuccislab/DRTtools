function check = check_tau_grid(fit, opts)
%CHECK_TAU_GRID Does a DRT fit change when its grid gets more support?
%   CHECK = CHECK_TAU_GRID(FIT, OPTS) refits the data of the FIT_DRT result
%   FIT on its own nodes extended at both ends and compares the two fits.
%   Nothing else changes: the refit uses the same lambda, penalty_type,
%   rbf_type, data_used, inductance and weights, and the shape factor of
%   FIT (shape_control 'Shape Factor', coeff_value FIT.epsilon), so the
%   basis functions keep their width. The nodes of FIT.tau_basis stay where
%   they are, and nodes are appended at their mean log spacing
%   (tau_extension of MAKE_TAU_GRID). The piecewise-linear basis has no
%   shape factor: its hats span the neighbouring nodes, so the hat of an end
%   node, a half hat on the original grid, becomes a full hat on the
%   extended one. That is the support the check adds; the other hats do
%   not change.
%
%   A basis with nonnegative coefficients cannot place a maximum outside its
%   first and last node. When the data hold a process the grid cannot
%   reach, the refit puts mass beyond the old end nodes and fits the data
%   better, and R_inf, which trades against fast mass, moves. A peak need
%   not be visible at the grid end for this, so the check also covers weak
%   processes that the edge-peak rule (DRTtools:GridEdgePeak) misses. When
%   the grid has enough support, the refit leaves the fit as it is.
%
%   OPTS fields (all optional):
%     tau_extension  [] (default) or decades to add, a real finite scalar
%                    (both sides) or [fast, slow], each from 0 to 5. The
%                    default reaches one decade past both the end node and
%                    the characteristic-time window [1/(2*pi*f_max),
%                    1/(2*pi*f_min)] on each side whose grid ends less than
%                    one decade past that window, as diagnostics.suggested_grid
%                    does; a side that already reaches one decade past the
%                    window (to 0.01 decade) is not extended. The slow side
%                    is not extended either when FIT reports an open
%                    low-frequency tail (FIT.diagnostics.open_tail,
%                    DRTtools:OpenLowFrequencyTail): -Z'' has not closed
%                    there, a DRT cannot represent the tail, and nodes past
%                    the data would only take up its resistance at times the
%                    data do not locate. That warning covers the slow end;
%                    the check then tests the fast side alone. An explicit
%                    tau_extension is used as given.
%     return_fit     false (default) or true, or 0 or 1: keep the refit in
%                    CHECK.fit.
%
%   CHECK fields:
%     needed         false when the extension adds no node on either side;
%                    the data were then not refitted, flagged is false and
%                    the values of the refit are NaN
%     flagged        true when the refit differs (see the rule below)
%     sides          sides where support is missing, -1 fast, +1 slow (row,
%                    empty when not flagged)
%     reasons        criteria that fired, a cell row of 'residual' and
%                    'R_inf'
%     tau_extension  [fast, slow] decades requested
%     extension_nodes  [fast, slow] nodes proposed for the refit
%     tau_basis      nodes of the refit [s], empty if over the node limit
%     R_inf, L       [original, extended] fitted values (NaN when not
%                    fitted)
%     delta_R_inf    R_inf of the refit minus R_inf of FIT [ohm]
%     R_inf_sd       posterior standard deviation of R_inf of the refit
%                    [ohm], NaN when the refit has no posterior or no R_inf
%     R_inf_score    |delta_R_inf|/R_inf_sd (NaN when undefined)
%     rss            [original, extended] residual sum of squares of the
%                    fitted rows, weighted as in the fit
%     rss_ratio      rss(2)/rss(1)
%     rss_drop_score (rss(1) - rss(2))/sigma^2, the drop in noise variances,
%                    with sigma the noise scale of FIT on the weighted rows
%                    (FIT.sigma_noise in ohm without weights); NaN when
%                    FIT.sigma_noise is NaN
%     area_beyond    [fast, slow] int gamma d(ln tau) of the refit beyond
%                    the first and the last node of FIT [ohm]
%     peaks          table that pairs the peaks of FIT with those of the
%                    refit, one row per pair or unpaired peak, sorted by
%                    tau (see Peak table below); no rows when the check is
%                    not needed
%     fit            the refit (a FIT_DRT result) with return_fit, else []
%     failed         true when the proposed extension exceeds the 2000-node
%                    limit of MAKE_TAU_GRID or the refit failed numerically
%                    (DRTtools:FitSolverFailed, or a matrix that is not
%                    positive definite): the grid was then not checked,
%                    flagged is false and the values of the refit are NaN,
%                    as when the check is not needed. Any other error of
%                    the refit is raised.
%     failure        the message of that failure ('' otherwise)
%
%   CHECK = CHECK_TAU_GRID('failed', MESSAGE) returns the CHECK of a check
%   that could not run at all, with failed true, failure MESSAGE, needed
%   true and every value of the refit NaN (FIT_BHT uses it when the FIT_DRT
%   fit of its check fails).
%
%   Rule: the check is flagged when the extension
%     residual  lowers the weighted residual sum of squares by more than
%               10 noise variances (rss_drop_score > 10) and by more than
%               1 % (rss_ratio < 0.99); without a noise scale
%               (sigma_noise NaN, e.g. lambda = 0) by more than 5 %, or
%     R_inf     moves R_inf by more than 3 of its posterior standard
%               deviations on the extended grid (R_inf_score > 3).
%   Missing support shows as a better fit: the refit can only add freedom,
%   and the added basis functions lie outside the measured band, so on
%   adequate support they can absorb only a few noise variances (at most
%   4.8 in 1200 noisy fits of the Boundary-20 controls C01, C02, C03 and
%   C18, at most 0.87 on the shipped samples over common options (0.078 at
%   default options); at least 26 for the weakest
%   fast process detected, C10 with noise 0.02 ohm). The 1 % floor keeps a
%   negligible gain from counting when the noise scale of a near-exact fit
%   is tiny. R_inf trades against fast mass, so on the extended grid it is
%   less certain than on the original one; its change is measured against
%   the posterior of the refit, which includes that trade-off. The
%   thresholds come from tools/calibrate_grid_check.m. The sides are those
%   where the refit puts at least 10 % of the larger area beyond the old
%   end nodes (both extended sides when it puts none).
%
%   Peak table: the peaks of a fit are the local maxima of its gamma_fine
%   with a prominence of at least 1 % of max(gamma), those of
%   diagnostics.peaks. For the refit, weaker maxima (at least 0.1 %) within
%   reach of a new grid end are listed too, because resistance that the
%   data do not place gathers there. Each peak owns the stretch of ln tau
%   between the minima of gamma towards its neighbouring peaks (to the end
%   of the axis for the outermost peaks). Its area is int gamma d(ln tau)
%   over that stretch, so the areas of a fit add up to its total. Matching:
%     1. A peak of FIT and a peak of the refit are paired when each apex
%        lies in the stretch of the other.
%     2. An unpaired peak of the refit beyond the nodes of FIT stays
%        unpaired (new). One within the nodes is paired with the peak of
%        FIT whose stretch holds its apex.
%     3. An unpaired peak of FIT is paired with the peak of the refit whose
%        stretch holds its apex.
%   Labels (variable label):
%     stable   paired one to one, the time within 0.10 decade and the area
%              within 20 %
%     shifted  paired one to one, the time or the area outside these
%              tolerances
%     split    a peak of FIT paired with two or more peaks of the refit
%     merged   two or more peaks of FIT paired with one peak of the refit
%     new      a peak of the refit without a counterpart in FIT (it lies
%              beyond the nodes of FIT, or FIT has no peak)
%     lost     a peak of FIT without a counterpart in the refit
%   A fit without peaks (gamma = 0, or no maximum of the required
%   prominence) has no stretch: when FIT has none, every peak of the refit
%   is new; when the refit has none, every peak of FIT is lost; when
%   neither has one, the table has no rows.
%   Variables: label, tau_original [s], gamma_original [ohm],
%   area_original [ohm], tau_extended, gamma_extended, area_extended,
%   shift_decades (log10 of tau_extended/tau_original), area_ratio
%   (area_extended/area_original), beyond_nodes (the peak of the refit lies
%   outside the nodes of FIT) and at_new_end (the peak of the refit lies
%   within min(2 FWHM, a quarter of the grid span) of a grid end that the
%   check added, the reach of DRTtools:GridEdgePeak). NaN marks the side
%   that a row does not have. A peak at a new end is not located: the data
%   do not fix its time, only that some resistance lies beyond the old end.
%
%   The refit raises no warning and leaves lastwarn and the warning state
%   as they were. Invalid options raise DRTtools:InvalidGridCheckOptions.
%
%   See also FIT_DRT, MAKE_TAU_GRID.

    % Margin past the characteristic window that needs no check [decades],
    % and the extension past the end node; the convention of
    % EXTENDED_TAU_GRID (diagnostics.suggested_grid). The margin may fall
    % short by MARGIN_TOLERANCE, which covers the 4 significant digits of
    % suggested_grid.
    CHECK_MARGIN_DECADES = 1;
    MARGIN_TOLERANCE = 0.01;
    % Drop of the weighted residual sum of squares, in noise variances, that
    % flags, and the relative drop it must also exceed. Noisy controls give
    % at most 4.8 and the shipped samples 0.87; the weakest detected fast
    % process (C10, 0.1 ohm, noise 0.02 ohm) 26 (CALIBRATE_GRID_CHECK).
    RSS_DROP_SCORE = 10;
    RSS_MIN_DROP = 0.01;
    % Relative drop that flags when the fit has no noise scale to measure
    % the drop against.
    RSS_DROP_WITHOUT_NOISE = 0.05;
    % Change of R_inf, in posterior standard deviations of the refit, that
    % flags. Noisy controls give at most 0.7.
    R_INF_SCORE = 3;
    % A side is listed when its area beyond the old end is at least this
    % share of the larger of the two.
    SIDE_AREA_SHARE = 0.1;
    % Peak table: a pair is stable when its time moves by at most
    % PEAK_TIME_DECADES (the 0.10-decade recovery rule of the Boundary-20
    % fixtures) and its area by at most PEAK_AREA_SHARE. Peaks have a
    % prominence of at least PEAK_PROMINENCE of max(gamma), as
    % diagnostics.peaks; near a new grid end of at least
    % END_PEAK_PROMINENCE, which lists the end mass of C11 (0.3 to 0.4 %)
    % and not the numerical ripples (below 1e-5).
    PEAK_TIME_DECADES = 0.10;
    PEAK_AREA_SHARE = 0.20;
    PEAK_PROMINENCE = 0.01;
    END_PEAK_PROMINENCE = 0.001;

    if (ischar(fit) || isstring(fit)) && strcmp(fit, 'failed')
        % a check that could not run (FIT_BHT, when its proxy fit failed)
        check = check_struct(true, [NaN, NaN], [0, 0], zeros(0, 1), [NaN, NaN], ...
            [NaN, NaN], [NaN, NaN]);
        check.failed = true;
        check.failure = char(opts);
        return
    end
    if nargin < 2
        opts = [];
    end
    required = {'freq', 'Z', 'tau_basis', 'epsilon', 'rbf_type', 'penalty_type', ...
        'lambda', 'data_used', 'inductance', 'weights', 'x', 'active', 'R_inf', 'L', ...
        'residual', 'sigma_noise', 'posterior_precision'};
    if ~(isstruct(fit) && isscalar(fit) && all(isfield(fit, required)))
        error('DRTtools:InvalidGridCheckOptions', ['check_tau_grid needs a fit_drt ' ...
            'result as its first argument.']);
    end
    defaults = struct('tau_extension', [], 'return_fit', false);
    opts = check_options(opts, defaults, 'check_tau_grid');
    opts.return_fit = check_flag(opts.return_fit, 'return_fit', ...
        'DRTtools:InvalidGridCheckOptions');
    limit = tau_extension_limit();
    tau = sort(fit.tau_basis(:));
    if isempty(opts.tau_extension)
        window = [1/(2*pi*max(fit.freq)), 1/(2*pi*min(fit.freq))];
        margins = [log10(window(1)) - log10(tau(1)), log10(tau(end)) - log10(window(2))];
        extension = max(CHECK_MARGIN_DECADES, CHECK_MARGIN_DECADES - margins);
        extension(margins >= CHECK_MARGIN_DECADES - MARGIN_TOLERANCE) = 0;
        % An open low-frequency tail is not missing support: on the shipped
        % LIB spectra a slow extension lowers the residual by 15 to 3200
        % noise variances, depending on the options, and the extended fit
        % places 47 to 74 % of the polarization resistance past the
        % measured window.
        if isfield(fit, 'diagnostics') && isfield(fit.diagnostics, 'open_tail') && ...
                isequal(fit.diagnostics.open_tail, true)
            extension(2) = 0;
        end
        extension = min(extension, limit);
    else
        extension = check_number(opts.tau_extension, 'tau_extension', ...
            'DRTtools:InvalidGridCheckOptions', sprintf(['empty, or a real finite ' ...
            'scalar or [fast, slow] in decades, each from 0 to %g'], limit), ...
            @(v) any(numel(v) == [1, 2]) && all(isfinite(v)) && all(v >= 0) && ...
            all(v <= limit));
        extension = reshape(extension, 1, []).*[1, 1];
    end
    [nodes, added, failure] = extend_tau_nodes(tau, extension);

    check = check_struct(any(added > 0), extension, added, nodes, [fit.R_inf, NaN], ...
        [fit.L, NaN], [weighted_rss(fit), NaN]);
    if ~isempty(failure)
        check.failed = true;
        check.failure = failure;
        return
    end
    if ~check.needed
        return
    end

    try
        extended = quiet_refit(fit, nodes);
    catch err
        % a numerical failure of the refit leaves the fit unchecked, not
        % failed; any other error (a bug, a cancelled run) is raised
        if ~(strcmp(err.identifier, 'DRTtools:FitSolverFailed') || numerical_failure(err))
            rethrow(err);
        end
        check.failed = true;
        check.failure = err.message;
        return
    end
    check.R_inf(2) = extended.R_inf;
    check.L(2) = extended.L;
    check.rss(2) = weighted_rss(extended);
    check.rss_ratio = check.rss(2)/check.rss(1);
    [~, weight_scale] = observation_std(fit.weights, fit.Z, (1:numel(fit.Z)).');
    check.rss_drop_score = (check.rss(1) - check.rss(2))/(fit.sigma_noise/weight_scale)^2;
    check.delta_R_inf = extended.R_inf - fit.R_inf;
    check.R_inf_sd = posterior_sd(extended, 2);
    check.R_inf_score = abs(check.delta_R_inf)/check.R_inf_sd;
    u = log(extended.tau_fine(:));
    g = extended.gamma_fine(:);
    fast = u <= log(tau(1));
    slow = u >= log(tau(end));
    check.area_beyond = [area(u(fast), g(fast)), area(u(slow), g(slow))];

    if isfinite(check.rss_drop_score)
        residual = check.rss_drop_score > RSS_DROP_SCORE && check.rss_ratio < 1 - RSS_MIN_DROP;
    else
        residual = check.rss_ratio < 1 - RSS_DROP_WITHOUT_NOISE;
    end
    moved = check.R_inf_score > R_INF_SCORE;
    reasons = {'residual', 'R_inf'};
    check.reasons = reasons([residual, moved]);
    check.flagged = residual || moved;
    if check.flagged
        a = check.area_beyond;
        side = [-1, 1];
        if max(a) > 0
            check.sides = side(a >= SIDE_AREA_SHARE*max(a) & added > 0);
        else
            check.sides = side(added > 0);
        end
    end
    original = fit_peaks(fit, PEAK_PROMINENCE, PEAK_PROMINENCE, [NaN, NaN], 0);
    [~, fwhm] = compute_epsilon(nodes, extended.epsilon, extended.rbf_type, 'Shape Factor');
    reach = min(2*fwhm, log10(nodes(end)/nodes(1))/4);
    new_ends = log10([nodes(1), nodes(end)]);
    new_ends(added == 0) = NaN;
    refit = fit_peaks(extended, PEAK_PROMINENCE, END_PEAK_PROMINENCE, new_ends, reach);
    check.peaks = match_peaks(original, refit, log([tau(1), tau(end)]), ...
        PEAK_TIME_DECADES, PEAK_AREA_SHARE);
    if opts.return_fit
        check.fit = extended;
    end
end


function check = check_struct(needed, extension, added, nodes, R_inf, L, rss)
% The CHECK struct with the values of a check that has not refitted: the
% fields of the help, in this order.
    check = struct('needed', needed, 'flagged', false, 'sides', zeros(1, 0), ...
        'reasons', {cell(1, 0)}, 'tau_extension', extension, 'extension_nodes', added, ...
        'tau_basis', nodes, 'R_inf', R_inf, 'L', L, ...
        'delta_R_inf', NaN, 'R_inf_sd', NaN, 'R_inf_score', NaN, ...
        'rss', rss, 'rss_ratio', NaN, 'rss_drop_score', NaN, ...
        'area_beyond', [NaN, NaN], 'peaks', peak_table(), 'fit', [], ...
        'failed', false, 'failure', '');
end


function p = fit_peaks(fit, prominence, end_prominence, ends, reach)
% Peaks of gamma_fine with apex, area and stretch of ln tau (EDGES, one
% stretch per peak; empty without peaks: gamma = 0, or no maximum of the
% required prominence). Maxima of a
% prominence of at least PROMINENCE*max(gamma) count; within REACH decades
% of the grid ends ENDS (log10 tau, NaN for none) also those of at least
% END_PROMINENCE*max(gamma), and these peaks are marked at_end.
    u = log(fit.tau_fine(:));
    g = fit.gamma_fine(:);
    k = zeros(0, 1);
    at_end = false(0, 1);
    if max(g) > 0
        [is_max, height] = islocalmax(g, 'MinProminence', end_prominence*max(g));
        k = find(is_max);
        at_end = any(abs(u(k)/log(10) - ends) <= reach, 2);
        keep = height(k) >= prominence*max(g) | at_end;
        k = k(keep);
        at_end = at_end(keep);
    end
    % stretch boundaries: the minima between neighbouring peaks
    bounds = [1; zeros(numel(k) - 1, 1); numel(u)];
    for m = 1:numel(k) - 1
        [~, low] = min(g(k(m):k(m + 1)));
        bounds(m + 1) = k(m) + low - 1;
    end
    p.u = u(k);
    p.gamma = g(k);
    p.area = zeros(numel(k), 1);
    for m = 1:numel(k)
        span = bounds(m):bounds(m + 1);
        p.area(m) = area(u(span), g(span));
    end
    % one stretch per peak: a fit without peaks has no stretch, so that no
    % peak of the other fit is assigned to one
    p.edges = [-Inf; u(bounds(2:end-1)); Inf];
    if isempty(k)
        p.edges = zeros(0, 1);
    end
    p.at_end = at_end;
end


function t = match_peaks(o, e, node_range, time_decades, area_share)
% The peak table of CHECK_TAU_GRID (see its help) from the peaks O of the
% original fit and E of the refit; NODE_RANGE is ln tau of the first and
% last original node.
    in_o = stretch_of(e.u, o.edges);    % stretch of O holding each apex of E
    in_e = stretch_of(o.u, e.edges);
    pairs = zeros(0, 2);
    for i = 1:numel(o.u)
        j = in_e(i);
        if j > 0 && in_o(j) == i
            pairs(end + 1, :) = [i, j]; %#ok<AGROW>
        end
    end
    beyond = e.u < node_range(1) | e.u > node_range(2);
    for j = setdiff(1:numel(e.u), pairs(:, 2))
        if ~beyond(j) && in_o(j) > 0
            pairs(end + 1, :) = [in_o(j), j]; %#ok<AGROW>
        end
    end
    for i = setdiff(1:numel(o.u), pairs(:, 1))
        if in_e(i) > 0
            pairs(end + 1, :) = [i, in_e(i)]; %#ok<AGROW>
        end
    end
    lost = setdiff(1:numel(o.u), pairs(:, 1)).';
    new = setdiff(1:numel(e.u), pairs(:, 2)).';
    rows = [pairs; lost, zeros(numel(lost), 1); zeros(numel(new), 1), new];

    n = size(rows, 1);
    label = cell(n, 1);
    [tau_o, gamma_o, area_o, tau_e, gamma_e, area_e] = deal(NaN(n, 1));
    beyond_nodes = false(n, 1);
    at_new_end = false(n, 1);
    for r = 1:n
        i = rows(r, 1);
        j = rows(r, 2);
        if i > 0
            tau_o(r) = exp(o.u(i));
            gamma_o(r) = o.gamma(i);
            area_o(r) = o.area(i);
        end
        if j > 0
            tau_e(r) = exp(e.u(j));
            gamma_e(r) = e.gamma(j);
            area_e(r) = e.area(j);
            beyond_nodes(r) = beyond(j);
            at_new_end(r) = e.at_end(j);
        end
        if j == 0
            label{r} = 'lost';
        elseif i == 0
            label{r} = 'new';
        elseif nnz(rows(:, 1) == i) > 1
            label{r} = 'split';
        elseif nnz(rows(:, 2) == j) > 1
            label{r} = 'merged';
        elseif abs(log10(tau_e(r)/tau_o(r))) <= time_decades && ...
                abs(area_e(r)/area_o(r) - 1) <= area_share
            label{r} = 'stable';
        else
            label{r} = 'shifted';
        end
    end
    t = peak_table(label, tau_o, gamma_o, area_o, tau_e, gamma_e, area_e, ...
        log10(tau_e./tau_o), area_e./area_o, beyond_nodes, at_new_end);
    key = tau_e;
    key(isnan(key)) = tau_o(isnan(key));
    [~, order] = sort(key);
    t = t(order, :);
end


function k = stretch_of(u, edges)
% Index m of the stretch [edges(m), edges(m+1)) that holds each u; 0 when
% there are no stretches (no peaks).
    k = zeros(numel(u), 1);
    if numel(edges) > 1
        for m = 1:numel(u)
            k(m) = find(edges(1:end-1) <= u(m), 1, 'last');
        end
    end
end


function t = peak_table(varargin)
% The peak table from its columns; without arguments, the table without rows.
    names = {'label', 'tau_original', 'gamma_original', 'area_original', ...
        'tau_extended', 'gamma_extended', 'area_extended', 'shift_decades', ...
        'area_ratio', 'beyond_nodes', 'at_new_end'};
    if nargin == 0
        varargin = [{cell(0, 1)}, repmat({zeros(0, 1)}, 1, 8), {false(0, 1), false(0, 1)}];
    end
    t = table(varargin{:}, 'VariableNames', names);
end


function extended = quiet_refit(fit, nodes)
% The refit on the extended nodes, without its warnings: it is a probe,
% not a result. lastwarn and the warning state are restored afterwards,
% also on error.
    [message, id] = lastwarn;
    state = warning;
    restore = onCleanup(@() restore_warnings(state, message, id));
    warning('off', 'all');
    options = struct('data_used', fit.data_used, 'inductance', fit.inductance, ...
        'rbf_type', fit.rbf_type, 'penalty_type', fit.penalty_type, ...
        'lambda', fit.lambda, 'coeff_value', fit.epsilon, ...
        'shape_control', 'Shape Factor', 'tau_grid', nodes, ...
        'weights', fit.weights, 'grid_check', false);
    extended = fit_drt(fit.freq, fit.Z, options);
    clear restore
end


function restore_warnings(state, message, id)
    warning(state);
    lastwarn(message, id);
end


function rss = weighted_rss(fit)
% Residual sum of squares of the fitted rows, whitened as in FIT_DRT.
    sd = observation_std(fit.weights, fit.Z, (1:numel(fit.Z)).');
    r = zeros(0, 1);
    if ~strcmp(fit.data_used, 'Im Data')
        r = real(fit.residual(:))./sd;
    end
    if ~strcmp(fit.data_used, 'Re Data')
        r = [r; imag(fit.residual(:))./sd];
    end
    rss = sum(r.^2);
end


function sd = posterior_sd(fit, k)
% Posterior standard deviation of entry K of x, NaN when unavailable.
    sd = NaN;
    P = fit.posterior_precision;
    if isempty(P) || ~fit.active(k)
        return
    end
    index = find(fit.active);
    P = P(index, index);
    D = 1./sqrt(diag(P));
    [R, failed] = chol(D.*P.*D.');
    if failed
        return
    end
    e = double(index == k);
    sd = D(index == k)*norm(R.'\e);
end


function a = area(u, g)
    a = 0;
    if numel(u) > 1
        a = trapz(u, g);
    end
end
