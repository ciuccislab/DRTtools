function result = fit_drt(freq, Z, opts)
%FIT_DRT Nonnegative Tikhonov-regularized DRT of an impedance spectrum.
%   RESULT = FIT_DRT(FREQ, Z, OPTS) fits
%
%     Z(f) = R_inf + i*2*pi*f*L + int gamma(u) / (1 + i*2*pi*f*exp(u)) du,
%
%   u = ln(tau/1 s), with gamma expanded on a basis centred at the nodes of a
%   relaxation-time grid. The coefficients x = [L; R_inf; gamma_1..N] minimize
%
%     || W*(A*x - b) ||^2 + lambda * x'*M*x,   x >= 0,
%
%   where b stacks the selected parts of Z, W = diag(1/std) with std the
%   weights option scaled so that the mean square of 1/std is 1 (W = I
%   without weights), and M is the L2 norm of a derivative of gamma. Only
%   the ratios of the weights enter the fit: a constant std gives the
%   unweighted fit, and with 'relative' weights the unit of Z does not
%   change the fit. FREQ [Hz] and Z [ohm, Z'' < 0 for capacitive data] may
%   be in any order.
%
%   OPTS fields (all optional):
%     data_used      'Combined Re-Im Data' (default), 'Re Data' or 'Im Data'
%     inductance     fit the series inductance L: true or false, or 1 or 0
%                    (default false). 2, the pyDRTtools induct_used value
%                    that discards inductive data, is refused: use
%                    DISCARD_INDUCTIVE_ROWS for that.
%     rbf_type       basis, see DRT_KERNELS (default 'Gaussian')
%     penalty_type   '0th-order L2', '1st-order L2' (default), '2nd-order L2'
%     lambda         penalty weight, a real finite scalar >= 0 (default 1e-3)
%     coeff_value    FWHM coefficient or shape factor, a real finite
%                    scalar > 0 (default 0.5)
%     shape_control  'FWHM Coefficient' (default) or 'Shape Factor'
%     tau_grid       explicit real nodes [s], at least two, or a
%                    MAKE_TAU_GRID policy name (text) or struct (default
%                    'reciprocal_frequency', tau = 1/f). An empty grid is an
%                    error, not the default. A policy struct may extend a
%                    'reciprocal_frequency' or 'characteristic_time' grid
%                    with tau_extension = d or [fast, slow] decades: the
%                    nodes stay, nodes are appended at the mean spacing, so
%                    epsilon and the basis width do not change, e.g.
%                    struct('mode', 'reciprocal_frequency', ...
%                           'tau_extension', [1.5 1.5]).
%   Numeric values may be of any numeric class (single, int32, ...); they
%   are used as double, so lambda = single(1e-3) gives the fit of
%   double(single(1e-3)). A complex value is refused, and so is a
%   shape_control or rbf_type that is not text.
%     weights        [] (unweighted), relative standard deviations of Z'
%                    and Z'' per frequency in the input order (scalar or
%                    vector, any unit and any constant factor), or
%                    'relative' for std proportional to |Z|
%     extend_on_edge_peak  false (default) or true, or 0 or 1: when a peak
%                    is pinned to the end of the grid (DRTtools:GridEdgePeak)
%                    or the grid check is flagged (DRTtools:GridSupport, also
%                    for weak processes without a pinned peak), refit once
%                    on diagnostics.suggested_grid, a custom range one decade
%                    past both the data window and the grid end on the
%                    pinned or flagged side(s), at the same node density and
%                    the same lambda. RESULT is then the refit, with
%                    grid_extended true and the first grid and the reason in
%                    grid_extension. The GridEdgePeak, GridSupport and
%                    RinfTradeOff warnings of the first fit are not raised;
%                    the refit raises them for its own grid, and its
%                    diagnostics.grid_check checks that grid, so a peak at
%                    the new end is still reported. Nothing changes without
%                    a pinned peak or a flagged check. With grid_check =
%                    false only a pinned peak leads to a refit. lambda is
%                    not reselected for the extended grid
%                    (grid_extension.lambda_reselected is false). A lambda
%                    selected on the first grid is too large there: with an
%                    automatically selected lambda, let the selection extend
%                    instead, sel = SELECT_LAMBDA_CV(FREQ, Z, struct(...,
%                    'extend_on_edge_peak', true)), and fit with
%                    FIT_DRT(FREQ, Z, sel.fit_options), which holds the
%                    extended grid and the lambda selected on it.
%     grid_check     true (default) or false, or 1 or 0: refit once on the
%                    nodes extended past the data at the same lambda and
%                    basis width (CHECK_TAU_GRID) and warn
%                    (DRTtools:GridSupport) when the fit changes, i.e. when
%                    the grid lacks support for a process the data hold.
%                    The fitted values are not changed by the check; it is
%                    stored in diagnostics.grid_check ([] with false). A
%                    refit that fails numerically leaves the fit as it is
%                    and the grid unchecked (grid_check.failed true) and
%                    warns DRTtools:GridCheckFailed. A
%                    flagged check sets diagnostics.suggested_grid for its
%                    sides.
%   The pyDRTtools spellings of the values are accepted too: rbf_type 'PWL'
%   and 'Inverse Quadratic'; penalty_type '0th order' (or 'zeroth order'),
%   '1st order' and '2nd order', and the entries '0th-order', '1st-order'
%   and '2nd-order' of the Derivative Order menu (der_used in pyDRTtools);
%   tau_grid '1/f' and '1/(2pi f)' (or with the letter pi). RESULT stores
%   the DRTtools value.
%
%   RESULT fields:
%     freq, Z          data sorted by descending frequency
%     tau_basis        grid nodes [s], increasing; epsilon: shape factor
%     rbf_type, penalty_type, lambda, coeff_value, shape_control,
%     data_used, inductance   the options used
%     active           logical mask of the fitted entries of x. L is not
%                      fitted without inductance or for 'Re Data', R_inf not
%                      for 'Im Data': the data cannot identify them.
%     x                [L; R_inf; gamma coefficients], 0 where not active
%     L, R_inf         fitted values, NaN when not fitted (exported as
%                      not_fitted)
%     tau_fine, gamma_fine   gamma(ln tau) [ohm] on the display grid
%     Z_fit, residual  model impedance at freq and Z_fit - Z
%     weights          the weights option: [], 'relative', a scalar, or the
%                      per-frequency std in the order of freq
%     sigma_noise      noise std from the effective degrees of freedom, in
%                      ohm (unweighted) or as a dimensionless multiplier of
%                      the given std (weights = w, a scalar: the unweighted
%                      sigma_noise divided by w)
%     posterior_precision, posterior_mean   Gaussian posterior of x given
%                      the noise (zero rows for inactive entries), used by
%                      the Bayesian step; empty when unavailable
%     uncertainty_available  false when the noise scale is undefined
%     diagnostics      grid and data checks, see below
%     grid_description MAKE_TAU_GRID description (policy 'explicit' for
%                      a supplied grid)
%     grid_extended    true when extend_on_edge_peak refitted on an
%                      extended grid
%     grid_extension   [] or struct with first_grid (the grid_description
%                      of the first fit), first_peaks (its pinned peaks, K x 2
%                      [tau gamma]), grid (the custom_range policy used) and
%                      reason ('pinned_peak', 'grid_check' or 'both': what
%                      set the suggested grid of the first fit) and
%                      lambda_reselected (false: the refit keeps the lambda
%                      of the first fit; SELECT_LAMBDA_CV sets it true when
%                      it selects lambda on the extended grid)
%     software_version, created   provenance
%
%   RESULT.diagnostics: margins, peaks, pinned, pinned_side, suggested_grid
%   (set by pinned peaks and by the sides of a flagged grid check),
%   extrapolated, apex_hz, apex_at_edge, extrapolated_fraction,
%   extrapolated_area ([fast, slow] int gamma d(ln tau) outside the window
%   [1/(2*pi*f_max), 1/(2*pi*f_min)], ohm), open_tail, R_inf_tradeoff (see
%   DRTtools:RinfTradeOff) and grid_check (the CHECK_TAU_GRID struct, or
%   [], always the last field). Warnings:
%   DRTtools:GridEdgePeak (a peak pinned to the grid end),
%   DRTtools:GridSupport (the grid check is flagged: the fit changes when
%   the grid reaches past the data; also for weak processes without a
%   pinned peak),
%   DRTtools:RinfTradeOff (R_inf is fitted, the fit has gamma faster than
%   the window, extrapolated_area(1) > 0, and R_inf sits on its bound 0 or
%   that area is at least a quarter of R_inf + that area: the data fix the
%   sum, not the split; without gamma faster than the window, as on the
%   default grid, it is not raised),
%   DRTtools:OpenLowFrequencyTail (diffusion-like tail: -Z'' rising towards
%   f_min by more than 3 standard errors of its slope over the lowest
%   decade, or a phase below -40 deg at f_min),
%   DRTtools:FitNotIdentifiable (lambda = 0 and a rank-deficient model) and
%   DRTtools:NoiseScaleUndefined. A failed solve raises
%   DRTtools:FitSolverFailed.
%
%   See also CHECK_TAU_GRID, MAKE_TAU_GRID, MAP_ARRAY_TO_GAMMA, DRT_DISPLAY,
%   ASSEMBLE_A.

    if nargin < 3
        opts = [];
    end
    defaults = struct('data_used', 'Combined Re-Im Data', 'inductance', false, ...
        'rbf_type', 'Gaussian', 'penalty_type', '1st-order L2', 'lambda', 1e-3, ...
        'coeff_value', 0.5, 'shape_control', 'FWHM Coefficient', ...
        'tau_grid', 'reciprocal_frequency', 'weights', [], 'extend_on_edge_peak', false, ...
        'grid_check', true);
    opts = check_options(opts, defaults, 'fit_drt');
    opts.extend_on_edge_peak = check_flag(opts.extend_on_edge_peak, ...
        'extend_on_edge_peak', 'DRTtools:InvalidFitOptions');
    opts.grid_check = check_flag(opts.grid_check, 'grid_check', 'DRTtools:InvalidFitOptions');
    if opts.extend_on_edge_peak
        result = fit_with_extension(freq, Z, opts);
        return
    end
    for name = {'rbf_type', 'penalty_type', 'tau_grid'}
        opts.(name{1}) = canonical_option(name{1}, opts.(name{1}));
    end
    [freq, Z, perm] = validate_eis(freq, Z);
    order = find(strcmp(opts.penalty_type, {'0th-order L2', '1st-order L2', '2nd-order L2'})) - 1;
    use_re = ~strcmp(opts.data_used, 'Im Data');
    use_im = ~strcmp(opts.data_used, 'Re Data');
    if ~any(strcmp(opts.data_used, {'Combined Re-Im Data', 'Re Data', 'Im Data'})) || ...
            isempty(order) || ~isscalar(opts.inductance) || ...
            ~(islogical(opts.inductance) || isnumeric(opts.inductance))
        error('DRTtools:InvalidFitOptions', ['Invalid data_used, penalty_type ' ...
            'or inductance; see help fit_drt.']);
    end
    opts.inductance = check_flag(opts.inductance, 'inductance', 'DRTtools:InvalidFitOptions');
    opts.lambda = check_number(opts.lambda, 'lambda', 'DRTtools:InvalidFitOptions', ...
        'a real finite scalar >= 0', @(v) isscalar(v) && isfinite(v) && v >= 0);
    opts.coeff_value = check_number(opts.coeff_value, 'coeff_value', ...
        'DRTtools:InvalidEpsilon', 'a real finite scalar > 0', ...
        @(v) isscalar(v) && isfinite(v) && v > 0);

    [tau_basis, grid_description] = resolve_tau_grid(freq, opts);
    [epsilon, fwhm_decades] = compute_epsilon(tau_basis, opts.coeff_value, ...
        opts.rbf_type, opts.shape_control);
    [A_re, A_im] = assemble_A(freq, tau_basis, epsilon, opts.rbf_type);
    A_re(:, 2) = 1;
    if opts.inductance
        A_im(:, 1) = 2*pi*freq;
    end
    M = assemble_penalty(tau_basis, epsilon, opts.rbf_type, order);
    active = [logical(opts.inductance) && use_im; use_re; true(numel(tau_basis), 1)];

    % Prewhitened selected rows: real block, then imaginary block.
    [sd, weight_scale] = observation_std(opts.weights, Z, perm);
    weights = opts.weights;
    if ischar(weights) || isstring(weights)
        weights = char(weights);
    elseif numel(weights) > 1
        weights = double(weights(:));
        weights = weights(perm);
    end
    A = zeros(0, numel(active));
    b = zeros(0, 1);
    if use_re
        A = A_re./sd;
        b = real(Z)./sd;
    end
    if use_im
        A = [A; A_im./sd];
        b = [b; imag(Z)./sd];
    end
    A = A(:, active);
    if opts.lambda == 0 && rank(A) < size(A, 2)
        warning('DRTtools:FitNotIdentifiable', ['lambda = 0 and the data do not ' ...
            'identify all coefficients; the solution is not unique.']);
    end

    % Augmented least squares [A_w; sqrt(lambda)*R], R'R = M, with unit-norm
    % columns so that L, R_inf and gamma are on one scale for the solver.
    [x_active, y, exitflag, C, d] = solve_tikhonov_nnls(A, b, ...
        penalty_sqrt(M(active, active)), opts.lambda);
    if exitflag <= 0 || any(~isfinite(y))
        error('DRTtools:FitSolverFailed', ['The constrained least-squares solve ' ...
            'failed (lsqnonneg exitflag %d).'], exitflag);
    end
    x = zeros(numel(active), 1);
    x(active) = x_active;

    % Noise from the coefficients off their bound, then the Gaussian
    % posterior of the active coefficients given that noise.
    free = y > 1e-6*max(y);
    M_active = full(M(active, active));
    P_free = opts.lambda*M_active;
    sigma = noise_scale(A*x_active - b, A(:, free), P_free(free, free), b);
    sigma = low_bias_noise(sigma, A, b, M_active, opts.lambda);
    % The posterior uses sigma of the scaled rows; sigma_noise is reported as
    % a multiplier of the given std.
    precision = [];
    mean_x = [];
    uncertainty = isfinite(sigma);
    if uncertainty
        P = (C.'*C)/sigma^2;
        D = 1./sqrt(diag(P));
        [Rp, failed] = chol(D.*P.*D.');
        uncertainty = ~failed;
        if uncertainty
            precision = zeros(numel(active), numel(active));
            precision(active, active) = P;
            mean_x = zeros(numel(active), 1);
            mean_x(active) = D.*(Rp\(Rp.'\(D.*(C.'*d)/sigma^2)));
        end
    end
    if ~uncertainty
        warning('DRTtools:NoiseScaleUndefined', ['The noise scale or the posterior ' ...
            'is undefined (too few degrees of freedom, e.g. lambda = 0); ' ...
            'uncertainty is unavailable.']);
    end

    tau_fine = display_tau_grid(tau_basis, epsilon, opts.rbf_type);
    gamma_fine = map_array_to_gamma(tau_fine, tau_basis, x(3:end), epsilon, opts.rbf_type);
    Z_fit = complex(A_re*x, A_im*x);
    nuisance = [x(1); x(2)];
    nuisance(~active(1:2)) = NaN;

    result = struct('freq', freq, 'Z', Z, 'tau_basis', tau_basis, 'epsilon', epsilon, ...
        'rbf_type', opts.rbf_type, 'penalty_type', opts.penalty_type, ...
        'lambda', opts.lambda, 'coeff_value', opts.coeff_value, ...
        'shape_control', opts.shape_control, 'data_used', opts.data_used, ...
        'inductance', logical(opts.inductance), 'active', active, 'x', x, ...
        'L', nuisance(1), 'R_inf', nuisance(2), 'tau_fine', tau_fine, ...
        'gamma_fine', gamma_fine, 'Z_fit', Z_fit, 'residual', Z_fit - Z, ...
        'weights', weights, 'sigma_noise', sigma*weight_scale, 'posterior_precision', precision, ...
        'posterior_mean', mean_x, 'uncertainty_available', uncertainty, ...
        'diagnostics', drt_diagnostics(freq, Z, tau_basis, tau_fine, gamma_fine, ...
            fwhm_decades), ...
        'grid_description', grid_description, 'grid_extended', false, ...
        'grid_extension', [], 'software_version', ...
        strtrim(fileread(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'VERSION'))), ...
        'created', char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss')));
    result.diagnostics.R_inf_tradeoff = r_inf_tradeoff(result);
    warn_r_inf_tradeoff(result);
    result = apply_grid_check(result, opts.grid_check);
end


function tradeoff = r_inf_tradeoff(result)
% R_inf and the fast extrapolated gamma area are not separately determined:
% R_inf is fitted, there is gamma faster than the window, and R_inf is on
% its bound 0 or that area is at least FAST_AREA_SHARE of R_inf + that
% area. Far beyond the window a
% basis function adds a nearly constant real part, as R_inf does, so only
% the sum is fixed by the data (user guide, section 13.5).
    % R_inf on the bound: at most BOUND_SHARE of R_inf + int gamma, the
    % threshold of FIT_DRT for a coefficient off its bound. FAST_AREA_SHARE:
    % in the Boundary-20 fits on extended grids, R_inf is within 7 % of its
    % true 2 ohm while the share is at most 0.12, and 14 % or more off once
    % it is 0.31 or more (C06, C07, C08, C17 at lambda = 1e-3; C07, C19 at
    % 1e-5); on the default grid, with no node faster than 1/f_max, the
    % share is 0 for every case and every shipped sample.
    BOUND_SHARE = 1e-6;
    FAST_AREA_SHARE = 0.25;
    tradeoff = false;
    if ~result.active(2)
        return
    end
    fast = result.diagnostics.extrapolated_area(1);
    total = trapz(log(result.tau_fine), result.gamma_fine);
    % Without gamma faster than the window there is nothing to trade with:
    % an R_inf of 0 is then the fitted value (e.g. a spectrum simulated
    % without series resistance), not half of an undetermined split.
    on_bound = result.R_inf <= BOUND_SHARE*(result.R_inf + total);
    tradeoff = fast > BOUND_SHARE*total && ...
        (on_bound || fast >= FAST_AREA_SHARE*(result.R_inf + fast));
end


function warn_r_inf_tradeoff(result)
% DRTtools:RinfTradeOff when diagnostics.R_inf_tradeoff is set.
    if ~result.diagnostics.R_inf_tradeoff
        return
    end
    fast = result.diagnostics.extrapolated_area(1);
    warning('DRTtools:RinfTradeOff', ['R_inf (%.4g ohm) and the gamma area faster ' ...
        'than the measured window (%.4g ohm, diagnostics.extrapolated_area(1)) are ' ...
        'not separately determined: R_inf is on its bound 0 or that area is a large ' ...
        'part of the high-frequency resistance. Their sum, R_inf + int gamma below ' ...
        '1/(2*pi*f_max) = %.4g ohm, is still determined; compare it, not R_inf, ' ...
        'between fits.'], result.R_inf, fast, result.R_inf + fast);
end


function result = apply_grid_check(result, enabled)
% diagnostics.grid_check: [] when off, else CHECK_TAU_GRID of the result,
% with DRTtools:GridSupport when it is flagged.
    result.diagnostics.grid_check = [];
    if ~enabled
        return
    end
    result = attach_grid_check(result, check_tau_grid(result));
    warn_grid_support(result.diagnostics.grid_check);
    warn_grid_check_failed(result.diagnostics.grid_check);
end


function warn_grid_check_failed(check)
% DRTtools:GridCheckFailed when the refit of the check failed numerically:
% the fit stands, its grid is not checked.
    if isempty(check) || ~check.failed
        return
    end
    warning('DRTtools:GridCheckFailed', ['The grid-support check could not refit ' ...
        'the data on the extended grid (%s). The fit is unchanged, but its grid was ' ...
        'not checked (diagnostics.grid_check.failed); check it with check_tau_grid ' ...
        'and another tau_extension, or extend the grid with a tau_grid policy.'], ...
        regexprep(check.failure, '\.$', ''));
end


function result = attach_grid_check(result, check)
% Stores CHECK in diagnostics.grid_check; a flagged check adds its sides to
% those of the pinned peaks in diagnostics.suggested_grid.
    result.diagnostics.grid_check = check;
    if check.flagged
        sides = [result.diagnostics.pinned_side; check.sides(:)];
        result.diagnostics.suggested_grid = extended_tau_grid(result.freq, ...
            result.tau_basis, sides);
    end
end


function warn_grid_support(check)
% DRTtools:GridSupport for a flagged CHECK.
    if isempty(check) || ~check.flagged
        return
    end
    names = {'fast', '', 'slow'};
    side = strjoin(names(check.sides + 2), ' and ');
    change = sprintf('the weighted residual falls to %.3g %% of its value', ...
        100*check.rss_ratio);
    if isfinite(check.delta_R_inf)
        change = sprintf('R_inf moves from %.4g to %.4g ohm and %s', ...
            check.R_inf(1), check.R_inf(2), change);
    end
    ends = '';
    n = nnz(check.peaks.at_new_end);
    if n > 0
        ends = sprintf(' %d peak(s) of the extended fit lie at its new grid end, ', n);
        ends = [ends 'where the data do not locate them.'];
    end
    warning('DRTtools:GridSupport', ['The fit changes when the tau grid is ' ...
        'extended on the %s side: %s. A process lies beyond that end of the grid ' ...
        '(diagnostics.grid_check).%s Refit on a grid that reaches past the data: a ' ...
        'tau_grid policy with tau_extension, or diagnostics.suggested_grid ' ...
        '(extend_on_edge_peak = true refits on it).'], side, change, ends);
end


function result = fit_with_extension(freq, Z, opts)
% extend_on_edge_peak: fit, and refit once on the suggested grid when a peak
% is pinned or the grid check is flagged. The first fit is silent about what
% it hands on (GridEdgePeak, RinfTradeOff, GridSupport); when it is the
% result, it raises RinfTradeOff, GridSupport and GridCheckFailed afterwards.
% A refit checks its own grid.
    opts.extend_on_edge_peak = false;
    check = opts.grid_check;
    opts.grid_check = false;
    % a disabled warning still sets lastwarn: restore it after the first fit
    held = {'DRTtools:GridEdgePeak', 'DRTtools:RinfTradeOff'};
    [message, id] = lastwarn;
    state = warning;
    restore = onCleanup(@() warning(state));
    for k = 1:numel(held)
        warning('off', held{k});
    end
    first = fit_drt(freq, Z, opts);
    clear restore
    [~, first_id] = lastwarn;
    if any(strcmp(first_id, held))
        lastwarn(message, id);
    end
    reasons = {};
    if any(first.diagnostics.pinned)
        reasons{end + 1} = 'pinned_peak';
    end
    if check
        first = attach_grid_check(first, check_tau_grid(first));
        if first.diagnostics.grid_check.flagged && ~isempty(first.diagnostics.grid_check.sides)
            reasons{end + 1} = 'grid_check';
        end
    end
    grid = first.diagnostics.suggested_grid;
    if isempty(grid)
        warn_r_inf_tradeoff(first);
        warn_grid_support(first.diagnostics.grid_check);
        warn_grid_check_failed(first.diagnostics.grid_check);
        result = first;
        return
    end
    if numel(reasons) == 2
        reasons = {'both'};
    end
    opts.tau_grid = grid;
    opts.grid_check = check;
    result = fit_drt(freq, Z, opts);
    result.grid_extended = true;
    result.grid_extension = struct('first_grid', first.grid_description, ...
        'first_peaks', first.diagnostics.peaks(first.diagnostics.pinned, :), 'grid', grid, ...
        'reason', reasons{1}, 'lambda_reselected', false);
end


function sigma = low_bias_noise(sigma, A, b, M, lambda)
% The residual of the fit at the user's lambda also holds the smoothing bias,
% which dominates on low-noise spectra. A nonnegative reference fit at a
% negligible lambda_ref has almost no bias, so the smaller of the two
% estimates is kept, floored at 1e-6*rms(b) so that P stays well conditioned
% on noise-free data. lambda itself is unchanged in the MAP and in P.
% lambda_ref is scaled by the DRT columns only (those with a positive
% diagonal of M, for every basis and order), as in SELECT_LAMBDA_CV: the
% inductance column 2*pi*f would otherwise dominate the sum, lift lambda_ref
% to lambda and skip the reference fit.
    if ~isfinite(sigma)
        return
    end
    drt = diag(M) > 0;
    lambda_ref = min(lambda, 1e-6*sum(A(:, drt).^2, 'all')/max(trace(M), eps));
    if lambda > lambda_ref
        [x_ref, y, exitflag] = solve_tikhonov_nnls(A, b, penalty_sqrt(M), lambda_ref);
        if exitflag > 0 && all(isfinite(y))
            free = y > 1e-6*max(y);
            P = lambda_ref*M;
            sigma_ref = noise_scale(A*x_ref - b, A(:, free), P(free, free), b);
            sigma = min(sigma, sigma_ref);   % a NaN sigma_ref is ignored
        end
    end
    sigma = max(sigma, 1e-6*sqrt(mean(b.^2)));
end
