function result = fit_bht(freq, Z, opts)
%FIT_BHT Bayesian Hilbert transform (BHT) test of an impedance spectrum.
%   RESULT = FIT_BHT(FREQ, Z, OPTS) fits the real and the imaginary part of
%   Z separately with the DRT model of FIT_DRT,
%
%     Z'  = R_inf + A_re*gamma,        Z'' = 2*pi*f*L + A_im*gamma,
%
%   each with Gaussian noise sigma_n and the Gaussian prior gamma ~ N(0,
%   W^-1), W = I/sigma_beta^2 + M/sigma_lambda^2 (M: derivative penalty).
%   The hyperparameters theta = [sigma_n; sigma_beta; sigma_lambda] of each
%   part maximize its marginal likelihood. Because a DRT obeys the
%   Kramers-Kronig relations, the fit of one part predicts the other: the
%   real-data fit gives Z_H_im = A_im*gamma_re and the imaginary-data fit
%   Z_H_re = A_re*gamma_im. EIS_SCORE turns the agreement into scores.
%
%   R_inf and L have a flat prior. The likelihood of theta is restricted to
%   the orthogonal complement of their columns (REML), so the noise and
%   prior scales are not biased by shrinking R_inf and L toward zero.
%
%   OPTS fields (all optional):
%     inductance     fit L in the imaginary part: true or false, or 1 or 0
%                    (default true, as in the published BHT). Without L
%                    the imaginary fit cannot follow an inductive tail
%                    (Z'' > 0 at high frequency): it puts negative gamma at
%                    the shortest tau, and the Hilbert prediction of Z'
%                    misses the data at both ends of the arc. A run with
%                    inductance false warns DRTtools:BHTInductiveDataWithoutL
%                    when the highest-frequency points (at least two in a
%                    row) have Z'' > 0 and the largest of them exceeds 3
%                    sigma_n of the imaginary fit. 2, the pyDRTtools
%                    induct_used value that discards inductive data, is
%                    refused: use DISCARD_INDUCTIVE_ROWS for that.
%     rbf_type, coeff_value, shape_control, tau_grid   basis, as in FIT_DRT
%                    (default Gaussian, 0.5, 'FWHM Coefficient',
%                    'reciprocal_frequency'); a coeff_value or explicit
%                    tau_grid of another numeric class is used as double;
%                    a policy struct may carry tau_extension (MAKE_TAU_GRID),
%                    which appends nodes and leaves epsilon unchanged
%     penalty_type   '1st-order L2' (default) or '2nd-order L2'; any other
%                    value, '0th-order L2' included, raises
%                    DRTtools:InvalidBHTOptions with a message that names it
%     max_attempts   optimizer starts per part, a positive integer of any
%                    numeric class (default 8)
%     num_mc_samples Monte Carlo draws per marginal of the JSD score, a
%                    positive integer of any numeric class (default 50000)
%     seed, generator  RNG of the scores: an integer from 0 to 2^32 - 1 and
%                    a generator name that RNG accepts (default 0,
%                    'twister'); the caller's RNG state is restored
%     legacy_prior   true: the published proper prior I/sigma_beta^2 on
%                    R_inf and L as well (default false, the flat prior
%                    that pyDRTtools uses too). The
%                    BHT of pyDRTtools with legacy_prior=True
%                    needs legacy_prior, inductance and
%                    published_noise_assignment all true
%     published_noise_assignment  true: the band of the real residual uses
%                    sigma_n of the imaginary fit and vice versa, as
%                    published (default false: each its own, see EIS_SCORE)
%   legacy_prior and published_noise_assignment are true or false, or 1 or
%   0. Every option is checked before the first fit; a value outside these
%   raises DRTtools:InvalidBHTOptions with a message that names the option
%   and the value.
%     progress_fn    [] or a function handle called as PROGRESS_FN(DONE,
%                    TOTAL, MESSAGE) after each optimizer start; returning
%                    true cancels with DRTtools:OperationCancelled
%     extend_on_edge_peak  false (default) or true, or 0 or 1: as in
%                    FIT_DRT, refit once on diagnostics.suggested_grid when
%                    gamma_fine_re and gamma_fine_im have a peak pinned at
%                    the same end of the grid or the grid check is flagged;
%                    grid_extended and grid_extension then say so. The
%                    GridEdgePeak and GridSupport warnings of the first fit
%                    are not raised; the refit raises them for its own grid
%     grid_check     true (default) or false, or 1 or 0: check whether the
%                    grid supports the data (see below); stored in
%                    diagnostics.grid_check ([] with false)
%   After the fits, the DRTs of both parts are checked against the grid
%   ends as in FIT_DRT. A peak pinned at the same end in both parts, within
%   one node spacing of the end node, where the measured arc is open (-Z''
%   at f_max for the fast end, at f_min for the slow end, above 5 % of its
%   largest value), raises
%   DRTtools:GridEdgePeak (the DRT of one part alone can ring near an end);
%   the default grid tau = 1/f ends 0.8 decade before the fastest measured
%   time, which can bias the Hilbert prediction at high frequency.
%   A weak fast process in that gap leaves no peak at the end of either
%   DRT, yet it biases the BHT: on the Boundary-20 spectra C10 and C12
%   (0.1 ohm at 2.5 us beside 10 ohm, 1 Hz to 100 kHz) the default grid
%   gives s_res_re of 0.06 and 0.04 for data that obey the Kramers-Kronig
%   relations exactly, and 1.00 on the extended grid. The grid check
%   (grid_check, default true) finds such a process: it fits the data with
%   FIT_DRT on the same nodes and basis (lambda 1e-3, 1st-order penalty,
%   combined data, no L: the FIT_DRT defaults, at which its thresholds were
%   calibrated) and runs CHECK_TAU_GRID on that fit. A flagged check raises
%   DRTtools:GridSupport and adds its sides to diagnostics.suggested_grid.
%   The check costs one FIT_DRT and one refit, not a second BHT, and
%   changes no BHT value. Its R_inf, residual and peak table are those of
%   the FIT_DRT proxy, not of the BHT parts. When the proxy fit or its
%   refit fails numerically, the BHT is computed all the same, its grid is
%   not checked (diagnostics.grid_check.failed true), and
%   DRTtools:GridCheckFailed says so. The BHT scores are not compared
%   across grids: on an extended grid the fast gamma past the data trades
%   with R_inf in Z', the Hilbert band of Z' widens and the scores of every
%   spectrum rise. C11 (0.01 ohm beside 10 ohm) is not flagged, as in
%   FIT_DRT.
%   The pyDRTtools spellings of rbf_type, penalty_type and tau_grid are
%   accepted as in FIT_DRT ('PWL', '1st order', '1st-order', '1/f', ...);
%   RESULT stores the DRTtools value.
%
%   The starts are a Halton sequence within +-4.8 decades of data-derived
%   RMS scales; FMINUNC works on tanh-bounded log-hyperparameters within +-6
%   decades of the scales, and the start with the lowest negative log
%   marginal likelihood (NMLL) wins. An undefined initial objective or
%   derivative, or a nonfinite result, fails that start. Other optimizer
%   errors propagate. If the winner converged, a second fit fixes
%   sigma_lambda at the upper limit of the search and optimizes sigma_n
%   and sigma_beta from the winner.
%   If it fails, all original starts are tried at the limit. The best
%   converged limit fit wins if its NMLL is no higher than the winner's
%   within 1e-9 * max(1, abs(NMLL)). Then sigma_lambda_at_limit is true:
%   the data do not bound sigma_lambda from above and the identity prior
%   alone regularizes. If the winner did not converge or no limit fit
%   converges, the original winner and its exitflag are kept and
%   DRTtools:BHTLimitUndetermined warns that the comparison is unavailable.
%   Other warnings: DRTtools:BHTNotConverged (exitflag
%   <= 0) and DRTtools:BHTHyperparameterBoundary, which names sigma_n or
%   sigma_beta at a bound or sigma_lambda at the lower one (not
%   sigma_lambda at the limit).
%
%   The posterior of each part is computed from the Cholesky factor of its
%   precision H = A'*A/sigma_n^2 + prior. When that factorization fails, as
%   on noise-free data where sigma_n is about 1e-8 of the data and H is
%   singular to working precision (C20 of the Boundary-20 study), it is
%   computed from the QR factorization of the stacked system
%   [A/sigma_n; prior square root] instead, which does not square the
%   condition of the problem. DRTtools:BHTFitFailed is raised only when
%   that fails too. A part that is identically zero after removing R_inf
%   (or L), as Z'' of a pure resistor or Z' of a pure inductor, has
%   nothing to fit: DRTtools:BHTNoSignal names it.
%
%   FIT_BHT needs the Optimization Toolbox (optimoptions, fminunc). Before
%   anything else it calls CHECK_OPTIMIZATION_TOOLBOX, which raises
%   DRTtools:MissingToolbox, naming the missing functions, when the toolbox
%   is not licensed or not installed.
%
%   RESULT fields:
%     freq, Z, tau_basis, epsilon, options used, grid_description
%     out_dict_real, out_dict_imag   per-part fits: theta, mu_gamma,
%                    Sigma_gamma ([nuisance; gamma]), mu_Z, Sigma_Z,
%                    mu_Z_DRT, Sigma_Z_DRT, mu_Z_H, Sigma_Z_H,
%                    nuisance_count, nmll (of the fit returned),
%                    nmll_starts, exitflag, at_bound, sigma_lambda_at_limit,
%                    sigma_lambda_limit_status ('at_limit', 'interior' or
%                    'undetermined'), nmll_limit (Inf when undetermined)
%     out_scores     EIS_SCORE scores
%     sigma_n_*, sigma_beta_*, sigma_lambda_*, lambda_identity_* =
%                    (sigma_n/sigma_beta)^2, lambda_derivative_*,
%                    sigma_lambda_at_limit_* (* = re, im)
%     mu_Z_re, mu_Z_im, mu_Z_DRT_re, mu_Z_DRT_im, mu_Z_H_re, mu_Z_H_im,
%     gamma_coefficients_re, gamma_coefficients_im
%     tau_fine, gamma_fine_re, gamma_fine_im   gamma on the display grid
%     mu_R_inf, cov_R_inf, mu_L_0, cov_L_0, mu_Z_H_re_agm, band_re_agm,
%     mu_Z_H_im_agm, band_im_agm, res_H_re, res_H_im   see EIS_SCORE
%     diagnostics    margins (as FIT_DRT), peaks_re, pinned_re, peaks_im,
%                    pinned_im (each part on its own), pinned_side (the
%                    ends pinned in both parts where the arc is open: -1
%                    fast, +1 slow; empty if none), suggested_grid ([]
%                    when there is no such end and the grid check is not
%                    flagged) and grid_check (the CHECK_TAU_GRID struct of
%                    the FIT_DRT proxy, or [], always the last field)
%     grid_extended, grid_extension   as in FIT_DRT; grid_extension has
%                    first_grid, first_peaks, grid and reason
%                    ('pinned_peak', 'grid_check' or 'both'), but no
%                    lambda_reselected: the BHT hyperparameters are
%                    optimized again on the extended grid
%     software_version, created
%
%   See also EIS_SCORE, FIT_DRT, CHECK_TAU_GRID.

    % fminunc is the one function of the BHT that base MATLAB lacks
    check_optimization_toolbox('fit_bht', {'optimoptions', 'fminunc'});
    if nargin < 3
        opts = [];
    end
    defaults = struct('inductance', true, 'rbf_type', 'Gaussian', ...
        'penalty_type', '1st-order L2', 'coeff_value', 0.5, ...
        'shape_control', 'FWHM Coefficient', 'tau_grid', 'reciprocal_frequency', ...
        'max_attempts', 8, 'num_mc_samples', 50000, 'seed', 0, ...
        'generator', 'twister', 'legacy_prior', false, ...
        'published_noise_assignment', false, 'progress_fn', [], ...
        'extend_on_edge_peak', false, 'grid_check', true);
    opts = check_options(opts, defaults, 'fit_bht');
    for name = {'rbf_type', 'penalty_type', 'tau_grid'}
        opts.(name{1}) = canonical_option(name{1}, opts.(name{1}));
    end
    [freq, Z] = validate_eis(freq, Z);
    order = find(strcmp(opts.penalty_type, {'1st-order L2', '2nd-order L2'}));
    if isempty(order)
        got = opts.penalty_type;
        if ~(ischar(got) || isstring(got))
            got = class(got);
        end
        note = '';
        if ~strcmp(got, '0th-order L2')
            note = [' The pyDRTtools spellings ''1st order'', ''1st-order'', ' ...
                '''2nd order'' and ''2nd-order'' are accepted too.'];
        end
        error('DRTtools:InvalidBHTOptions', ['The Hilbert transform needs penalty_type ' ...
            '''1st-order L2'' or ''2nd-order L2''; got ''%s''.%s'], ...
            strjoin(cellstr(got), ', '), note);
    end
    % Every option is checked here, before the first fit.
    for name = {'inductance', 'legacy_prior', 'published_noise_assignment', ...
            'extend_on_edge_peak', 'grid_check'}
        opts.(name{1}) = check_flag(opts.(name{1}), name{1}, 'DRTtools:InvalidBHTOptions');
    end
    for name = {'max_attempts', 'num_mc_samples'}
        value = opts.(name{1});
        if ~(isnumeric(value) && isscalar(value) && isreal(value) && isfinite(value) && ...
                value >= 1 && value == fix(value))
            error('DRTtools:InvalidBHTOptions', '%s must be a positive integer; got %s.', ...
                name{1}, value_text(value));
        end
        opts.(name{1}) = double(value);   % integer classes would round in radical_inverse
    end
    seed = opts.seed;
    if ~(isnumeric(seed) && isscalar(seed) && isreal(seed) && isfinite(seed) && ...
            seed >= 0 && seed <= 2^32 - 1 && seed == fix(seed))
        error('DRTtools:InvalidBHTOptions', ['seed must be an integer from 0 to ' ...
            '2^32 - 1; got %s.'], value_text(seed));
    end
    opts.seed = double(seed);
    opts.coeff_value = check_number(opts.coeff_value, 'coeff_value', ...
        'DRTtools:InvalidEpsilon', 'a real finite scalar > 0', ...
        @(v) isscalar(v) && isfinite(v) && v > 0);
    check_progress_fn(opts.progress_fn, 'DRTtools:InvalidBHTOptions');
    if ~generator_accepted(opts.generator)
        error('DRTtools:InvalidBHTOptions', ['generator must be a name that rng ' ...
            'accepts (twister, simdTwister, combRecursive, multFibonacci, philox, ' ...
            'threefry, v4, v5uniform, v5normal); got %s.'], value_text(opts.generator));
    end

    if opts.extend_on_edge_peak
        result = fit_with_extension(freq, Z, opts);
        return
    end

    [tau_basis, grid_description] = resolve_tau_grid(freq, opts);
    [epsilon, fwhm_decades] = compute_epsilon(tau_basis, opts.coeff_value, ...
        opts.rbf_type, opts.shape_control);
    [G_re, G_im] = assemble_A(freq, tau_basis, epsilon, opts.rbf_type);
    G_re = G_re(:, 3:end);
    G_im = G_im(:, 3:end);
    M = assemble_penalty(tau_basis, epsilon, opts.rbf_type, order);
    M = full(M(3:end, 3:end));
    B_im = zeros(numel(freq), 0);
    if opts.inductance
        B_im = 2*pi*freq;
    end

    % Each part predicts the other: the real fit carries the transform to
    % Z'', the imaginary fit to Z'.
    out_re = fit_component(real(Z), ones(numel(freq), 1), G_re, G_im, M, opts, 'real', 0);
    out_im = fit_component(imag(Z), B_im, G_im, G_re, M, opts, 'imaginary', opts.max_attempts);
    if ~opts.inductance
        warn_inductive_tail(freq, Z, out_im.theta(1));
    end
    out_re.published_noise_assignment = opts.published_noise_assignment;
    out_im.published_noise_assignment = opts.published_noise_assignment;

    previous = rng;
    restore = onCleanup(@() rng(previous));
    rng(opts.seed, opts.generator);
    [scores, bands] = EIS_score(freq, Z, out_re, out_im, opts.num_mc_samples);
    clear restore

    tau_fine = display_tau_grid(tau_basis, epsilon, opts.rbf_type);
    result = struct('freq', freq, 'Z', Z, 'tau_basis', tau_basis, 'epsilon', epsilon, ...
        'rbf_type', opts.rbf_type, 'penalty_type', opts.penalty_type, ...
        'coeff_value', opts.coeff_value, 'shape_control', opts.shape_control, ...
        'inductance', opts.inductance, 'legacy_prior', opts.legacy_prior, ...
        'published_noise_assignment', opts.published_noise_assignment, ...
        'max_attempts', opts.max_attempts, 'num_mc_samples', opts.num_mc_samples, ...
        'seed', opts.seed, 'generator', opts.generator, ...
        'grid_description', grid_description, 'out_dict_real', out_re, ...
        'out_dict_imag', out_im, 'out_scores', scores, ...
        'mu_Z_H_re', out_im.mu_Z_H, 'mu_Z_H_im', out_re.mu_Z_H, 'tau_fine', tau_fine);
    parts = {'re', out_re; 'im', out_im};
    for p = 1:2
        [tag, out] = parts{p, :};
        names = strcat({'sigma_n_', 'sigma_beta_', 'sigma_lambda_'}, tag);
        for j = 1:3
            result.(names{j}) = out.theta(j);
        end
        result.(['lambda_identity_' tag]) = (out.theta(1)/out.theta(2))^2;
        result.(['lambda_derivative_' tag]) = (out.theta(1)/out.theta(3))^2;
        result.(['sigma_lambda_at_limit_' tag]) = out.sigma_lambda_at_limit;
        result.(['mu_Z_' tag]) = out.mu_Z;
        result.(['mu_Z_DRT_' tag]) = out.mu_Z_DRT;
        gamma = out.mu_gamma(out.nuisance_count+1:end);
        result.(['gamma_coefficients_' tag]) = gamma;
        result.(['gamma_fine_' tag]) = map_array_to_gamma(tau_fine, tau_basis, gamma, ...
            epsilon, opts.rbf_type);
    end
    for name = fieldnames(bands).'
        result.(name{1}) = bands.(name{1});
    end
    check = [];
    if opts.grid_check
        check = proxy_grid_check(freq, Z, tau_basis, epsilon, opts.rbf_type);
    end
    result.diagnostics = edge_diagnostics(freq, Z, tau_basis, tau_fine, ...
        result.gamma_fine_re, result.gamma_fine_im, fwhm_decades, check);
    result.grid_extended = false;
    result.grid_extension = [];
    result.software_version = strtrim(fileread(fullfile(fileparts(fileparts( ...
        mfilename('fullpath'))), 'VERSION')));
    result.created = char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss'));
end


function d = edge_diagnostics(freq, Z, tau_basis, tau_fine, gamma_re, gamma_im, ...
        fwhm_decades, check)
% Grid-edge check of the DRTs of both parts, as FIT_DRT does for its DRT,
% and the grid-support CHECK ([] when off, else PROXY_GRID_CHECK): a
% flagged check adds its sides to suggested_grid and raises
% DRTtools:GridSupport after DRTtools:GridEdgePeak.
    window = [1/(2*pi*max(freq)), 1/(2*pi*min(freq))];
    d.margins = [log10(window(1)) - log10(min(tau_basis)), ...
        log10(max(tau_basis)) - log10(window(2))];
    re = grid_edge_peaks(tau_basis, tau_fine, gamma_re, fwhm_decades);
    im = grid_edge_peaks(tau_basis, tau_fine, gamma_im, fwhm_decades);
    d.peaks_re = re.peaks;
    d.pinned_re = re.pinned;
    d.peaks_im = im.peaks;
    d.pinned_im = im.pinned;
    % The DRT of one part alone rings near the grid ends (Gaussian prior, no
    % nonnegativity); a relaxation past the grid piles mass at the same end
    % in both, and leaves the measured arc open there: -Z'' at f_max (fast
    % end) or f_min (slow end) above 5 % of its largest value. Only such an
    % end counts.
    % Ringing lobes of a real peak can lie within the generic reach; mass
    % piled up at the end sits within one node spacing of the end node.
    edge = log10([min(tau_basis), max(tau_basis)]);
    spacing = diff(edge)/max(numel(tau_basis) - 1, 1);
    at_end = @(e) e.side(e.side ~= 0 & ...
        min(abs(log10(e.peaks(:, 1)) - edge), [], 2) <= spacing);
    common = intersect(at_end(re), at_end(im));
    y = -imag(Z(:));
    [~, f_max] = max(freq);
    [~, f_min] = min(freq);
    open_end = [y(f_max), y(f_min)] > 0.05*max(y);
    common = common((common < 0 & open_end(1)) | (common > 0 & open_end(2)));
    d.pinned_side = common(:);
    sides = d.pinned_side;
    if ~isempty(check) && check.flagged
        sides = [sides; check.sides(:)];
    end
    d.suggested_grid = extended_tau_grid(freq, tau_basis, sides);
    d.grid_check = check;
    if ~isempty(common)
        ends = {'fast', 'slow'};
        at = re.peaks(re.side == common(1), 1);
        warning('DRTtools:GridEdgePeak', ['The BHT DRTs of both parts have a peak ' ...
            'at the %s end of the tau grid (tau = %.3g s) and may be pinned to it, which ' ...
            'biases the Hilbert prediction near that end of the spectrum. ' ...
            'diagnostics.suggested_grid is one decade past the data on that side, and ' ...
            'extend_on_edge_peak = true refits on it.'], ends{1 + (common(1) > 0)}, at(1));
    end
    warn_grid_support(check);
end


function check = proxy_grid_check(freq, Z, tau_basis, epsilon, rbf_type)
% Grid-support check of a BHT: CHECK_TAU_GRID of a FIT_DRT fit of the same
% data on the same nodes and basis (TAU_BASIS, EPSILON, RBF_TYPE), with the
% regularization at which that check was calibrated (the FIT_DRT defaults:
% lambda PROXY_LAMBDA, 1st-order penalty, combined data, no L). A second
% BHT on the extended grid is no test: there the fast gamma past the data
% is degenerate with R_inf in Z', the Hilbert band of Z' widens and the
% scores of every spectrum rise, the shipped samples included. Fitting L in
% the proxy flags the shipped LIB spectra, where the nonnegative fit trades
% L against fast gamma. The proxy costs one FIT_DRT and one refit, a small
% part of a BHT. Its warnings are off and lastwarn is restored.
    proxy = struct('lambda', PROXY_LAMBDA, 'penalty_type', '1st-order L2', ...
        'data_used', 'Combined Re-Im Data', 'inductance', false, 'rbf_type', rbf_type, ...
        'shape_control', 'Shape Factor', 'coeff_value', epsilon, 'tau_grid', tau_basis, ...
        'grid_check', false);
    % A proxy fit, or its refit on the extended grid, that fails numerically
    % leaves the BHT unchecked: check.failed is true either way (a failed
    % proxy fit gives the CHECK_TAU_GRID('failed', ...) struct), and
    % DRTtools:GridCheckFailed says so.
    [message, id] = lastwarn;
    state = warning('off', 'all');
    restore = onCleanup(@() warning(state));
    failure = '';
    try
        check = check_tau_grid(fit_drt(freq, Z, proxy));
        if check.failed
            failure = check.failure;
        end
    catch err
        if ~(strcmp(err.identifier, 'DRTtools:FitSolverFailed') || numerical_failure(err))
            rethrow(err);
        end
        check = check_tau_grid('failed', err.message);
        failure = err.message;
    end
    lastwarn(message, id);
    clear restore
    if ~isempty(failure)
        warning('DRTtools:GridCheckFailed', ['The grid-support check of the BHT failed ' ...
            'in its fit_drt proxy (%s). The BHT is unchanged, but its grid was not ' ...
            'checked (diagnostics.grid_check.failed).'], regexprep(failure, '\.$', ''));
    end
end


function v = PROXY_LAMBDA
% lambda of the proxy fit: the FIT_DRT default (the GUI start-up value), at
% which the thresholds of CHECK_TAU_GRID were calibrated
% (tools/calibrate_grid_check.m).
    v = 1e-3;
end


function warn_grid_support(check)
% DRTtools:GridSupport for a flagged CHECK of the BHT.
    if isempty(check) || ~check.flagged
        return
    end
    names = {'fast', '', 'slow'};
    side = strjoin(names(check.sides + 2), ' and ');
    warning('DRTtools:GridSupport', ['A DRT fit of these data on the BHT tau grid ' ...
        'changes when the grid is extended on the %s side: R_inf moves from %.4g to ' ...
        '%.4g ohm and the weighted residual falls to %.3g %% of its value ' ...
        '(diagnostics.grid_check). A process lies beyond that end of the grid, which ' ...
        'biases the Hilbert prediction and the scores near that end of the spectrum. ' ...
        'Refit on a grid that reaches past the data: a tau_grid policy with ' ...
        'tau_extension, or diagnostics.suggested_grid (extend_on_edge_peak = true ' ...
        'refits on it).'], side, check.R_inf(1), check.R_inf(2), 100*check.rss_ratio);
end


function result = fit_with_extension(freq, Z, opts)
% extend_on_edge_peak: fit, and refit once on the suggested grid when a peak
% is pinned in both parts or the grid check is flagged. The first fit is
% silent about what it hands on (GridEdgePeak, GridSupport); when it is the
% result, it raises GridSupport afterwards. A refit checks its own grid.
    opts.extend_on_edge_peak = false;
    held = {'DRTtools:GridEdgePeak', 'DRTtools:GridSupport'};
    % a disabled warning still sets lastwarn: restore it after the first fit
    [message, id] = lastwarn;
    state = warning;
    restore = onCleanup(@() warning(state));
    for k = 1:numel(held)
        warning('off', held{k});
    end
    first = fit_bht(freq, Z, opts);
    clear restore
    [~, first_id] = lastwarn;
    if any(strcmp(first_id, held))
        lastwarn(message, id);
    end
    d = first.diagnostics;
    grid = d.suggested_grid;
    if isempty(grid)
        result = first;
        warn_grid_support(d.grid_check);
        return
    end
    opts.tau_grid = grid;
    result = fit_bht(freq, Z, opts);
    checked = ~isempty(d.grid_check) && d.grid_check.flagged && ~isempty(d.grid_check.sides);
    reasons = {'pinned_peak', 'pinned_peak', 'grid_check', 'both'};
    result.grid_extended = true;
    result.grid_extension = struct('first_grid', first.grid_description, ...
        'first_peaks', [d.peaks_re(d.pinned_re, :); d.peaks_im(d.pinned_im, :)], ...
        'grid', grid, 'reason', reasons{1 + ~isempty(d.pinned_side) + 2*checked});
end


function out = fit_component(b, B, G, G_H, M, opts, label, starts_done)
% Hyperparameters of one part by multistart NMLL minimization, then the
% Gaussian posterior of [nuisance; gamma] and its predictions. STARTS_DONE
% counts the starts of the parts fitted before, for the progress report.
    [n, k] = size(B);
    N = size(G, 2);
    if opts.legacy_prior
        % Published model: the proper prior acts on the nuisance terms too.
        y = b;
        X = [B, G];
        P0 = eye(k + N);
        P1 = blkdiag(zeros(k), M);
    else
        % Projecting onto the orthogonal complement of the nuisance columns
        % integrates out their flat prior (restricted likelihood).
        [Q, ~] = qr(B);
        Q = Q(:, k+1:end);
        y = Q'*b;
        X = Q'*G;
        P0 = eye(N);
        P1 = M;
    end
    if norm(y) == 0
        % log(norm(y)) below would be -Inf: no start can be evaluated
        removed = '';
        is_imag = strcmp(label, 'imaginary');
        if ~opts.legacy_prior && k > 0
            names = {'R_inf', 'L'};
            removed = sprintf(' after removing %s', names{1 + is_imag});
        end
        examples = {'Z'' of a pure inductor or capacitor', 'Z'''' of a pure resistor'};
        error('DRTtools:BHTNoSignal', ['The %s part of the impedance is identically ' ...
            'zero%s, so the BHT has nothing to fit (as %s). Check the data.'], ...
            label, removed, examples{1 + is_imag});
    end

    % theta is searched as a ratio to RMS scales of the data, the design and
    % the prior matrices, so the search does not depend on the impedance unit.
    % The design and prior scales use the DRT block only: the column 2*pi*f
    % of L would tie the scale to the frequency unit.
    X_drt = X(:, end-N+1:end);
    c = (norm(y)/sqrt(numel(y)))/(norm(X_drt, 'fro')/sqrt(numel(X_drt)));
    log_scale = log([norm(y)/sqrt(numel(y)); c*sqrt(mean_positive_eig(eye(N))); ...
        c*sqrt(mean_positive_eig(M))]);
    h = 6*log(10);
    XtX = X'*X;
    Xty = X'*y;
    objective = @(r) nmll(log_scale + h*tanh(r), y, X, XtX, Xty, P0, P1);

    % Deterministic starts: the scales, then a Halton sequence over 80 % of
    % the bounded range.
    starts = zeros(3, opts.max_attempts);
    for j = 2:opts.max_attempts
        starts(:, j) = 0.8*(2*[radical_inverse(j-1, 2); radical_inverse(j-1, 3); ...
            radical_inverse(j-1, 5)] - 1);
    end
    solver = optimoptions('fminunc', 'Algorithm', 'quasi-newton', 'Display', 'off', ...
        'FiniteDifferenceType', 'central', 'OptimalityTolerance', 1e-8, ...
        'FunctionTolerance', 1e-10, 'StepTolerance', 1e-10, ...
        'MaxIterations', 2000, 'MaxFunctionEvaluations', 10000);
    nmll_starts = inf(opts.max_attempts, 1);
    raw = zeros(3, opts.max_attempts);
    exitflags = zeros(opts.max_attempts, 1);
    for j = 1:opts.max_attempts
        [raw(:, j), nmll_starts(j), exitflags(j)] = solve_start(objective, ...
            atanh(starts(:, j)), solver);
        report_progress(opts.progress_fn, starts_done + j, 2*opts.max_attempts, ...
            sprintf('%s part, start %d/%d', label, j, opts.max_attempts));
    end
    [best, j] = min(nmll_starts);
    if ~isfinite(best)
        error('DRTtools:BHTFitFailed', ['No BHT %s start reached a finite marginal ' ...
            'likelihood.'], label);
    end
    log_ratio = h*tanh(raw(:, j));
    exitflag = exitflags(j);

    % Where the data bound sigma_lambda from below only, the NMLL keeps
    % falling toward the upper limit and is flat there, so the starts stop
    % anywhere on the plateau. Fit at the limit with sigma_n and sigma_beta
    % free. A constrained fit cannot establish a plateau when the main
    % search has not converged, even if it improves on the main NMLL.
    nmll_limit = Inf;
    if exitflag > 0
        limit = @(r) nmll([log_scale(1:2) + h*tanh(r); log_scale(3) + h], ...
            y, X, XtX, Xty, P0, P1);
        [raw_limit, nmll_limit, exitflag_limit] = solve_start(limit, raw(1:2, j), solver);
        if exitflag_limit <= 0
            % A finite solution of the three-variable problem can start the
            % limit fit where a finite-difference derivative is undefined.
            % Compare all converged retries, retaining the first on a tie.
            nmll_limit = Inf;
            for i = 1:opts.max_attempts
                [x, value, flag] = solve_start(limit, atanh(starts(1:2, i)), solver);
                if flag > 0 && value < nmll_limit
                    raw_limit = x;
                    nmll_limit = value;
                    exitflag_limit = flag;
                end
            end
        end
    end
    % Match pyDRTtools' relative tie rule. Roundoff on a flat plateau
    % can otherwise change the verdict when only R_inf changes.
    if ~isfinite(nmll_limit)
        limit_status = 'undetermined';
        if exitflag <= 0
            reason = 'the main search did not converge';
        else
            reason = 'the upper-limit fit failed from every start';
        end
        warning('DRTtools:BHTLimitUndetermined', ['The BHT %s sigma_lambda upper ' ...
            'limit is undetermined because %s. The original fit is kept.'], label, reason);
    elseif nmll_limit <= best + 1e-9*max(1, abs(best))
        limit_status = 'at_limit';
        log_ratio = [h*tanh(raw_limit); h];
        best = nmll_limit;
        exitflag = exitflag_limit;
    else
        limit_status = 'interior';
    end
    sigma_lambda_at_limit = strcmp(limit_status, 'at_limit');
    if exitflag <= 0
        warning('DRTtools:BHTNotConverged', ['The BHT %s hyperparameter search did ' ...
            'not converge (fminunc exitflag %d).'], label, exitflag);
    end
    at_bound = abs(log_ratio) >= h*(1 - 2e-4);
    warned = at_bound & ~(sigma_lambda_at_limit & [false; false; true]);
    if any(warned)
        names = {'sigma_n', 'sigma_beta', 'sigma_lambda'};
        sides = {'lower', 'upper'};
        bounded = strcat(names(warned), ' (', sides(1 + (log_ratio(warned) > 0)), ')');
        warning('DRTtools:BHTHyperparameterBoundary', ['The BHT %s hyperparameters ' ...
            'lie at the +-6 decade bound of the search: %s.'], label, strjoin(bounded, ', '));
    end

    % Posterior of [nuisance; gamma] given theta (flat or legacy nuisance prior).
    theta = exp(log_scale + log_ratio);
    A = [B, G];
    H = A'*A/theta(1)^2 + blkdiag(opts.legacy_prior*eye(k), eye(N))/theta(2)^2 + ...
        blkdiag(zeros(k), M)/theta(3)^2;
    [R, d, failed] = chol_equilibrated(H);
    if ~failed
        Sigma = d.*(R\(R'\diag(d)));
        Sigma = (Sigma + Sigma')/2;
        mu = d.*(R\(R'\(d.*(A'*b))))/theta(1)^2;
    else
        % Forming H squares the condition of the problem: on noise-free data
        % sigma_n can be 1e-8 of the data, and H then has a condition near
        % 1e18 that no Cholesky factorization survives (C20 of the
        % Boundary-20 study). The QR factorization of its square root has
        % the square root of that condition. Only this case takes it: a
        % fit whose Cholesky factorization succeeds uses that factor.
        [Sigma, mu, failed] = posterior_by_qr(A, b, theta, k, M, opts.legacy_prior);
        if failed
            error('DRTtools:BHTFitFailed', 'The BHT %s posterior precision is singular.', label);
        end
    end
    g = k+1:k+N;
    out = struct('theta', theta, 'mu_gamma', mu, 'Sigma_gamma', Sigma, ...
        'mu_Z', A*mu, 'Sigma_Z', A*Sigma*A' + theta(1)^2*eye(n), ...
        'mu_Z_DRT', G*mu(g), 'Sigma_Z_DRT', G*Sigma(g, g)*G', ...
        'mu_Z_H', G_H*mu(g), 'Sigma_Z_H', G_H*Sigma(g, g)*G_H', ...
        'nuisance_count', k, 'nmll', best, 'nmll_starts', nmll_starts, ...
        'exitflag', exitflag, 'at_bound', at_bound, ...
        'sigma_lambda_at_limit', sigma_lambda_at_limit, ...
        'sigma_lambda_limit_status', limit_status, 'nmll_limit', nmll_limit);
end


function [x, value, flag] = solve_start(objective, x0, solver)
% An undefined central difference at x0 is specific to this start. Keep
% the exception list local to fminunc and propagate other errors.
    try
        [x, value, flag] = fminunc(objective, x0, solver);
    catch err
        if ~numerical_failure(err) && ~strcmp(err.identifier, 'optim:fminusub:DerivUndefAtX0')
            rethrow(err);
        end
        x = x0;
        value = Inf;
        flag = 0;
    end
    if ~isfinite(value) || any(~isfinite(x))
        value = Inf;
        flag = 0;
    end
end


function warn_inductive_tail(freq, Z, sigma_n)
% Warn when a fit without L meets an inductive tail: the highest-frequency
% points, at least two in a row, have Z'' > 0, and the largest exceeds 3
% SIGMA_N (the noise of the imaginary fit), so the tail is not noise.
    [~, order] = sort(freq, 'descend');
    z = imag(Z(order));
    run = find(z <= 0, 1) - 1;
    if isempty(run)
        run = numel(z);
    end
    if run >= 2 && max(z(1:run)) > 3*sigma_n
        warning('DRTtools:BHTInductiveDataWithoutL', ['The %d highest-frequency ' ...
            'points have Z'''' > 0 (up to %.3g), but the BHT was run without L: the ' ...
            'imaginary fit cannot follow this inductive tail, and the Hilbert ' ...
            'prediction of Z'' and its scores are biased. Set inductance = true, or ' ...
            'remove the inductive points with DISCARD_INDUCTIVE_ROWS.'], run, max(z(1:run)));
    end
end


function f = nmll(log_sigma, y, X, XtX, Xty, P0, P1)
% Negative log marginal likelihood of y = X*x + e, x ~ N(0, W^-1),
% e ~ N(0, sigma_n^2 I), W = P0/sigma_beta^2 + P1/sigma_lambda^2, written
% with the posterior precision K = X'X/sigma_n^2 + W and mean mu:
%   -log p(y) = E(mu) + log|K|/2 - log|W|/2 + n log(sigma_n) + n/2 log(2 pi).
    p = exp(-2*log_sigma);
    W = p(2)*P0 + p(3)*P1;
    K = p(1)*XtX + W;
    [Rw, dw, failed_w] = chol_equilibrated(W);
    [Rk, dk, failed_k] = chol_equilibrated(K);
    if failed_w || failed_k
        f = Inf;
        return
    end
    mu = p(1)*(dk.*(Rk\(Rk'\(dk.*Xty))));
    r = X*mu - y;
    n = numel(y);
    f = 0.5*p(1)*(r'*r) + 0.5*mu'*(W*mu) ...
        + sum(log(diag(Rk))) - sum(log(dk)) - sum(log(diag(Rw))) + sum(log(dw)) ...
        + n*log_sigma(1) + n/2*log(2*pi);
end


function [Sigma, mu, failed] = posterior_by_qr(A, b, theta, k, M, legacy_prior)
% The Gaussian posterior of [nuisance; gamma] from the least-squares system
% [A/sigma_n; S]*x = [b/sigma_n; 0], S'*S the prior precision, without
% forming H = A'*A/sigma_n^2 + S'*S. S is block diagonal: the nuisance
% block is I/sigma_beta for the legacy prior and empty for the flat one,
% the gamma block the Cholesky factor of I/sigma_beta^2 + M/sigma_lambda^2.
% FAILED when the triangular factor is singular.
    N = size(M, 1);
    [L_gamma, bad] = chol(eye(N)/theta(2)^2 + M/theta(3)^2);
    Sigma = [];
    mu = [];
    failed = bad ~= 0;
    if failed
        return
    end
    S = [zeros(0, k), zeros(0, N); zeros(N, k), L_gamma];
    if legacy_prior
        S = [eye(k)/theta(2), zeros(k, N); S];
    end
    [Q, R] = qr([A/theta(1); S], 0);
    failed = any(~isfinite(R(:))) || rank(R) < size(R, 2);
    if failed
        return
    end
    Rinv = R\eye(size(R, 2));
    Sigma = Rinv*Rinv';
    Sigma = (Sigma + Sigma')/2;
    mu = R\(Q'*[b/theta(1); zeros(size(S, 1), 1)]);
end


function [R, d, failed] = chol_equilibrated(K)
% R'*R = D*K*D with D = diag(d), d = diag(K).^(-1/2).
    d = 1./sqrt(diag(K));
    failed = any(~isfinite(K(:))) || any(~isfinite(d));
    R = [];
    if ~failed
        [R, failed] = chol(d.*K.*d');
    end
end


function m = mean_positive_eig(P)
% Mean of the numerically positive eigenvalues of a PSD prior matrix.
    e = eig((P + P')/2);
    m = mean(e(e > 1e3*size(P, 1)*eps*max(abs(P(:)))));
end


function accepted = generator_accepted(generator)
% True if rng accepts GENERATOR as a generator name; the caller's RNG state
% is restored.
    accepted = (ischar(generator) && isrow(generator)) || (isstring(generator) && isscalar(generator));
    if accepted
        previous = rng;
        try
            rng(0, generator);
        catch
            accepted = false;
        end
        rng(previous);
    end
end


function v = radical_inverse(i, base)
% i-th element of the van der Corput sequence in BASE (Halton coordinate).
    v = 0;
    denominator = base;
    while i > 0
        v = v + mod(i, base)/denominator;
        i = floor(i/base);
        denominator = denominator*base;
    end
end
