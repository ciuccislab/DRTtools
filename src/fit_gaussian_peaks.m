function [p, gamma_fit, report] = fit_gaussian_peaks(tau_fine, gamma_target, peak_count, opts)
%FIT_GAUSSIAN_PEAKS Deconvolve a DRT into Gaussian peaks in ln(tau).
%   [P, GAMMA_FIT, REPORT] = FIT_GAUSSIAN_PEAKS(TAU_FINE, GAMMA_TARGET,
%   PEAK_COUNT, OPTS) fits
%
%     gamma(tau) = sum_k h_k * exp(-(ln(tau) - mu_k)^2 / (2*sigma_k^2))
%
%   to GAMMA_TARGET [ohm] on TAU_FINE [s] by least squares. P is 3 x n with
%   rows [h; mu; sigma]: height h [ohm], position mu = ln(tau_k / 1 s) and
%   width sigma in ln(tau), sorted by mu. The resistance of peak k is
%   h_k*sqrt(2*pi)*sigma_k. GAMMA_FIT is the fitted curve on TAU_FINE.
%
%   Peaks are added one at a time. Each new peak starts at the largest
%   positive residual (target - fit), with width d, the mean ln-spacing of
%   the measured frequencies. All peaks are then refitted together by fmincon
%   (SQP, analytic gradient) with h >= 0, mu inside the TAU_FINE range and
%   sigma in [0.1*d, span of ln(TAU_FINE)]. DRTtools:NoPositivePeakResidual
%   is an error if GAMMA_TARGET has no positive value, so that not even the
%   first peak can start, and a warning if no residual is positive after a
%   later peak: the fit then stops with fewer peaks. An
%   optimizer exit flag <= 0 gives warning DRTtools:PeakFitNotConverged.
%   REPORT records both: a struct with peak_count (PEAK_COUNT as requested)
%   and exitflags (the fmincon exit flag after each added peak, one per
%   peak of P). Fewer exitflags than peak_count means the fit stopped early;
%   EXPORT_DRT (option peak_report) lists the two warnings from it.
%
%   OPTS fields (all optional):
%     freq            measured frequencies [Hz]. They set d and limit
%                     PEAK_COUNT to MAX_GAUSSIAN_PEAK_COUNT(freq). Default
%                     []: TAU_FINE is used in their place.
%     max_iterations  fmincon iteration limit per added peak, a positive
%                     integer (default 1e5)
%   TAU_FINE, GAMMA_TARGET, PEAK_COUNT and the numeric options may be of any
%   real numeric class (single, int32, ...); they are used as double.
%     verbose         print progress (default false)
%
%   FIT_GAUSSIAN_PEAKS needs the Optimization Toolbox (optimoptions,
%   fmincon). Before anything else it calls CHECK_OPTIMIZATION_TOOLBOX,
%   which raises DRTtools:MissingToolbox, naming the missing functions, when
%   the toolbox is not licensed or not installed.
%
%   See also MAX_GAUSSIAN_PEAK_COUNT, FIT_DRT.

    % fmincon is the one function of the peak fit that base MATLAB lacks
    check_optimization_toolbox('fit_gaussian_peaks', {'optimoptions', 'fmincon'});
    if nargin < 4
        opts = [];
    end
    opts = check_options(opts, struct('freq', [], 'max_iterations', 1e5, ...
        'verbose', false), 'fit_gaussian_peaks');
    check_grid(tau_fine, 2, 'tau_fine');
    sample = opts.freq;
    if isempty(sample)
        sample = tau_fine;
    else
        check_grid(sample, 3, 'freq');
    end
    if ~isnumeric(gamma_target) || ~isreal(gamma_target) || ...
            numel(gamma_target) ~= numel(tau_fine) || any(~isfinite(gamma_target(:)))
        error('DRTtools:InvalidPeakFitData', ...
            'gamma_target must be real and finite, with one value per tau_fine value.');
    end
    tau_fine = double(tau_fine);
    sample = double(sample);
    gamma_target = double(gamma_target);
    n_max = max_gaussian_peak_count(sample);
    if ~isnumeric(peak_count) || ~isscalar(peak_count) || ~isreal(peak_count) || ...
            peak_count ~= fix(peak_count) || peak_count < 1 || peak_count > n_max
        error('DRTtools:InvalidPeakCount', ['Peak count must be an integer from 1 ' ...
            'to %d: three parameters per peak need three measured frequencies, ' ...
            'and the count is capped at 10.'], n_max);
    end
    peak_count = double(peak_count);
    opts.max_iterations = check_number(opts.max_iterations, 'max_iterations', ...
        'DRTtools:InvalidOptions', 'a positive integer', ...
        @(v) isscalar(v) && v >= 1 && v == fix(v));

    % fmincon's tolerances are absolute: fit the target scaled to a maximum
    % of 1 and scale the heights back at the end, so that the peaks do not
    % depend on the impedance unit. Centres and widths are unit-free.
    log_tau = log(tau_fine(:));
    scale = max(abs(gamma_target(:)));
    if ~(scale > 0)
        scale = 1;
    end
    target = gamma_target(:)/scale;
    log_sample = log(sample(:));
    d = (max(log_sample) - min(log_sample))/(numel(sample) - 1);
    span = max(log_tau) - min(log_tau);
    if 0.1*d > span
        error('DRTtools:InvalidPeakFitData', ['The tau_fine range (%.3g in ln tau) ' ...
            'is narrower than the minimum peak width 0.1*d = %.3g.'], span, 0.1*d);
    end
    lb_peak = [0, min(log_tau), 0.1*d];
    ub_peak = [Inf, max(log_tau), span];

    % A residual counts as positive only above rounding of the scaled target.
    tol = 1e-10;
    solver = optimoptions('fmincon', 'Algorithm', 'sqp', 'Display', 'off', ...
        'SpecifyObjectiveGradient', true, 'OptimalityTolerance', 1e-12, ...
        'ConstraintTolerance', 1e-8, 'FunctionTolerance', 1e-14, ...
        'StepTolerance', 1e-14, 'MaxFunctionEvaluations', 1e5, ...
        'MaxIterations', opts.max_iterations);

    q = zeros(1, 0);
    fitted = zeros(size(log_tau));
    exitflags = zeros(1, 0);
    for n = 1:peak_count
        [h, k] = max(target - fitted);
        if h <= tol
            if n == 1
                error('DRTtools:NoPositivePeakResidual', ...
                    'gamma_target has no positive value, so no peak can be fitted.');
            end
            warning('DRTtools:NoPositivePeakResidual', ['No positive residual is ' ...
                'left after %d of %d peaks; returning %d peaks.'], n-1, peak_count, n-1);
            break
        end
        if opts.verbose
            fprintf('working on peak %d/%d\n', n, peak_count);
        end
        q0 = [q, h, log_tau(k), min(d, span)];
        [q, ~, exitflag] = fmincon(@(x) objective(log_tau, target, x), q0, ...
            [], [], [], [], repmat(lb_peak, 1, n), repmat(ub_peak, 1, n), [], solver);
        exitflags(end + 1) = exitflag; %#ok<AGROW> one per added peak, at most 10
        if exitflag <= 0
            warning('DRTtools:PeakFitNotConverged', ['Peak fit %d of %d stopped ' ...
                'before convergence (fmincon exit flag %d).'], n, peak_count, exitflag);
        end
        fitted = gaussians(log_tau, q);
    end

    p = reshape(q, 3, []);
    p(1, :) = scale*p(1, :);
    [~, order] = sort(p(2, :));
    p = p(:, order);
    gamma_fit = gaussians(log_tau, p(:));
    report = struct('peak_count', peak_count, 'exitflags', exitflags);
end

function check_grid(x, n_min, name)
    if ~isnumeric(x) || ~isreal(x) || ~isvector(x) || numel(x) < n_min || ...
            any(~isfinite(x(:))) || any(x(:) <= 0) || numel(unique(x)) ~= numel(x)
        error('DRTtools:InvalidPeakFitData', ...
            '%s must hold at least %d distinct, finite, positive values.', name, n_min);
    end
end

function [f, g] = objective(log_tau, target, q)
% Squared residual and its exact gradient 2*J'*r.
    [model, J] = gaussians(log_tau, q);
    r = model - target;
    f = r.'*r;
    g = 2*(J.'*r);
end

function [model, J] = gaussians(log_tau, q)
% Sum of Gaussians in ln(tau) and its Jacobian with respect to q = [h mu sigma ...].
    J = zeros(numel(log_tau), numel(q));
    for i = 1:3:numel(q)
        dx = log_tau - q(i+1);
        b = exp(-dx.^2/(2*q(i+2)^2));
        J(:, i) = b;
        J(:, i+1) = q(i)*b.*dx/q(i+2)^2;
        J(:, i+2) = q(i)*b.*dx.^2/q(i+2)^3;
    end
    model = J(:, 1:3:end)*reshape(q(1:3:end), [], 1);
end
