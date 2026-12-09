function s = boundary20_score(fit, cs)
%BOUNDARY20_SCORE Score a fit of a Boundary-20 case with the study's rule.
%   S = BOUNDARY20_SCORE(FIT, CS) classifies the target component of CS (from
%   BOUNDARY20_CASE) in the FIT_DRT result FIT:
%     - gamma is evaluated with MAP_ARRAY_TO_GAMMA on a dense log-tau grid,
%       2000 points per decade, from 8/epsilon below the first to 8/epsilon
%       above the last node of the ext15 grid of FIT.freq
%       (BOUNDARY20_EXTENDED_NODES(FIT.freq, 1.5)), widened to the nodes of
%       FIT when they reach further;
%     - candidates are local maxima with a prominence of at least 1 % of
%       H_ref = R*epsilon/sqrt(pi) inside the target's catchment, which is
%       bounded by the geometric midpoints to the neighbouring true times
%       (0 and Inf at the outer ends);
%     - no candidate: 'unresolved'; more than one: 'multiple'; one:
%       'recovered' if |log10(tau_fit/tau_true)| <= 0.10, else 'displaced'.
%
%   S fields:
%     status        'recovered', 'displaced', 'multiple' or 'unresolved'
%     time_ratio    tau of the most prominent candidate over the true tau,
%                   NaN without a candidate
%     target_area   integral of gamma d(ln tau) over the catchment [ohm]
%     n_maxima      number of candidates
%
%   This is the scoring rule of the Boundary-20 study. It needs the true
%   parameters and is a test helper only.

    R = cs.R(cs.target);
    T = cs.tau(cs.target);
    others = cs.tau;
    others(cs.target) = [];
    lo = 0;
    hi = Inf;
    if any(others > T)
        hi = sqrt(T*min(others(others > T)));
    end
    if any(others < T)
        lo = sqrt(T*max(others(others < T)));
    end

    ext = boundary20_extended_nodes(fit.freq, 1.5);
    first = min(ext(1), min(fit.tau_basis));
    last = max(ext(end), max(fit.tau_basis));
    u = linspace(log(first) - 8/fit.epsilon, log(last) + 8/fit.epsilon, ...
        ceil((log(last/first) + 16/fit.epsilon)/log(10)*2000)).';
    gam = map_array_to_gamma(exp(u), fit.tau_basis, fit.x(3:end), fit.epsilon, fit.rbf_type);
    H_ref = R*fit.epsilon/sqrt(pi);
    [is_max, prom] = islocalmax(gam, 'MinProminence', 0.01*H_ref);
    in = exp(u) > lo & exp(u) < hi;
    k = find(is_max & in);

    s = struct('status', 'unresolved', 'time_ratio', NaN, ...
        'target_area', trapz(u(in), gam(in)), 'n_maxima', numel(k));
    if numel(k) > 1
        s.status = 'multiple';
    elseif isscalar(k)
        s.status = 'displaced';
        if abs(log10(exp(u(k))/T)) <= 0.10
            s.status = 'recovered';
        end
    end
    if ~isempty(k)
        [~, top] = max(prom(k));
        s.time_ratio = exp(u(k(top)))/T;
    end
end
