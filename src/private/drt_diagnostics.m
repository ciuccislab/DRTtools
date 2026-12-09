function d = drt_diagnostics(freq, Z, tau_basis, tau_fine, gamma_fine, fwhm_decades)
%DRT_DIAGNOSTICS Checks of a fitted DRT against its grid and the data window.
%   D = DRT_DIAGNOSTICS(FREQ, Z, TAU_BASIS, TAU_FINE, GAMMA_FINE,
%   FWHM_DECADES) returns a struct with fields
%     margins       [fast, slow] grid margins past the characteristic window
%                   [1/(2*pi*f_max), 1/(2*pi*f_min)], in decades, as in
%                   MAKE_TAU_GRID
%     peaks         K x 2 [tau (s), gamma (ohm)] of the local maxima of gamma
%                   with a prominence of at least 1 % of max(gamma)
%     pinned        K x 1, peak with a prominence of at least 5 % of
%                   max(gamma) within min(2*FWHM, a quarter of the grid
%                   span in ln tau) of the first or last node
%     pinned_side   K x 1, -1 for a pinned peak at the fast end, +1 at the
%                   slow end, 0 otherwise (GRID_EDGE_PEAKS)
%     suggested_grid  [] without a pinned peak, else the custom_range policy
%                   one decade past the data on each pinned side
%                   (EXTENDED_TAU_GRID); FIT_DRT also sets it for the sides
%                   that its grid check flags
%     extrapolated  K x 1, peak outside the characteristic window
%     apex_hz       frequencies of the local maxima of the measured -Z''
%     apex_at_edge  the largest -Z'' is at f_max or f_min (arc not closed)
%     extrapolated_fraction  share of int gamma d(ln tau) outside the window
%     extrapolated_area  [fast, slow] int gamma d(ln tau) below 1/(2*pi*f_max)
%                   and above 1/(2*pi*f_min) [ohm], from the cumulative
%                   integral interpolated at the window ends; its sum over
%                   int gamma d(ln tau) is extrapolated_fraction up to the
%                   two display intervals that straddle the window ends
%     open_tail     -Z'' still rises towards f_min (least-squares slope
%                   against ln f over the lowest decade, at least 5 points,
%                   above 3 standard errors), or arg Z < -40 deg at f_min
%
%   Nonnegative coefficients cannot place a maximum beyond the last node, so
%   a relaxation faster (or slower) than the grid shows up as a peak pinned
%   to the edge node. A peak outside the window is an extrapolation: no
%   measured frequency constrains it, and fast mass trades off against
%   R_inf. Diffusion or blocking behaviour at low frequency (-Z'' rising,
%   phase towards -45 or -90 deg) has no finite DRT; the fit then piles
%   mass onto the slowest nodes.

    window = [1/(2*pi*max(freq)), 1/(2*pi*min(freq))];
    d.margins = [log10(window(1)) - log10(min(tau_basis)), ...
        log10(max(tau_basis)) - log10(window(2))];

    % Only maxima of at least 5 % prominence count as edge peaks; on a sparse
    % grid the reach of 2 FWHM is capped at a quarter of the grid span.
    g = gamma_fine(:);
    e = grid_edge_peaks(tau_basis, tau_fine, g, fwhm_decades);
    d.peaks = e.peaks;
    d.pinned = e.pinned;
    d.pinned_side = e.side;
    d.suggested_grid = extended_tau_grid(freq, tau_basis, e.side);
    d.extrapolated = e.peaks(:, 1) < window(1) | e.peaks(:, 1) > window(2);
    if any(d.pinned)
        within = '2 basis widths';
        if e.reach < 2*fwhm_decades
            within = 'a quarter of the grid span';
        end
        warning('DRTtools:GridEdgePeak', ['A DRT peak at tau = %.3g s lies within ' ...
            '%s of the end of the tau grid and may be pinned to it. ' ...
            'A custom tau range that reaches past the data moves the grid end: ' ...
            'diagnostics.suggested_grid is one decade past the data on that side, ' ...
            'and extend_on_edge_peak = true refits on it.'], ...
            d.peaks(find(d.pinned, 1), 1), within);
    end

    y = -imag(Z(:));
    a = find(islocalmax(y, 'MinProminence', 0.05*max(abs(y))));
    [~, top] = max(y);
    d.apex_at_edge = top == 1 || top == numel(y);
    if d.apex_at_edge
        a = union(a, top);
    end
    d.apex_hz = freq(a);

    u = log(tau_fine(:));
    outside = tau_fine(:) < window(1) | tau_fine(:) > window(2);
    total = trapz(u, g);
    d.extrapolated_fraction = NaN;
    if total > 0
        d.extrapolated_fraction = 1 - trapz(u(~outside), g(~outside))/total;
    end
    d.extrapolated_area = [0, 0];
    if numel(u) > 1
        cumulative = cumtrapz(u, g);
        at = interp1(u, cumulative, log(window), 'linear');
        at(log(window) <= u(1)) = 0;
        at(log(window) >= u(end)) = cumulative(end);
        d.extrapolated_area = [at(1), cumulative(end) - at(2)];
    end

    % A rise must be significant: three noisy values are in rising order one
    % time in six. Fit -Z'' against ln(1/f) over the lowest decade (at least
    % 5 points); the tail rises if the slope exceeds 3 standard errors.
    n = numel(y);
    m = min(n, max(5, nnz(freq <= 10*freq(n))));
    x = -log(reshape(freq(n-m+1:n), [], 1));
    x = x - mean(x);
    t = y(n-m+1:n) - mean(y(n-m+1:n));
    slope = (x.'*t)/(x.'*x);
    r = t - slope*x;
    rising = slope > 3*sqrt((r.'*r)/(m - 2)/(x.'*x));
    d.open_tail = rising || angle(Z(n))*180/pi < -40;
    if d.open_tail
        warning('DRTtools:OpenLowFrequencyTail', ['-Z'''' is still rising or the ' ...
            'phase is below -40 deg at the lowest frequency (%.3g Hz). A DRT cannot ' ...
            'represent diffusion or blocking behaviour; truncate the low-frequency ' ...
            'tail or use relative weights.'], freq(n));
    end
end
