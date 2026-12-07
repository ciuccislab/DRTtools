function e = grid_edge_peaks(tau_basis, tau_fine, gamma, fwhm_decades)
%GRID_EDGE_PEAKS Peaks of a DRT and those pinned to the end of its grid.
%   E = GRID_EDGE_PEAKS(TAU_BASIS, TAU_FINE, GAMMA, FWHM_DECADES) returns
%     peaks   K x 2 [tau (s), gamma (ohm)] of the local maxima of GAMMA on
%             TAU_FINE with a prominence of at least 1 % of max(GAMMA)
%     pinned  K x 1, a peak with a prominence of at least 5 % of max(GAMMA)
%             within REACH of the first or last node
%     side    K x 1, -1 for a pinned peak at the fast end (first node), +1
%             at the slow end, 0 when not pinned
%     reach   min(2*FWHM_DECADES, a quarter of the grid span), in decades
%   Smaller maxima are ripples and are never pinned. A basis with
%   nonnegative weights cannot put a maximum beyond its end nodes, so a
%   relaxation faster or slower than the grid shows up as a pinned peak.

    g = gamma(:);
    k = zeros(0, 1);
    prominent = false(0, 1);
    if max(g) > 0
        [is_max, prominence] = islocalmax(g, 'MinProminence', 0.01*max(g));
        k = find(is_max);
        prominent = prominence(k) >= 0.05*max(g);
    end
    e.peaks = [tau_fine(k), g(k)];
    edge = log10([min(tau_basis), max(tau_basis)]);
    e.reach = min(2*fwhm_decades, (edge(2) - edge(1))/4);
    distance = abs(log10(tau_fine(k)) - edge);
    e.pinned = prominent & min(distance, [], 2) <= e.reach;
    e.side = zeros(numel(k), 1);
    fast = distance(:, 1) <= distance(:, 2);
    e.side(e.pinned & fast) = -1;
    e.side(e.pinned & ~fast) = 1;
end
