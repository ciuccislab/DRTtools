function policy = extended_tau_grid(freq, tau_basis, side)
%EXTENDED_TAU_GRID Custom tau range that frees peaks pinned to the grid end.
%   POLICY = EXTENDED_TAU_GRID(FREQ, TAU_BASIS, SIDE) returns a MAKE_TAU_GRID
%   'custom_range' policy, or [] when SIDE has no pinned peak (SIDE as
%   returned by GRID_EDGE_PEAKS: -1 fast end, +1 slow end). On each side with
%   a pinned peak the range ends one decade past both the current end node
%   and the characteristic-time window [1/(2*pi*f_max), 1/(2*pi*f_min)]; the
%   other end stays where it is. The node density is that of TAU_BASIS (at
%   least 1 per decade, and at most what keeps the grid within the 2000
%   nodes of MAKE_TAU_GRID). The three values are rounded to 4 significant
%   digits so that the GUI fields show them exactly. When that rounding would
%   give more than 2000 nodes, the density is capped on the rounded range,
%   floored to 4 digits and lowered until the grid fits.

    policy = [];
    if ~any(side ~= 0)
        return
    end
    window = [1/(2*pi*max(freq)), 1/(2*pi*min(freq))];
    low = min(tau_basis);
    high = max(tau_basis);
    density = (numel(tau_basis) - 1)/log10(high/low);
    if any(side < 0)
        low = min(low, window(1))/10;
    end
    if any(side > 0)
        high = max(high, window(2))*10;
    end
    density = max(1, density);
    limit = tau_node_limit();
    capped = min(density, floor((limit - 1)/log10(high/low)));
    values = str2double(compose('%.4g', [low, high, capped]));
    % node count as MAKE_TAU_GRID computes it
    decades = log10(values(2)) - log10(values(1));
    nodes = @(d) round(decades*d) + 1;
    if nodes(values(3)) > limit
        d = floor_4g(min(density, floor((limit - 1)/decades)));
        while nodes(d) > limit
            d = floor_4g(d - 10^(floor(log10(d)) - 3));
        end
        values(3) = d;
    end
    policy = struct('mode', 'custom_range', 'tau_min_s', values(1), ...
        'tau_max_s', values(2), 'points_per_decade', values(3));
end


function d = floor_4g(x)
% X rounded down to 4 significant digits.
    step = 10^(floor(log10(x)) - 3);
    d = str2double(compose('%.4g', floor(x/step)*step));
end
