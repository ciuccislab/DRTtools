function [tau_basis, description] = resolve_tau_grid(freq, opts)
%RESOLVE_TAU_GRID Basis nodes from the tau_grid option of FIT_DRT or FIT_BHT.
%   An explicit grid is used as given (sorted); one with fewer than two nodes,
%   the empty one included, raises DRTtools:InvalidEpsilonGrid, as COMPUTE_EPSILON
%   does for other invalid grids, and so does a complex one; a grid of
%   another numeric class is used as double. A policy builds the grid for
%   the fit's own basis (rbf_type, coeff_value, shape_control), so its margin
%   follows the basis width.

    policy = opts.tau_grid;
    if isnumeric(policy)
        if numel(policy) < 2
            error('DRTtools:InvalidEpsilonGrid', ['An explicit tau_grid needs at least ' ...
                'two nodes [s]; got %d. Leave tau_grid out for the default grid.'], ...
                numel(policy));
        elseif ~isreal(policy)
            error('DRTtools:InvalidEpsilonGrid', ['An explicit tau_grid must hold ' ...
                'real nodes [s]; got a complex array.']);
        end
        tau_basis = sort(double(policy(:)));
        description = struct('policy', 'explicit', 'tau_min_s', tau_basis(1), ...
            'tau_max_s', tau_basis(end), 'N_taus', numel(tau_basis));
        return
    end
    if ischar(policy) || (isstring(policy) && isscalar(policy))
        policy = struct('mode', char(policy));
    elseif ~(isstruct(policy) && isscalar(policy))
        error('DRTtools:InvalidTauGridPolicy', ['tau_grid must be explicit nodes [s], ' ...
            'a policy name (text) or a policy struct; got %s.'], value_text(policy));
    end
    for name = {'rbf_type', 'coeff_value', 'shape_control'}
        if ~isfield(policy, name{1})
            policy.(name{1}) = opts.(name{1});
        end
    end
    [tau_basis, description] = make_tau_grid(freq, policy);
end
