function [nodes, added, failure] = extend_tau_nodes(tau_basis, decades)
%EXTEND_TAU_NODES Basis nodes extended at both ends, the nodes kept as they are.
%   [NODES, ADDED] = EXTEND_TAU_NODES(TAU_BASIS, DECADES) returns the nodes of
%   TAU_BASIS (s), sorted increasing and otherwise unchanged, with nodes
%   appended at the mean log spacing step = mean(diff(log(tau))) of the
%   sorted nodes: round(DECADES(1)*log(10)/step) below the first node (fast
%   side) and round(DECADES(2)*log(10)/step) above the last (slow side).
%   DECADES = [fast, slow] holds real finite nonnegative values in decades;
%   the caller checks them (MAKE_TAU_GRID, option tau_extension). ADDED =
%   [fast, slow] is the number of nodes added on each side.
%   An extension past TAU_NODE_LIMIT raises DRTtools:InvalidTauGridPolicy.
%   With a third output, the advisory CHECK_TAU_GRID gets the reason in
%   FAILURE, an empty NODES and the proposed counts ADDED in this case.
%
%   Appending at the mean step keeps the mean log spacing, so COMPUTE_EPSILON
%   returns the same shape factor for the same coefficient (up to rounding)
%   and the basis width does not change: only the support of the grid does.
%   This is the tau_extension of pyDRTtools.

    tau = sort(double(tau_basis(:)), 'ascend');
    step = mean(diff(log(tau)));
    if ~isfinite(step) || step <= 0
        error('DRTtools:InvalidEpsilonGrid', ['Extending the relaxation-time ' ...
            'basis needs a finite positive mean log spacing.']);
    end
    added = round(double(decades(:).')*log(10)/step);
    failure = '';
    count = numel(tau) + sum(added);
    limit = tau_node_limit();
    if any(added > 0) && count > limit
        failure = sprintf(['tau_extension would give %d nodes at the mean ' ...
            'spacing of %.4g decades. At most %d are allowed. Reduce ' ...
            'tau_extension or use custom_range with fewer points per decade.'], ...
            count, step/log(10), limit);
        if nargout < 3
            error('DRTtools:InvalidTauGridPolicy', '%s', failure);
        end
        nodes = zeros(0, 1);
        return
    end
    nodes = [tau(1)*exp(-step*(added(1):-1:1)).'; tau; tau(end)*exp(step*(1:added(2))).'];
end
