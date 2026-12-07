function [nodes, added] = extend_tau_nodes(tau_basis, decades)
%EXTEND_TAU_NODES Basis nodes extended at both ends, the nodes kept as they are.
%   [NODES, ADDED] = EXTEND_TAU_NODES(TAU_BASIS, DECADES) returns the nodes of
%   TAU_BASIS (s), sorted increasing and otherwise unchanged, with nodes
%   appended at the mean log spacing step = mean(diff(log(tau))) of the
%   sorted nodes: round(DECADES(1)*log(10)/step) below the first node (fast
%   side) and round(DECADES(2)*log(10)/step) above the last (slow side).
%   DECADES = [fast, slow] holds real finite nonnegative values in decades;
%   the caller checks them (MAKE_TAU_GRID, option tau_extension). ADDED =
%   [fast, slow] is the number of nodes added on each side.
%
%   Appending at the mean step keeps the mean log spacing, so COMPUTE_EPSILON
%   returns the same shape factor for the same coefficient (up to rounding)
%   and the basis width does not change: only the support of the grid does.
%   This is the tau_extension of pyDRTtools 2.4.3.

    tau = sort(double(tau_basis(:)), 'ascend');
    step = mean(diff(log(tau)));
    added = round(double(decades(:).')*log(10)/step);
    nodes = [tau(1)*exp(-step*(added(1):-1:1)).'; tau; tau(end)*exp(step*(1:added(2))).'];
end
