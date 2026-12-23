function count = tau_node_limit()
%TAU_NODE_LIMIT Maximum size of a generated relaxation-time basis.
%   Each fit uses several dense matrices of this order. Check the count
%   before allocating the nodes, including for optional support checks.
%   An explicit tau_grid vector remains under the caller's control.
    count = 2000;
end
