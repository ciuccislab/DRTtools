function tau = boundary20_extended_nodes(freq, decades)
%BOUNDARY20_EXTENDED_NODES The reciprocal-frequency grid extended at both ends.
%   TAU = BOUNDARY20_EXTENDED_NODES(FREQ, DECADES) returns the nodes 1./FREQ,
%   sorted increasing, with nodes appended at the mean log spacing of those
%   nodes, round(DECADES*log(10)/step) of them on each side. With DECADES =
%   1.5 this is the ext15 grid of the Boundary-20 study (the study's pairing:
%   only the support changes, the shape factor epsilon of the fit does not).
%   Passed to FIT_DRT as an explicit tau_grid.

    tau0 = sort(1./freq(:));
    step = mean(diff(log(tau0)));
    n = round(decades*log(10)/step);
    tau = [tau0(1)*exp(-step*(n:-1:1)).'; tau0; tau0(end)*exp(step*(1:n)).'];
end
