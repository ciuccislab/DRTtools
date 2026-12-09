function [freq, Z, gamma, tau] = make_zarc_data(stride)
%MAKE_ZARC_DATA Return a synthetic ZARC impedance and its analytic DRT.
%   [FREQ, Z, GAMMA, TAU] = MAKE_ZARC_DATA() uses a descending,
%   logarithmically spaced frequency grid. GAMMA is evaluated at
%   TAU = 1./(2*pi*FREQ) and is a density with respect to log(TAU).
%
%   MAKE_ZARC_DATA(STRIDE) returns every STRIDE-th sample of that grid,
%   starting with the first one.

    if nargin < 1
        stride = 1;
    end
    R_inf = 5;
    R_ct = 50;
    tau_0 = 1e-2;
    phi = 0.8;

    freq = logspace(5, -3, 121).';
    tau = 1./(2*pi*freq);
    omega = 2*pi*freq;

    Z = R_inf + R_ct./(1 + (1i*omega*tau_0).^phi);
    gamma = R_ct/(2*pi)*sin((1-phi)*pi) ./ ...
        (cosh(phi*log(tau/tau_0)) - cos((1-phi)*pi));

    selected = 1:stride:numel(freq);
    freq = freq(selected);
    Z = Z(selected);
    gamma = gamma(selected);
    tau = tau(selected);
end
