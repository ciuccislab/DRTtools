function [x, y, labels] = drt_display(tau, gamma, type, opts)
%DRT_DISPLAY DRT in one of the six display coordinates.
%   [X, Y, LABELS] = DRT_DISPLAY(TAU, GAMMA, TYPE) converts gamma(ln tau)
%   [ohm] on the relaxation times TAU [s] to display type TYPE, the code
%   used by the GUI menu and the export. LABELS = {x label, y label}.
%
%     TYPE  X                          Y
%      1    tau [s]                    gamma(ln tau) [ohm]
%      2    f_char = 1/(2*pi*tau) [Hz] gamma(ln tau) [ohm]
%      3    tau [s]                    g_tau = gamma/tau [ohm/s]
%      4    f_char [Hz]                g_f = gamma/f_char [ohm/Hz]
%      5    1/tau [1/s]                gamma(ln tau) [ohm]
%      6    1/tau [1/s]                g_(1/tau) = gamma*tau [ohm s]
%
%   The densities g carry the Jacobian of the change of variable, so that
%   gamma d(ln tau) = g_tau dtau = g_f df_char = g_(1/tau) d(1/tau) (in
%   magnitude) and each one integrates to the same polarization resistance.
%
%   GAMMA has the shape of TAU, or one column per curve when TAU is a
%   column. When TAU and GAMMA are vectors of one length in different
%   orientations, Y takes the shape of TAU; vectors of different lengths
%   raise DRTtools:InvalidDRTType.
%
%   [X, Y, LABELS] = DRT_DISPLAY(TAU, GAMMA, TYPE, OPTS) with the option
%   impedance_unit (default [], the ohm) writes that unit in LABELS in place
%   of ohm: the ohm or the ohm times an area, as READ_EIS_FILE gives it in
%   INFO.impedance_unit (for example U+03A9 cm^2); X and Y do not change.
%   Other units raise DRTtools:InvalidOptions.

    if nargin < 4
        opts = [];
    end
    opts = check_options(opts, struct('impedance_unit', []), 'drt_display');
    unit = tex_label('\Omega', opts.impedance_unit);
    if isvector(tau) && isvector(gamma) && ~isscalar(tau) && ~isscalar(gamma)
        if numel(gamma) ~= numel(tau)
            error('DRTtools:InvalidDRTType', ['tau and gamma must hold one value ' ...
                'per relaxation time; got %d and %d values.'], numel(tau), numel(gamma));
        end
        gamma = reshape(gamma, size(tau));
    end
    gamma_label = ['\gamma(ln \tau) / ' unit];
    tau_label = '\tau / s';
    f_label = '{\itf}_{char} / Hz';
    rate_label = '\tau^{\minus1} / s^{\minus1}';
    f_char = 1./((2*pi).*tau);
    switch type
        case 1
            x = tau;      y = gamma;          labels = {tau_label, gamma_label};
        case 2
            x = f_char;   y = gamma;          labels = {f_label, gamma_label};
        case 3
            x = tau;      y = gamma./tau;     labels = {tau_label, ...
                ['{\itg}_{\tau}(\tau) / (' unit ' s^{\minus1})']};
        case 4
            x = f_char;   y = gamma./f_char;  labels = {f_label, ...
                ['{\itg}_{f}({\itf}_{char}) / (' unit ' Hz^{\minus1})']};
        case 5
            x = 1./tau;   y = gamma;          labels = {rate_label, gamma_label};
        case 6
            x = 1./tau;   y = gamma.*tau;     labels = {rate_label, ...
                ['{\itg}_{1/\tau}(\tau^{\minus1}) / (' unit ' s)']};
        otherwise
            error('DRTtools:InvalidDRTType', 'The DRT display type must be 1 to 6.');
    end
end
