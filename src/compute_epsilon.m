function [epsilon, fwhm_decades] = compute_epsilon(tau_basis, coeff, rbf_type, shape_control)
%COMPUTE_EPSILON Shape factor of the basis functions.
%   [EPSILON, FWHM_DECADES] = COMPUTE_EPSILON(TAU_BASIS, COEFF, RBF_TYPE,
%   SHAPE_CONTROL) returns the shape factor epsilon of the RBF basis on the
%   relaxation-time nodes TAU_BASIS (s), and the basis FWHM in decades of tau.
%
%   SHAPE_CONTROL = 'FWHM Coefficient': the FWHM of each basis function in
%   ln(tau) equals the mean basis spacing divided by COEFF,
%       epsilon = COEFF*fwhm/mean(|diff(ln tau_basis)|),
%   where fwhm is the kernel's FWHM at epsilon = 1 (DRT_KERNELS). Only the
%   basis nodes enter; the measured frequencies do not.
%   SHAPE_CONTROL = 'Shape Factor': epsilon = COEFF.
%
%   FWHM_DECADES = fwhm/(epsilon*ln 10). The piecewise-linear basis does not
%   use epsilon (with 'FWHM Coefficient' it gets the nominal value
%   COEFF/spacing, with 'Shape Factor' COEFF); its FWHM is one mean basis
%   spacing, the width of a hat function.
%
%   COEFF and TAU_BASIS may be of any numeric class and are used as double,
%   so EPSILON is double. A complex COEFF raises DRTtools:InvalidEpsilon, a
%   SHAPE_CONTROL that is not text DRTtools:UnexpectedShapeControl.

    coeff = check_number(coeff, 'coeff', 'DRTtools:InvalidEpsilon', ...
        'a real finite positive scalar (the RBF coefficient)', ...
        @(v) isscalar(v) && isfinite(v) && v > 0);
    if ~(ischar(shape_control) || (isstring(shape_control) && isscalar(shape_control)))
        error('DRTtools:UnexpectedShapeControl', ['shape_control must be text, ' ...
            '''FWHM Coefficient'' or ''Shape Factor''; got %s.'], value_text(shape_control));
    end
    log_steps = diff(log(double(tau_basis(:))));
    if numel(tau_basis) < 2 || ~isnumeric(tau_basis) || ~isreal(tau_basis) || any(tau_basis(:) <= 0) || ...
            ~all(isfinite(log_steps)) || ~(all(log_steps > 0) || all(log_steps < 0))
        error('DRTtools:InvalidEpsilonGrid', ['The relaxation-time basis must have at ' ...
            'least two finite, positive, strictly monotone nodes.']);
    end
    delta = mean(abs(log_steps));
    kernel = drt_kernels(rbf_type);

    switch shape_control
        case 'FWHM Coefficient'
            epsilon = coeff*kernel.fwhm/delta;
        case 'Shape Factor'
            epsilon = coeff;
        otherwise
            error('DRTtools:UnexpectedShapeControl', ...
                'Unexpected shape_control "%s".', shape_control);
    end

    if strcmp(kernel.name, 'Piecewise linear')
        fwhm_decades = delta/log(10);
    else
        fwhm_decades = kernel.fwhm/(epsilon*log(10));
    end
end
