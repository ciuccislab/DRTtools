function f = tikhonov_objective(freq, Z, fit, x)
%TIKHONOV_OBJECTIVE Objective of the FIT_DRT solve for coefficients X.
%   F = TIKHONOV_OBJECTIVE(FREQ, Z, FIT, X) returns
%
%     ||A*x - b||^2 + lambda*x'*M*x
%
%   on the system that FIT_DRT solved for the result FIT (unit weights,
%   FREQ and Z sorted by descending frequency): the rows of FIT.data_used,
%   the active columns FIT.active, the kernel, grid, penalty and lambda of
%   FIT. X = [L; R_inf; gamma_1..gamma_N] need not be FIT.x.

    [A_re, A_im] = assemble_A(freq, fit.tau_basis, fit.epsilon, fit.rbf_type);
    A_re(:, 2) = 1;
    if fit.inductance
        A_im(:, 1) = 2*pi*freq;
    end
    order = find(strcmp(fit.penalty_type, {'0th-order L2', '1st-order L2', '2nd-order L2'})) - 1;
    M = assemble_penalty(fit.tau_basis, fit.epsilon, fit.rbf_type, order);
    A = zeros(0, numel(x));
    b = zeros(0, 1);
    if ~strcmp(fit.data_used, 'Im Data')
        A = A_re;
        b = real(Z);
    end
    if ~strcmp(fit.data_used, 'Re Data')
        A = [A; A_im];
        b = [b; imag(Z)];
    end
    active = fit.active;
    x = x(active);
    f = sum((A(:, active)*x - b).^2) + fit.lambda*(x.'*M(active, active)*x);
end
