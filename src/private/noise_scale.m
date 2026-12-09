function [sigma, dof] = noise_scale(residual, A, P, data)
%NOISE_SCALE Noise standard deviation of a Tikhonov fit.
%   [SIGMA, DOF] = NOISE_SCALE(RESIDUAL, A, P, DATA) uses the columns A of
%   the free coefficients (those not held at a bound) and their penalty
%   lambda*M as P. With the smoother S = A*(A'A + P)^-1*A', the residual has
%   DOF = n - 2*trace(S) + trace(S'S) degrees of freedom, and
%   SIGMA = sqrt(sum(RESIDUAL.^2)/DOF). The residual is not demeaned: a
%   constant misfit is noise to the model. The traces are taken in
%   coefficient space, trace(S) = trace(X) and trace(S'S) = trace(X^2) with
%   X = (A'A + P)\A'A. An exact fit gets the floor 1e-10*max|DATA|.
%   DOF <= 0 (e.g. lambda = 0 with as many free coefficients as data) leaves
%   the noise undefined: SIGMA = NaN.

    G = A.'*A;
    [R, failed] = chol((G + P + (G + P).')/2);
    if failed
        X = pinv(G + P)*G;
    else
        X = R\(R.'\G);
    end
    dof = numel(residual) - 2*trace(X) + sum(sum(X.*X.'));
    sigma = NaN;
    if isfinite(dof) && dof > 1e3*numel(residual)*eps*max(1, trace(X))
        sigma = sqrt(sum(residual(:).^2)/dof);
        sigma = max(sigma, 1e-10*max(norm(data(:), inf), norm(residual(:), inf)));
    end
end
