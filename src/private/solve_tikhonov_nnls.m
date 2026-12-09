function [x, y, exitflag, C, d] = solve_tikhonov_nnls(A, b, R, lambda)
%SOLVE_TIKHONOV_NNLS Nonnegative Tikhonov least squares with column scaling.
%   [X, Y, EXITFLAG, C, D] = SOLVE_TIKHONOV_NNLS(A, B, R, LAMBDA) minimizes
%
%     || A*x - b ||^2 + LAMBDA*||R*x||^2,   x >= 0,
%
%   as the augmented least-squares problem C = [A; sqrt(LAMBDA)*R],
%   D = [B; 0], with the columns of C scaled to unit norm so that L, R_inf
%   and gamma are on one scale. The active-set solver LSQNONNEG runs to the
%   exact minimum on D/||D||, so that its stopping tolerance is relative to
%   the data; its result is then polished by a QR solve on its free set
%   (kept when it is well conditioned and all its entries are positive), so
%   that the same problem gives the same solution bit for bit. Y is the
%   solution in scaled coordinates and X = scale.*Y. A zero-norm column
%   keeps scale 1. The caller checks
%   EXITFLAG (<= 0 on failure, i.e. the LSQNONNEG iteration limit) and the
%   finiteness of Y; this function does not raise on a failed solve.

    C = [A; sqrt(lambda)*R];
    d = [b; zeros(size(C, 1) - numel(b), 1)];
    scale = 1./sqrt(sum(C.^2, 1));
    scale(~isfinite(scale)) = 1;
    Cs = C.*scale;
    % LSQNONNEG stops on an absolute gradient tolerance; solving for unit
    % ||d|| makes it relative, so that the result does not depend on the unit
    % of the impedance.
    d_norm = norm(d);
    if ~(d_norm > 0)
        d_norm = 1;
    end
    [y, ~, ~, exitflag] = lsqnonneg(Cs, d/d_norm);
    % Multithreaded LSQNONNEG (and backslash, its pivoted QR) can differ in
    % the last bits between calls; the unpivoted economy QR does not.
    P = y > 0;
    if any(P)
        [Q, Rq] = qr(Cs(:, P), 0);
        if rcond(Rq) > numel(d)*eps
            yP = Rq\(Q.'*(d/d_norm));
            if all(yP > 0)
                y(P) = yP;
            end
        end
    end
    y = d_norm*y;
    x = scale(:).*y;
end
