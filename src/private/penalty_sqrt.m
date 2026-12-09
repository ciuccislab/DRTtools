function R = penalty_sqrt(M)
%PENALTY_SQRT Square root R with R'*R = M of a symmetric PSD penalty matrix.
%   R = PENALTY_SQRT(M) uses the symmetric eigendecomposition M = V*D*V'
%   and returns R = sqrt(D_k)*V_k' over the eigenvalues above round-off,
%   1e3*n*eps(max|D|). A semidefinite M (zero nuisance rows, the null space
%   of the PWL derivative penalties) gives a rectangular R with fewer rows
%   than columns, so the augmented system [A; sqrt(lambda)*R] has no
%   redundant rows.

    M = full(M + M.')/2;
    [V, D] = eig(M, 'vector');
    keep = D > 1e3*max(1, size(M, 1))*eps(max(abs(D)));
    R = sqrt(D(keep)).*V(:, keep).';
end
