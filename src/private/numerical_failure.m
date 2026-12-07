function failed = numerical_failure(err)
%NUMERICAL_FAILURE True for an error that a solver raises on a numerically failed problem.
%   FAILED = NUMERICAL_FAILURE(ERR) is true when the MException ERR is a
%   numerical failure of a solve: an objective that is not finite at the
%   start point (optim:*:UsrObjUndefAtX0) or a matrix that is not positive
%   definite (MATLAB:posdef). A caller that scores such a failure as Inf
%   rethrows every other error (an input of the wrong class, a cancelled
%   run, a bug), so that it is not reported as a failure of the data.

    failed = endsWith(err.identifier, ':UsrObjUndefAtX0') || ...
        strcmp(err.identifier, 'MATLAB:posdef');
end
