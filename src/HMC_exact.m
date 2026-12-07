function [Xs, bounce_count, stats] = HMC_exact(F, g, M, mu_r, cov, L, initial_X, ...
    max_reflections, progress, stuck_limit, random_time)

% Implementation of the algorithm described in http://arxiv.org/abs/1208.4118
% Author: Ari Pakman
% Source: https://github.com/aripakman/hmc-tmg
%
% MIT License
%
% Copyright (c) 2020 Ari Pakman
%
% Permission is hereby granted, free of charge, to any person obtaining a copy
% of this software and associated documentation files (the "Software"), to deal
% in the Software without restriction, including without limitation the rights
% to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
% copies of the Software, and to permit persons to whom the Software is
% furnished to do so, subject to the following conditions:
%
% The above copyright notice and this permission notice shall be included in all
% copies or substantial portions of the Software.
%
% THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
% IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
% FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
% AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
% LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
% OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
% SOFTWARE.
%
% DRTtools modifications (not part of the upstream version): equilibrated
% Cholesky factor in both modes; a trajectory that ends outside the region or
% exceeds the reflection cap is a self-transition (the chain stays where it
% is) instead of being retried; every draw is checked in physical
% coordinates; the initial state is not returned; failures raise errors
% instead of returning NaN; no console output; an optional progress handle;
% per-transition acceptance statistics and an optional stuck-chain abort; an
% optional random travel time.

% Returns samples from a d-dimensional Gaussian with m constraints given by  F*X+g >0
% If cov == true
% then M is the covariance and the mean is mu = mu_r
% if cov== false
% then M is the precision matrix and the log-density is -1/2 X'*M*X + r'*X

% Input
% F:          m x d matrix
% g:          m x 1 vector
% M           d x d matrix, must be symmmetric and definite positive
% mu_r        d x 1 vector.
% cov:        see explanation above
% L:          number of transitions; one sample is stored after each
% initial_X   d x 1 vector. Must satisfy the constraint strictly.
% max_reflections  reflections allowed per trajectory (default 10000)
% progress    [] or a handle called as progress(i, L) after every 1/20 of the
%             transitions; it may raise an error to stop the chain
% stuck_limit [] (default, no limit) or a count K: if, after the first K
%             transitions, more than half of them reached max_reflections
%             or fewer than max(1, ceil(K/20)) moved the chain, stop with
%             the error DRTtools:HMCChainStuck instead of running the
%             remaining ones: such a chain hardly mixes, and every capped
%             trajectory costs max_reflections bounces
% random_time false (default): every trajectory runs for the time pi/2, as
%             upstream. true: the time is drawn uniformly from (0, pi/2)
%             for each transition, independently of the state, so the
%             target distribution is unchanged. Short trajectories bounce
%             less; on posteriors whose mean lies outside the region with
%             nearly parallel walls this halves the reflections and lets
%             chains move that the fixed time leaves stuck.

% Output
% Xs:      d x L matrix, each column is a sample (physical coordinates)
% bounce_count:  number of times the particle bounced
% stats:   struct with fields
%            accepted  1 x L logical, true where transition i moved the
%                      chain (false: a self-transition, Xs(:,i) repeats the
%                      previous state)
%            capped    number of trajectories that hit max_reflections

if nargin < 8 || isempty(max_reflections)
    max_reflections = 10000;
end
if nargin < 9
    progress = [];
end
if nargin < 10 || isempty(stuck_limit)
    stuck_limit = Inf;
end
if nargin < 11 || isempty(random_time)
    random_time = false;
end
min_moves = max(1, ceil(stuck_limit/20));
progress_step = ceil(L/20);
g = full(g(:));
mu_r = mu_r(:);
initial_X = initial_X(:);
d = numel(initial_X);
if size(F,1) ~= numel(g) || size(F,2) ~= d || size(M,1) ~= d || numel(mu_r) ~= d
    error('DRTtools:InvalidHMCConstraints', ...
        'HMC_exact needs F (m x d), g (m x 1), M (d x d) and mu_r, initial_X (d x 1).');
end
if any(~(F*initial_X + g > 0))
    error('DRTtools:InvalidHMCInitialCondition', ...
        'The initial state must satisfy F*X + g > 0 strictly.');
end

%% go to a whitened frame

% M = R'*R through the Cholesky factor of D*M*D, D = diag(M)^(-1/2): the
% equilibrated matrix factors even when L, R_inf and gamma have very
% different scales or lambda is small.
D = 1./sqrt(max(diag(M), realmin));
[Rs, failed] = chol((D.*M.*D.' + (D.*M.*D.').')/2);
if failed
    error('DRTtools:HMCPrecisionFailure', ...
        'The HMC covariance or precision is not numerically positive definite.');
end
R = Rs./D.';
F_phys = F;
g_phys = g;

if cov
    mu = mu_r;
    F = F*R';
    initial_X = R'\(initial_X - mu);
else
    mu = R\(R'\mu_r);
    F = F/R;
    initial_X = R*(initial_X - mu);
end
g = g + F_phys*mu;

bounce_count = 0;
nearzero = 10000*eps;

% Unsparcify the linear constraints. Along a trajectory F*X and F*V are
% updated from FF = F*F' (one column per reflection) instead of being
% recomputed, because a trajectory can bounce thousands of times.
F = full(F);
Ft = F';
FF = F*Ft;
F2 = diag(FF);     % squared norm of the rows of F, needed for reflecting the velocity

%% Sampling loop

last_X = initial_X;
last_physical = to_physical(initial_X, R, mu, cov);
Xs = zeros(d,L);
capped = 0;
accepted = false(1,L);

for i = 1:L

    if ~isempty(progress) && mod(i, progress_step) == 0
        progress(i, L);
    end
    if i == stuck_limit+1 && (nnz(accepted) < min_moves || capped > stuck_limit/2)
        error('DRTtools:HMCChainStuck', ['%d of the first %d HMC trajectories ' ...
            'reached %d reflections and %d moved the chain.'], ...
            capped, stuck_limit, max_reflections, nnz(accepted));
    end
    stop = 0;
    j = 0;
    reflections = 0;
    V0 = randn(d,1);   % initial velocity
    X = last_X;

    T = pi/2;          % total time the particle will move
    if random_time
        T = T*rand;
    end
    tt = 0;            % records how much time the particle already moved
    fa = F*V0;
    fb = F*X;

    while true
        a = V0;
        b = X;

        U = sqrt(fa.^2 + fb.^2);
        inds = find(abs(g./U)<=1); % these are the walls that may be hit

        % find the first time constraint becomes zero
        if ~isempty(inds)
            phn = atan2(-fa(inds),fb(inds));          % -pi < phi < +pi
            t1 = -phn + acos(-g(inds)./U(inds));  % time at which coordinates hit the walls

            % after a reflection at wall j, do not find wall j again at time
            % zero (or 2*pi) through numerical error
            if j>0
                t1(inds==j & (abs(t1) < nearzero | abs(t1-2*pi) < nearzero)) = Inf;
            end

            [mt, m_ind] = min(t1);
            j = inds(m_ind);  % index in the full vector of dim-m
        else
            mt = T;
        end

        tt = tt+mt;
        if tt>=T
            mt = mt-(tt-T);
            stop = 1;
        end

        % move the particle a time mt
        s = sin(mt);
        c = cos(mt);
        X = a*s + b*c;
        V = a*c - b*s;

        if stop || reflections >= max_reflections
            break;
        end

        % compute reflected velocity
        fV = fa*c - fb*s;
        fb = fa*s + fb*c;
        qj = fV(j)/F2(j);
        V0 = V - 2*qj*Ft(:,j);
        fa = fV - 2*qj*FF(:,j);
        bounce_count = bounce_count+1;
        reflections = reflections+1;
    end

    % The trajectory gives a new state only if it finished inside the region
    % (in the whitened frame); otherwise the chain stays put for this
    % transition. The draw is then checked in physical coordinates, where
    % back-transformation roundoff of at most 1e-12 of the row scale is
    % projected onto the wall; anything larger is an error.
    if ~stop
        capped = capped+1;
        Xs(:,i) = last_physical;
        continue
    end
    x = to_physical(X, R, mu, cov);
    c = F_phys*x + g_phys;
    tolerance = 1e-12*(abs(F_phys)*(abs(x - mu) + abs(mu)) + abs(g_phys));
    if any(~isfinite(X)) || any(~isfinite(c)) || any(c < -tolerance)
        error('DRTtools:HMCInfeasibleDraw', ['HMC transition %d left the ' ...
            'constrained region beyond roundoff (minimum F*x+g = %g).'], i, min(c));
    end
    if all(F*X + g > 0)
        for k = find(c < 0).'
            x = x - F_phys(k,:)'*(c(k)/(F_phys(k,:)*F_phys(k,:)'));
        end
        last_X = X;
        last_physical = x;
        accepted(i) = true;
    end
    Xs(:,i) = last_physical;
end

if capped > 0
    warning('DRTtools:HMCReflectionLimit', ['%d of %d HMC trajectories reached ' ...
        '%d reflections and were kept as self-transitions.'], capped, L, max_reflections);
end
stats = struct('accepted', accepted, 'capped', capped);

end


function x = to_physical(X, R, mu, cov)
% transform back to the unwhitened frame
if cov
    x = R'*X + mu;
else
    x = R\X + mu;
end
end
