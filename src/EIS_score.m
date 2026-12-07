function [scores, bands] = EIS_score(freq, Z, out_re, out_im, N_MC)
%EIS_SCORE Quality scores of a Bayesian Hilbert-transform (BHT) fit.
%   SCORES = EIS_SCORE(FREQ, Z, OUT_RE, OUT_IM, N_MC) compares the fit of the
%   real part (OUT_RE) with the fit of the imaginary part (OUT_IM), the
%   out_dict_real and out_dict_imag fields of FIT_BHT. Every score is in
%   [0, 1]; 1 means that the data agree with the Kramers-Kronig relations.
%
%     s_res_re, s_res_im  3x1 fractions of the measured Z' (Z'') within 1, 2
%                         and 3 standard deviations of the Hilbert prediction
%     s_mu_re, s_mu_im    1 - |mu_DRT - mu_H|/(|mu_DRT| + |mu_H|) of the
%                         DRT-fitted and the Hilbert-predicted part
%     s_HD_re, s_HD_im    1 - mean Hellinger distance of their marginals
%     s_JSD_re, s_JSD_im  1 - mean Jensen-Shannon divergence of the
%                         marginals / log(2), by Monte Carlo with N_MC draws
%                         per marginal from the current RNG stream; N_MC
%                         is a positive integer, else
%                         DRTtools:InvalidBHTScoreInput
%
%   The prediction of Z' is R_inf plus the transform of the imaginary fit;
%   that of Z'' is 2*pi*f*L plus the transform of the real fit. The band of
%   each residual adds the variance of these terms to the noise variance of
%   the same data part, sigma_n of OUT_RE for Z' and of OUT_IM for Z''. The
%   published BHT (and 2.0.10) swaps the two noises; set the field
%   published_noise_assignment = true in OUT_RE to reproduce it.
%
%   [SCORES, BANDS] = EIS_SCORE(...) also returns mu_R_inf, cov_R_inf,
%   mu_L_0, cov_L_0, cov_Z_H_re, cov_Z_H_im, the predictions mu_Z_H_re_agm and
%   mu_Z_H_im_agm, their standard deviations band_re_agm and band_im_agm,
%   and the residuals res_H_re and res_H_im (prediction - data).
%
%   OUT_RE and OUT_IM need mu_Z_DRT, Sigma_Z_DRT, mu_Z_H, Sigma_Z_H,
%   mu_gamma, Sigma_gamma and theta (theta(1) = sigma_n). The first
%   nuisance_count (default 1) entries of mu_gamma are R_inf, or L.
%
%   See also FIT_BHT.

    mu_drt = {out_re.mu_Z_DRT(:), out_im.mu_Z_DRT(:)};
    mu_h = {out_im.mu_Z_H(:), out_re.mu_Z_H(:)};   % Hilbert predictions of Z', Z''
    var_drt = {diag(out_re.Sigma_Z_DRT), diag(out_im.Sigma_Z_DRT)};
    var_h = {diag(out_im.Sigma_Z_H), diag(out_re.Sigma_Z_H)};
    variances = [var_drt{:}; var_h{:}];
    if ~isequal(size(variances), [2*numel(freq), 2]) || any(~(variances(:) > 0)) || ...
            any(~isfinite(variances(:)))
        error('DRTtools:InvalidBHTScoreInput', ['EIS_score needs one mean and one ' ...
            'finite positive variance per frequency.']);
    end
    if ~(isnumeric(N_MC) && isreal(N_MC) && isscalar(N_MC) && isfinite(N_MC) && ...
            N_MC >= 1 && N_MC == fix(N_MC))
        got = ['a ' class(N_MC)];
        if isnumeric(N_MC)
            got = mat2str(N_MC);
        end
        error('DRTtools:InvalidBHTScoreInput', ['EIS_score needs N_MC to be a ' ...
            'positive integer; got %s.'], got);
    end

    bands = residual_bands(freq(:), Z(:), out_re, out_im);
    jsd_re = jsd(mu_drt{1}, var_drt{1}, mu_h{1}, var_h{1}, N_MC);
    jsd_im = jsd(mu_drt{2}, var_drt{2}, mu_h{2}, var_h{2}, N_MC);
    scores = struct( ...
        's_res_re', res_score(bands.res_H_re, bands.band_re_agm), ...
        's_res_im', res_score(bands.res_H_im, bands.band_im_agm), ...
        's_mu_re', s_mu(mu_drt{1}, mu_h{1}), 's_mu_im', s_mu(mu_drt{2}, mu_h{2}), ...
        's_HD_re', 1 - mean(sqrt(SHD(mu_drt{1}, var_drt{1}, mu_h{1}, var_h{1}))), ...
        's_HD_im', 1 - mean(sqrt(SHD(mu_drt{2}, var_drt{2}, mu_h{2}, var_h{2}))), ...
        's_JSD_re', (log(2) - mean(jsd_re))/log(2), ...
        's_JSD_im', (log(2) - mean(jsd_im))/log(2));
end


function b = residual_bands(freq, Z, out_re, out_im)
% Hilbert predictions with their nuisance terms, bands and residuals.
    noise = [out_re.theta(1), out_im.theta(1)];
    if isfield(out_re, 'published_noise_assignment') && out_re.published_noise_assignment
        noise = flip(noise);
    end
    b.mu_R_inf = out_re.mu_gamma(1);
    b.cov_R_inf = max(out_re.Sigma_gamma(1, 1), 0);
    b.mu_L_0 = 0;
    b.cov_L_0 = 0;
    if ~isfield(out_im, 'nuisance_count') || out_im.nuisance_count == 1
        b.mu_L_0 = out_im.mu_gamma(1);
        b.cov_L_0 = max(out_im.Sigma_gamma(1, 1), 0);
    end
    b.cov_Z_H_re = max(diag(out_im.Sigma_Z_H), 0);
    b.cov_Z_H_im = max(diag(out_re.Sigma_Z_H), 0);
    omega = 2*pi*freq;
    b.mu_Z_H_re_agm = b.mu_R_inf + out_im.mu_Z_H(:);
    b.band_re_agm = sqrt(b.cov_R_inf + b.cov_Z_H_re + noise(1)^2);
    b.mu_Z_H_im_agm = omega*b.mu_L_0 + out_re.mu_Z_H(:);
    b.band_im_agm = sqrt(omega.^2*b.cov_L_0 + b.cov_Z_H_im + noise(2)^2);
    b.res_H_re = b.mu_Z_H_re_agm - real(Z);
    b.res_H_im = b.mu_Z_H_im_agm - imag(Z);
end


function s = res_score(res, band)
% Fractions of |res| within 1, 2 and 3 bands, boundaries included.
    s = mean(abs(res(:)) <= band(:)*(1:3), 1).';
end


function s = s_mu(a, b)
% Normalized distance of the means on a shared scale (no overflow); two zero
% vectors agree exactly.
    c = max(abs([a; b]));
    if c == 0
        s = 1;
    else
        s = 1 - norm(a/c - b/c)/(norm(a/c) + norm(b/c));
    end
end


function d = SHD(mp, vp, mq, vq)
% Squared Hellinger distance of N(mp, vp) and N(mq, vq), marginal by
% marginal: 1 - BC, with the Bhattacharyya coefficient
%   BC = sqrt(2 sqrt(vp vq)/(vp + vq)) * exp(-(mp - mq)^2/(4 (vp + vq))).
% In logs, sqrt(2 sqrt(vp vq)/(vp + vq)) = cosh(a)^(-1/2) with
% a = |log(vp/vq)|/2, which holds over the whole double range.
    a = 0.5*abs(log(vp) - log(vq));
    log_cosh = a + log1p(exp(-2*a)) - log(2);
    log_sum = max(log(vp), log(vq)) + log1p(exp(-2*a));     % log(vp + vq)
    dm = mp - mq;
    log_dm = log(abs(dm));
    big = ~isfinite(dm);              % opposite signs near realmax
    s = max(abs(mp(big)), abs(mq(big)));
    log_dm(big) = log(s) + log(abs(mp(big)./s - mq(big)./s));
    log_bc = -0.5*log_cosh - exp(2*log_dm - log(4) - log_sum);
    d = -expm1(min(log_bc, 0));
end


function d = jsd(mp, vp, mq, vq, N)
% Jensen-Shannon divergence of N(mp, vp) and N(mq, vq), marginal by
% marginal, from N draws of P, then N of Q. With w = p/(p + q), the mixture
% information w log(2w) + (1-w) log(2(1-w)) lies in [0, log 2] and its mean
% over equal draws from P and Q estimates the divergence. It needs only
% the log-density ratio, so no density under- or overflows.
    d = zeros(size(mp));
    for i = 1:numel(mp)
        x = [mp(i) + sqrt(vp(i))*randn(N, 1); mq(i) + sqrt(vq(i))*randn(N, 1)];
        t = tanh(0.5*abs(log_normal(x, mp(i), vp(i)) - log_normal(x, mq(i), vq(i))));
        w = 0.5*(1 + t);
        u = 1 - w;
        info = log(2) + w.*log(w);
        info(u > 0) = info(u > 0) + u(u > 0).*log(u(u > 0));
        % Near w = 1/2 use the series sum t^(2j+2)/((2j+1)(2j+2)), which
        % avoids the cancellation (8 terms reach double precision at 1/8).
        small = t <= 0.125;
        t2 = t(small).^2;
        term = t2;
        series = zeros(size(t2));
        for j = 0:7
            series = series + term/((2*j + 1)*(2*j + 2));
            term = term.*t2;
        end
        info(small) = series;
        d(i) = mean(info);
    end
end


function v = log_normal(x, m, variance)
% Log density of N(m, variance), with the residual standardized first.
    v = -0.5*(log(2*pi) + log(variance) + ((x - m)/sqrt(variance)).^2);
end
