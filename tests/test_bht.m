function tests = test_bht
%TEST_BHT fit_bht and EIS_score: likelihood, posterior, scores, goldens.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.root = root;
    testCase.TestData.golden = fullfile(root, 'tests', 'golden');
    % Noisy ZARC (31 points, 1 % noise), with and without L, and with the
    % legacy prior.
    [freq, Z] = make_zarc_data(4);
    noise = RandStream('twister', 'Seed', 7);
    Z = Z + 0.01*abs(Z).*complex(randn(noise, size(Z)), randn(noise, size(Z)));
    testCase.TestData.freq = freq;
    testCase.TestData.Z = Z;
    base = struct('num_mc_samples', 2000, 'seed', 3);
    testCase.TestData.on = fit_bht(freq, Z, setfield(base, 'inductance', true)); %#ok<SFLD> inline copy with one field changed
    testCase.TestData.off = fit_bht(freq, Z, setfield(base, 'inductance', false)); %#ok<SFLD> inline copy with one field changed
    legacy = setfield(base, 'legacy_prior', true); %#ok<SFLD> inline copy with one field changed
    testCase.TestData.legacy = fit_bht(freq, Z, setfield(legacy, 'inductance', true)); %#ok<SFLD> inline copy with one field changed
end

%% Golden: 2.0.10 BHT (restricted likelihood, published noise assignment)

function testGoldenScoresAndHyperparameters(testCase)
    data = load(fullfile(testCase.TestData.golden, 'datasets.mat'));
    for name = {'zarc_noisy', 'lib'}
        ds = data.(name{1});
        runs = load(fullfile(testCase.TestData.golden, ['bht_' name{1} '.mat']));
        for r = runs.runs.'
            label = sprintf('%s, L = %d, %d attempts', name{1}, r.inductance, r.max_attempts);
            b = fit_bht(ds.freq, complex(ds.Z_re, ds.Z_im), struct('tau_grid', r.tau_basis, ...
                'inductance', r.inductance, 'max_attempts', r.max_attempts, ...
                'legacy_prior', false, 'published_noise_assignment', true));
            testCase.verifyEqual(b.epsilon, r.epsilon, 'RelTol', 1e-15, label);
            hyper = [b.sigma_n_re, b.sigma_beta_re, b.sigma_lambda_re, ...
                b.lambda_identity_re, b.lambda_derivative_re; b.sigma_n_im, ...
                b.sigma_beta_im, b.sigma_lambda_im, b.lambda_identity_im, b.lambda_derivative_im];
            testCase.verifyEqual(hyper, r.hyperparameters, 'RelTol', 1e-4, label);
            for score = fieldnames(b.out_scores).'
                testCase.verifyEqual(b.out_scores.(score{1}), r.(['score_' score{1}]), ...
                    'AbsTol', 1e-3, [label ', ' score{1}]);
            end
            for field = {'mu_Z_H_re_agm', 'mu_Z_H_im_agm', 'band_re_agm', ...
                    'band_im_agm', 'gamma_coefficients_re', 'gamma_coefficients_im'}
                testCase.verifyEqual(b.(field{1}), r.(field{1}), 'AbsTol', ...
                    1e-5*max(abs(r.(field{1}))), [label ', ' field{1}]);
            end
            testCase.verifyEqual([b.mu_R_inf, b.mu_L_0], [r.mu_R_inf, r.mu_L_0], ...
                'RelTol', 1e-5, label);
        end
    end
end

%% Likelihood and posterior (ported from test_bht_hyperparameters)

function testRestrictedLikelihoodMatchesDenseMarginal(testCase)
    % The NMLL at the selected theta equals -log N(N'b; 0, sigma_n^2 I +
    % N'G W^-1 G'N) for an orthonormal complement N of the nuisance columns,
    % with and without L, and the full marginal for the legacy prior.
    for fit = {testCase.TestData.on, testCase.TestData.off, testCase.TestData.legacy}
        b = fit{1};
        for part = parts(b)
            p = part{1};
            k = size(p.B, 2);
            W = eye(size(p.G, 2))/p.out.theta(2)^2 + p.M/p.out.theta(3)^2;
            if b.legacy_prior
                y = p.b;
                X = p.G;
            else
                N = null(p.B.');
                if k == 0
                    N = eye(numel(p.b));
                end
                y = N.'*p.b;
                X = N.'*p.G;
            end
            C = p.out.theta(1)^2*eye(numel(y)) + X*(W\X.');
            R = chol((C + C.')/2);
            expected = sum(log(diag(R))) + 0.5*y.'*(C\y) + numel(y)/2*log(2*pi);
            if b.legacy_prior
                % The nuisance prior adds sigma_beta^2*B*B' to C. With L,
                % 2*pi*f reaches 6e5 and the sum has condition 1e14, so it
                % is added by the Woodbury identity: log|S + sigma_beta^2*B*B'|
                % = log|S| + log|E| + k*log(sigma_beta) and y'(...)^-1 y =
                % y'S^-1 y - u'E^-1 u, E = I/sigma_beta^2 + B'S^-1 B,
                % u = B'S^-1 y.
                SB = C\p.B;
                E = eye(k)/p.out.theta(2)^2 + p.B.'*SB;
                u = SB.'*y;
                expected = expected + 0.5*log(det(E)) + k*log(p.out.theta(2)) - 0.5*u.'*(E\u);
            end
            testCase.verifyEqual(p.out.nmll, expected, 'RelTol', 1e-8, p.label);
            testCase.verifyEqual(numel(p.out.mu_gamma), k + numel(b.tau_basis));
        end
    end
end

function testNuisancePosteriorAndPredictionsMatchDirectBlockReference(testCase)
    for fit = {testCase.TestData.on, testCase.TestData.off, testCase.TestData.legacy}
        b = fit{1};
        for part = parts(b)
            p = part{1};
            o = p.out;
            k = size(p.B, 2);
            A = [p.B, p.G];
            g = k+1:size(A, 2);
            H = A.'*A/o.theta(1)^2 + blkdiag(b.legacy_prior*eye(k), eye(numel(g)))/o.theta(2)^2 + ...
                blkdiag(zeros(k), p.M)/o.theta(3)^2;
            Sigma = H\eye(size(H));
            mu = H\(A.'*p.b/o.theta(1)^2);
            tol = @(v) 1e-7*max(abs(v(:)));
            testCase.verifyEqual(o.mu_gamma, mu, 'AbsTol', tol(mu), p.label);
            testCase.verifyEqual(o.Sigma_gamma, Sigma, 'AbsTol', tol(Sigma), p.label);
            testCase.verifyEqual(o.mu_Z, A*mu, 'AbsTol', tol(A*mu), p.label);
            testCase.verifyEqual(o.Sigma_Z, A*Sigma*A.' + o.theta(1)^2*eye(numel(p.b)), ...
                'AbsTol', tol(o.Sigma_Z), p.label);
            testCase.verifyEqual(o.mu_Z_H, p.G_H*mu(g), 'AbsTol', tol(o.mu_Z_H), p.label);
            testCase.verifyEqual(o.Sigma_Z_H, p.G_H*Sigma(g, g)*p.G_H.', 'AbsTol', ...
                tol(o.Sigma_Z_H), p.label);
            testCase.verifyEqual(o.Sigma_Z_DRT, p.G*Sigma(g, g)*p.G.', 'AbsTol', ...
                tol(o.Sigma_Z_DRT), p.label);
        end
    end
end

function testRestrictedLikelihoodRemovesNuisanceShrinkage(testCase)
    % The legacy proper prior pulls R_inf toward 0; the flat prior does not.
    % True R_inf = 5 ohm, the noise is 1 % of |Z| (sd about 0.3 ohm at high f).
    on = testCase.TestData.on;
    legacy = testCase.TestData.legacy;
    testCase.verifyEqual(on.mu_R_inf, 5, 'AbsTol', 3*sqrt(on.cov_R_inf));
    testCase.verifyLessThan(legacy.mu_R_inf, on.mu_R_inf);
    testCase.verifyNotEqual(legacy.out_dict_real.theta, on.out_dict_real.theta);
end

function testImpedanceUnitConversionPreservesNormalizedFitAndScores(testCase)
    o = struct('inductance', true, 'num_mc_samples', 500, 'seed', 91, 'max_attempts', 3);
    ohms = fit_bht(testCase.TestData.freq, testCase.TestData.Z, o);
    milliohms = fit_bht(testCase.TestData.freq, 1000*testCase.TestData.Z, o);
    for name = {'mu_Z_re', 'mu_Z_im', 'mu_R_inf', 'mu_L_0', 'sigma_n_re', 'sigma_n_im'}
        testCase.verifyEqual(milliohms.(name{1})/1000, ohms.(name{1}), 'RelTol', 1e-6, name{1});
    end
    for name = {'lambda_identity_re', 'lambda_derivative_re', 'lambda_identity_im', ...
            'lambda_derivative_im'}
        testCase.verifyEqual(milliohms.(name{1}), ohms.(name{1}), 'RelTol', 1e-5, name{1});
    end
    testCase.verifyEqual(cell2mat(struct2cell(milliohms.out_scores)), ...
        cell2mat(struct2cell(ohms.out_scores)), 'AbsTol', 1e-6);
end

function testEveryStartIsComparedAndLowestObjectiveWins(testCase)
    for b = {testCase.TestData.on, testCase.TestData.off}
        for o = {b{1}.out_dict_real, b{1}.out_dict_imag}
            testCase.verifySize(o{1}.nmll_starts, [8 1]);
            testCase.verifyTrue(all(isfinite(o{1}.nmll_starts)));
            if o{1}.sigma_lambda_at_limit
                testCase.verifyLessThanOrEqual(o{1}.nmll, min(o{1}.nmll_starts));
            else
                testCase.verifyEqual(o{1}.nmll, min(o{1}.nmll_starts), 'AbsTol', 0);
            end
            testCase.verifyGreaterThan(o{1}.exitflag, 0);
        end
    end
    % The starts are deterministic: a rerun repeats every objective.
    again = fit_bht(testCase.TestData.freq, testCase.TestData.Z, ...
        struct('num_mc_samples', 2000, 'seed', 3));
    testCase.verifyEqual(again.out_dict_real.nmll_starts, ...
        testCase.TestData.off.out_dict_real.nmll_starts, 'AbsTol', 0);
end

function testUnboundedSigmaLambdaIsPutAtTheSearchLimit(testCase)
    % One 5 ohm, 20 ms arc with one noise sample behind four series
    % resistances. The NMLL falls toward large sigma_lambda and is flat
    % there; before, the starts stopped anywhere on the plateau (sigma_lambda
    % 8.5e5 against 4.4e4) and the restricted likelihood, which removes R_inf,
    % picked another one for each R_inf.
    f = logspace(4, -1, 51).';
    noise = RandStream('twister', 'Seed', 42);
    e = 0.01*complex(randn(noise, 51, 1), randn(noise, 51, 1));
    arc = 5./(1 + 1i*2*pi*f*0.02);
    o = struct('num_mc_samples', 2000);
    fits = cell(1, 4);
    R_inf = [0 5 500 5e4];
    for i = 1:4
        fits{i} = testCase.verifyWarningFree(@() fit_bht(f, R_inf(i) + arc + e, o));
    end
    first = fits{1};
    for i = 1:4
        b = fits{i};
        label = sprintf('R_inf = %g', R_inf(i));
        testCase.verifyEqual(b.out_dict_real.theta, first.out_dict_real.theta, 'RelTol', 1e-4, label);
        testCase.verifyEqual(b.out_dict_imag.theta, first.out_dict_imag.theta, 'RelTol', 1e-4, label);
        testCase.verifyEqual(cell2mat(struct2cell(b.out_scores)), ...
            cell2mat(struct2cell(first.out_scores)), 'AbsTol', 1e-5, label);
    end
    for i = 1:4
        b = fits{i};
        label = sprintf('R_inf = %g', R_inf(i));
        testCase.verifyEqual([b.out_dict_real.at_bound(3), b.out_dict_imag.at_bound(3)], ...
            [true true], label);
        testCase.verifyEqual([b.out_dict_real.sigma_lambda_at_limit, ...
            b.out_dict_imag.sigma_lambda_at_limit], [true true], label);
        testCase.verifyEqual([b.sigma_lambda_at_limit_re, b.sigma_lambda_at_limit_im], ...
            [true true], label);
    end
end

function testBoundedSigmaLambdaIsKept(testCase)
    % zarc_data.txt bounds sigma_lambda: the best start stays (values
    % without L, the default before 2.1.3).
    [f, Z] = read_eis_file(fullfile(testCase.TestData.root, ...
        'import file samples', 'text files', 'zarc_data.txt'));
    b = fit_bht(f, Z, struct('num_mc_samples', 2000, 'inductance', false));
    testCase.verifyEqual(b.out_dict_real.theta, [1.8188e-01; 2.3514e+01; 3.3677e+00], 'RelTol', 1e-4);
    testCase.verifyEqual(b.out_dict_imag.theta, [1.7651e-01; 2.3049e+01; 3.4107e+00], 'RelTol', 1e-4);
    testCase.verifyEqual([b.sigma_lambda_at_limit_re, b.sigma_lambda_at_limit_im], [false false]);
    testCase.verifyEqual(b.out_dict_real.nmll, min(b.out_dict_real.nmll_starts), 'AbsTol', 0);
end

function testSigmaLambdaAtLimitRaisesNoBoundaryWarning(testCase)
    % LIB_data.txt ended at the upper bound of sigma_lambda with
    % DRTtools:BHTHyperparameterBoundary; the limit is now a result.
    [f, Z] = read_eis_file(fullfile(testCase.TestData.root, ...
        'import file samples', 'text files', 'LIB_data.txt'));
    b = testCase.verifyWarningFree(@() fit_bht(f, Z, struct('num_mc_samples', 2000)));
    testCase.verifyEqual([b.sigma_lambda_at_limit_re, b.sigma_lambda_at_limit_im], [true true]);
end

function testLegacyInductanceSearchScaleIgnoresFrequencyAxis(testCase)
    % With legacy_prior the design is [B, G]; the column 2*pi*f of L set the
    % search scale, which then lay decades too low on a fast axis: s_HD_im
    % 0.5995, 0.5960 and 0.0000 for the same Z on the axes x1e-3, x1, x1e3.
    [f, Z] = scale_test_spectrum();
    o = struct('legacy_prior', true, 'inductance', true);
    c = [1e-3 1 1e3];
    b = cell(1, 3);
    for i = 1:3
        b{i} = fit_bht(c(i)*f, Z, o);
    end
    for i = 1:3
        label = sprintf('freq x %g', c(i));
        testCase.verifyEqual(cell2mat(struct2cell(b{i}.out_scores)), ...
            cell2mat(struct2cell(b{1}.out_scores)), 'AbsTol', 1e-4, label);
        testCase.verifyEqual(b{i}.mu_L_0*c(i), b{1}.mu_L_0*c(1), 'RelTol', 1e-4, label);
        testCase.verifyGreaterThan(b{i}.out_scores.s_HD_im, 0.5, label);
    end
end

function testLegacyInductanceFitsZarcDataFile(testCase)
    % zarc_data.txt reaches 1 MHz: legacy_prior with inductance explained
    % nothing (s_mu 0.0000).
    [f, Z] = read_eis_file(fullfile(testCase.TestData.root, ...
        'import file samples', 'text files', 'zarc_data.txt'));
    b = fit_bht(f, Z, struct('legacy_prior', true, 'inductance', true, 'num_mc_samples', 2000));
    testCase.verifyGreaterThan([b.out_scores.s_mu_re, b.out_scores.s_mu_im], [0.9 0.9]);
end

function testRestrictedLikelihoodSearchScaleUnchanged(testCase)
    [f, Z] = scale_test_spectrum();
    b = fit_bht(f, Z, struct('inductance', true));
    testCase.verifyEqual(b.out_dict_imag.theta, [0.05735; 10.69; 7.452], 'RelTol', 1e-3);
end

%% Inductance (default since 2.1.3)

function testInductanceIsFittedByDefault(testCase)
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    b = fit_bht(f, Z, struct('num_mc_samples', 500, 'max_attempts', 2));
    testCase.verifyTrue(b.inductance);
    testCase.verifyEqual([b.out_dict_real.nuisance_count, b.out_dict_imag.nuisance_count], [1 1]);
end

function testInductiveTailWithoutLWarnsAndBiasesScores(testCase)
    % A spectrum with an inductive tail (reviewer report on 2.1.1): without L
    % the imaginary fit puts negative gamma at the shortest tau and the
    % Hilbert prediction of Z' misses the data (1-sigma score 0.08 against
    % 0.85 with L).
    [f, Z] = inductive_spectrum();
    o = struct('num_mc_samples', 2000);
    off = testCase.verifyWarning(@() fit_bht(f, Z, setfield(o, 'inductance', false)), ... %#ok<SFLD> inline copy with one field changed
        'DRTtools:BHTInductiveDataWithoutL');
    on = fit_bht(f, Z, o);
    testCase.verifyLessThan(off.out_scores.s_res_re(1), 0.3);
    testCase.verifyGreaterThan(on.out_scores.s_res_re(1), 0.7);
    testCase.verifyGreaterThan(on.out_scores.s_HD_re, off.out_scores.s_HD_re + 0.5);
    testCase.verifyGreaterThan(on.mu_L_0, 0);
end

function testNoInductiveWarningWithoutTail(testCase)
    % The same arcs without L: Z'' < 0 at the top frequency, so no warning.
    [f, ~, Z] = inductive_spectrum();
    testCase.verifyWarningFree(@() fit_bht(f, Z, struct('inductance', false, ...
        'num_mc_samples', 500, 'max_attempts', 2)));
end

function [f, Z, Z_no_L] = inductive_spectrum()
% Two ZARCs, R_inf = 4 ohm and L = 0.2 uH, 0.3 % noise: 6 of 71 points
% have Z'' > 0.
    f = logspace(6, -1, 71).';
    w = 2*pi*f;
    arcs = 4 + 60./(1 + (1i*w*2e-4).^0.85) + 6./(1 + (1i*w*0.2).^0.7);
    noise = RandStream('twister', 'Seed', 2);
    e = complex(randn(noise, 71, 1), randn(noise, 71, 1));
    Z = arcs + 1i*w*2e-7;
    Z = Z + 0.003*abs(Z).*e;
    Z_no_L = arcs + 0.003*abs(arcs).*e;
end

%% Model layout and behaviour (ported from test_bht)

function testInductanceOffRemovesNuisanceColumn(testCase)
    off = testCase.TestData.off;
    on = testCase.TestData.on;
    N = numel(off.tau_basis);
    testCase.verifyEqual([off.out_dict_real.nuisance_count, off.out_dict_imag.nuisance_count], [1 0]);
    testCase.verifyEqual([on.out_dict_real.nuisance_count, on.out_dict_imag.nuisance_count], [1 1]);
    testCase.verifySize(off.out_dict_imag.mu_gamma, [N 1]);
    testCase.verifySize(on.out_dict_imag.mu_gamma, [N+1 1]);
    testCase.verifyEqual([off.mu_L_0, off.cov_L_0], [0 0], 'AbsTol', 0);
    testCase.verifyEqual(off.gamma_coefficients_im, off.out_dict_imag.mu_gamma, 'AbsTol', 0);
    testCase.verifyEqual(off.mu_Z_H_im_agm, off.out_dict_real.mu_Z_H, 'AbsTol', 0);
    testCase.verifyEqual(on.mu_Z_H_im_agm, 2*pi*on.freq*on.mu_L_0 + on.out_dict_real.mu_Z_H, ...
        'AbsTol', 1e-12*max(abs(on.mu_Z_H_im_agm)));
    testCase.verifyEqual(on.res_H_re, on.mu_Z_H_re_agm - real(on.Z), 'AbsTol', 0);
    testCase.verifyEqual(on.mu_Z_H_re, on.out_dict_imag.mu_Z_H, 'AbsTol', 0);
end

function testNoiseFreeZarcCompletesWithFiniteScores(testCase)
    % 2.0.10 refused noise-free spectra (BHTNoiseNotIdentifiable). Without
    % its acceptance gates, the fit completes and sigma_n is just small.
    freq = logspace(5, -1, 49).';
    Z = 5 + 1./(1 + (1i*2*pi*freq*1e-3).^0.9);
    b = fit_bht(freq, Z, struct('num_mc_samples', 500));
    testCase.verifyLessThan(b.sigma_n_re, 1e-3);
    scores = cell2mat(struct2cell(b.out_scores));
    testCase.verifyTrue(all(isfinite(scores) & scores >= 0 & scores <= 1));
    testCase.verifyTrue(all(isfinite([b.mu_Z_H_re_agm; b.mu_Z_H_im_agm; b.band_re_agm])));
end

function testBhtRestoresRngAndRepeatsIndependently(testCase)
    state = rng;
    testCase.addTeardown(@() rng(state));
    o = struct('num_mc_samples', 300, 'seed', 73, 'max_attempts', 2);
    rng(812, 'twister');
    prior = rng;
    first = fit_bht(testCase.TestData.freq, testCase.TestData.Z, o);
    testCase.verifyEqual(rng, prior);
    rand(1, 19);
    second = fit_bht(testCase.TestData.freq, testCase.TestData.Z, o);
    testCase.verifyEqual(second.out_scores, first.out_scores);
    testCase.verifyEqual({first.seed, first.generator}, {73, 'twister'});
    o.seed = 74;
    third = fit_bht(testCase.TestData.freq, testCase.TestData.Z, o);
    testCase.verifyNotEqual(third.out_scores.s_JSD_re, first.out_scores.s_JSD_re);
end

function testInvalidOptions(testCase)
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    testCase.verifyError(@() fit_bht(f, Z, struct('der_used', '1st-order')), ...
        'DRTtools:UnknownOption');
    testCase.verifyError(@() fit_bht(f, Z, struct('penalty_type', '0th-order L2')), ...
        'DRTtools:InvalidBHTOptions');
    % the message names the penalty, not the other options
    err = MException('DRTtools:None', 'no error');
    try
        fit_bht(f, Z, struct('penalty_type', '0th-order L2'));
    catch err
    end
    testCase.verifyEqual(err.message, ['The Hilbert transform needs penalty_type ' ...
        '''1st-order L2'' or ''2nd-order L2''; got ''0th-order L2''.']);
    testCase.verifyError(@() fit_bht(f, Z, struct('max_attempts', 0)), ...
        'DRTtools:InvalidBHTOptions');
    testCase.verifyError(@() fit_bht(f, Z, struct('num_mc_samples', 2.5)), ...
        'DRTtools:InvalidBHTOptions');
end

function testNoiseFreeSpectrumWithSingularPrecisionCompletes(testCase)
    % C20 of the Boundary-20 study is noise-free: the real part fits to
    % sigma_n of about 2e-8, the posterior precision has a condition near
    % 1e18, and 2.1.4 stopped with "posterior precision is singular". The
    % posterior now comes from a QR factorization of the stacked system:
    % the BHT completes with finite scores and bands, with each prior, and
    % the real fit follows the noise-free data.
    state = warning;
    testCase.addTeardown(@() warning(state));
    warning('off', 'DRTtools:GridEdgePeak');
    warning('off', 'DRTtools:GridSupport');
    warning('off', 'DRTtools:BHTHyperparameterBoundary');
    [f, Z] = boundary20_case('C20');
    for o = {struct(), struct('penalty_type', '2nd-order L2'), struct('legacy_prior', true)}
        bht = fit_bht(f, Z, o{1});
        s = bht.out_scores;
        testCase.verifyTrue(all(isfinite([s.s_res_re; s.s_res_im; s.s_mu_re; s.s_mu_im; ...
            s.s_HD_re; s.s_HD_im; s.s_JSD_re; s.s_JSD_im])));
        testCase.verifyTrue(all(isfinite([bht.mu_Z_H_re_agm; bht.band_re_agm; ...
            bht.mu_Z_H_im_agm; bht.band_im_agm])));
    end
    bht = fit_bht(f, Z);
    out = bht.out_dict_real;
    testCase.verifyLessThan(out.theta(1), 1e-6);
    % the fitted real part follows the data to about sigma_n
    testCase.verifyLessThan(max(abs(out.mu_Z - real(bht.Z))), 1e-5*max(abs(real(bht.Z))));
end

function testMissingOptimizationToolboxIsNamed(testCase)
    % The verification report: on an installation where the license test
    % passed but fminunc was missing, fit_bht stopped with
    % MATLAB:UndefinedFunction. It now raises DRTtools:MissingToolbox and
    % names the missing functions. The probe of check_optimization_toolbox
    % stands in for the installation; the MATLAB path is not changed.
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    previous = check_optimization_toolbox('probe', struct('licensed', @() true, ...
        'installed', @(name) ~strcmp(name, 'fminunc')));
    testCase.addTeardown(@() check_optimization_toolbox('probe', previous));
    err = MException('DRTtools:None', 'no error');
    try
        fit_bht(f, Z);
    catch err
    end
    testCase.verifyEqual(err.identifier, 'DRTtools:MissingToolbox');
    testCase.verifySubstring(err.message, ['fit_bht needs the Optimization Toolbox ' ...
        '(optimoptions, fminunc). The toolbox is licensed, but it is not installed: ' ...
        'the function fminunc is not found on the MATLAB path.']);
    % the standard fit needs no toolbox function and still runs
    fit = fit_drt(f, Z, struct('grid_check', false));
    testCase.verifyTrue(all(isfinite(fit.Z_fit)));
    check_optimization_toolbox('probe', []);
    testCase.verifyEqual(fit_bht(f, Z, struct('max_attempts', 1, 'num_mc_samples', 100)).inductance, true);
end

function testEveryOptionIsCheckedBeforeFitting(testCase)
    % Each refused value raises DRTtools:InvalidBHTOptions before the first
    % optimizer start, and the message names the option. Before, 2 and 0.5
    % were taken as true, NaN and text failed in logical(), and Inf, a
    % negative seed and an unknown generator failed after both fits.
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    refused = {'inductance', 2; 'inductance', 0.5; 'inductance', NaN; 'inductance', 'yes'; ...
        'legacy_prior', NaN; 'legacy_prior', 2; 'legacy_prior', 'yes'; ...
        'published_noise_assignment', NaN; 'published_noise_assignment', 2; ...
        'max_attempts', Inf; 'max_attempts', 0; 'max_attempts', 2.5; 'max_attempts', [2 3]; ...
        'num_mc_samples', Inf; 'num_mc_samples', -1; 'num_mc_samples', '9'; ...
        'seed', -1; 'seed', 2^32; 'seed', 1.5; 'seed', NaN; ...
        'generator', 'foo'; 'generator', 5};
    starts = 0;
    progress = struct('progress_fn', @count_start);
    for k = 1:size(refused, 1)
        [name, value] = refused{k, :};
        label = sprintf('%s = %s', name, mat2str(value));
        err = caught(@() fit_bht(f, Z, setfield(progress, name, value)));
        testCase.verifyEqual(err.identifier, 'DRTtools:InvalidBHTOptions', label);
        testCase.verifySubstring(err.message, name, label);
    end
    testCase.verifyEqual(starts, 0, 'an optimizer start ran before the options were checked');
    message = caught(@() fit_bht(f, Z, struct('inductance', 2))).message;
    testCase.verifySubstring(message, 'induct_used = 2');
    testCase.verifySubstring(message, 'discard_inductive_rows');

    function cancel = count_start(~, ~, ~)
        starts = starts + 1;
        cancel = false;
    end
end

function testFlagsOneAndZeroAreTrueAndFalse(testCase)
    o = struct('num_mc_samples', 300, 'max_attempts', 2);
    flags = o;
    flags.inductance = 1;
    flags.legacy_prior = 1;
    flags.published_noise_assignment = 0;
    logicals = o;
    logicals.inductance = true;
    logicals.legacy_prior = true;
    logicals.published_noise_assignment = false;
    got = fit_bht(testCase.TestData.freq, testCase.TestData.Z, flags);
    expected = fit_bht(testCase.TestData.freq, testCase.TestData.Z, logicals);
    testCase.verifyEqual(rmfield(got, 'created'), rmfield(expected, 'created'));
end

function testIntegerClassCountsReturnAndMatchDouble(testCase)
    % max_attempts = int32(2) looped forever in the Halton starts: floor of
    % an integer class rounds 1/2 to 1. Run it on a thread worker that is
    % cancelled after 60 s, so the old code fails instead of hanging.
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    o = struct('num_mc_samples', 300, 'seed', 5);
    integers = o;
    integers.max_attempts = int32(2);
    integers.num_mc_samples = uint16(300);
    future = parfeval(backgroundPool, @fit_bht, 1, f, Z, integers);
    finished = wait(future, 'finished', 60);
    if ~finished
        cancel(future);
    end
    testCase.assertTrue(finished, 'fit_bht with max_attempts = int32(2) did not return within 60 s');
    testCase.assertEmpty(future.Error);
    got = fetchOutputs(future);
    expected = fit_bht(f, Z, setfield(o, 'max_attempts', 2)); %#ok<SFLD> inline copy with one field changed
    testCase.verifyEqual(rmfield(got, 'created'), rmfield(expected, 'created'));
    testCase.verifyClass(got.max_attempts, 'double');
end

%% EIS_score (ported from test_eis_score, test_jsd, test_res_score)

function testSignatureAndScores(testCase)
    % Hand-built fits with unequal noises, sigma_n,re = 0.5 and sigma_n,im =
    % 4. The residuals sit at 0.5, 1.5 and 2.5 bands built with each part's
    % own noise, so s_res = [1/3; 2/3; 1]; the published assignment
    % uses the other noise and gives other fractions.
    testCase.verifyEqual(nargin(@EIS_score), 5);
    [freq, Z, out_re, out_im] = hand_built_case(0.5, 4);
    rng(10, 'twister');
    scores = EIS_score(freq, Z, out_re, out_im, 1000);
    testCase.verifyEqual(scores.s_res_re, [1/3; 2/3; 1], 'AbsTol', eps);
    testCase.verifyEqual(scores.s_res_im, [1/3; 2/3; 1], 'AbsTol', eps);
    testCase.verifyEqual([scores.s_mu_re, scores.s_mu_im], [1 1], 'AbsTol', 0);
    testCase.verifyEqual([scores.s_HD_re, scores.s_HD_im], [1 1], 'AbsTol', 1e-12);
    testCase.verifyEqual([scores.s_JSD_re, scores.s_JSD_im], [1 1], 'AbsTol', 1e-12);

    out_re.published_noise_assignment = true;
    published = EIS_score(freq, Z, out_re, out_im, 1000);
    testCase.verifyEqual(published.s_res_re, [1; 1; 1]);          % band with sigma_n,im = 4
    testCase.verifyEqual(published.s_res_im, [0; 0; 1/3], 'AbsTol', eps);   % with 0.5
end

function testBandsUseOwnNoiseInFitBht(testCase)
    on = testCase.TestData.on;
    expected = sqrt(on.cov_R_inf + max(diag(on.out_dict_imag.Sigma_Z_H), 0) + on.sigma_n_re^2);
    testCase.verifyEqual(on.band_re_agm, expected, 'RelTol', 1e-14);
    expected = sqrt((2*pi*on.freq).^2*on.cov_L_0 + max(diag(on.out_dict_real.Sigma_Z_H), 0) + ...
        on.sigma_n_im^2);
    testCase.verifyEqual(on.band_im_agm, expected, 'RelTol', 1e-14);
end

function testResScoreIncludesBandBoundaries(testCase)
    % Bands of exactly 1 (0.75 + 0.5^2) and residuals -3..3.
    res = (-3:3).';
    n = numel(res);
    out = struct('mu_Z_DRT', ones(n, 1), 'Sigma_Z_DRT', eye(n), 'mu_Z_H', ones(n, 1), ...
        'Sigma_Z_H', 0.75*eye(n), 'mu_gamma', [0; zeros(n, 1)], ...
        'Sigma_gamma', blkdiag(0, eye(n)), 'theta', [0.5; 1; 1]);
    Z = complex(1 - res, 1 - res);
    scores = EIS_score(logspace(2, -1, n).', Z, out, out, 10);
    testCase.verifyEqual([scores.s_res_re, scores.s_res_im], [3 3; 5 5; 7 7]/7, 'AbsTol', eps);
end

function testMeanAgreementZeroGuard(testCase)
    testCase.verifyEqual(one_marginal(0, 1, 0, 1).s_mu_re, 1, 'AbsTol', 0);
    testCase.verifyEqual(one_marginal(0, 1, 2, 1).s_mu_re, 0, 'AbsTol', 0);
    testCase.verifyEqual(one_marginal(realmax, 1, realmax/2, 1).s_mu_re, 2/3, 'RelTol', 1e-15);
end

function testSquaredHellingerIsSymmetricBoundedAndSeparates(testCase)
    mu_P = [0; 1; -realmax];
    mu_Q = [1; -2; realmax];
    var_P = [realmin; 1; realmax];
    var_Q = [realmax; 2; realmin];
    for i = 1:3
        forward = (1 - one_marginal(mu_P(i), var_P(i), mu_Q(i), var_Q(i)).s_HD_re)^2;
        reverse = (1 - one_marginal(mu_Q(i), var_Q(i), mu_P(i), var_P(i)).s_HD_re)^2;
        testCase.verifyEqual(forward, reverse, 'AbsTol', 32*eps);
        testCase.verifyGreaterThanOrEqual(forward, 0);
        testCase.verifyLessThanOrEqual(forward, 1);
    end
    testCase.verifyEqual(one_marginal(-realmax, realmax, realmax, realmin).s_HD_re, 0, 'AbsTol', 0);
    % Closed form 1 - sqrt(2 sP sQ/(vP + vQ)) exp(-(dm)^2/(4 (vP + vQ))).
    shd = (1 - one_marginal(1, 1, -2, 2).s_HD_re)^2;
    testCase.verifyEqual(shd, 1 - sqrt(2*sqrt(2)/3)*exp(-9/12), 'RelTol', 1e-12);
end

function testJsdLimitsAndRange(testCase)
    state = rng;
    testCase.addTeardown(@() rng(state));
    jsd = @(s) log(2)*(1 - s.s_JSD_re);
    rng(7, 'twister');
    testCase.verifyEqual(jsd(one_marginal(-1, 0.25, -1, 0.25, 2000)), 0, 'AbsTol', 1e-12);
    tiny = realmin*eps;
    testCase.verifyEqual(jsd(one_marginal(0, tiny, 0, tiny, 257)), 0, 'AbsTol', 0);
    testCase.verifyEqual(jsd(one_marginal(0, realmax, 0, realmax, 257)), 0, 'AbsTol', 0);
    for v = [tiny, realmax]
        rng(702, 'twister');
        d = jsd(one_marginal(0, v, 0.125*sqrt(v), v, 2000));
        testCase.verifyTrue(isfinite(d) && d > 0 && d < log(2));
    end
    rng(8, 'twister');
    testCase.verifyEqual(jsd(one_marginal(0, 1e-12, 1, 1e-12, 2000)), log(2), 'AbsTol', 1e-12);
    % One draw per side over 32 marginals stays in [0, log 2].
    rng(811, 'twister');
    n = 32;
    out_re = struct('mu_Z_DRT', zeros(n, 1), 'Sigma_Z_DRT', eye(n), 'mu_Z_H', zeros(n, 1), ...
        'Sigma_Z_H', eye(n), 'mu_gamma', zeros(n+1, 1), 'Sigma_gamma', eye(n+1), 'theta', [1; 1; 1]);
    out_im = out_re;
    out_im.mu_Z_H = 0.01*ones(n, 1);
    s = EIS_score(logspace(2, -1, n).', zeros(n, 1), out_re, out_im, 1);
    testCase.verifyGreaterThanOrEqual(s.s_JSD_re, 0);
    testCase.verifyLessThan(s.s_JSD_re, 1);
end

function testJsdMatchesQuadratureAndSeedRepeats(testCase)
    state = rng;
    testCase.addTeardown(@() rng(state));
    rng(9, 'twister');
    first = one_marginal(0, 1, 0.75, 2, 50000);
    rng(9, 'twister');
    second = one_marginal(0, 1, 0.75, 2, 50000);
    testCase.verifyEqual(second.s_JSD_re, first.s_JSD_re, 'AbsTol', 0);
    p = @(x) exp(-x.^2/2)/sqrt(2*pi);
    q = @(x) exp(-(x - 0.75).^2/4)/sqrt(4*pi);
    m = @(x) (p(x) + q(x))/2;
    exact = 0.5*integral(@(x) p(x).*log(p(x)./m(x)) + q(x).*log(q(x)./m(x)), -30, 30);
    testCase.verifyEqual(log(2)*(1 - first.s_JSD_re), exact, 'AbsTol', 2e-3);
end

function testScoreInputErrors(testCase)
    [freq, Z, out_re, out_im] = hand_built_case(0.5, 4);
    bad = out_im;
    bad.Sigma_Z_H(2, 2) = 0;
    testCase.verifyError(@() EIS_score(freq, Z, out_re, bad, 10), 'DRTtools:InvalidBHTScoreInput');
    testCase.verifyError(@() EIS_score(freq(1:2), Z(1:2), out_re, out_im, 10), ...
        'DRTtools:InvalidBHTScoreInput');
end

function testScoreNonIntegerSampleCountNamesNMC(testCase)
    [freq, Z, out_re, out_im] = hand_built_case(0.5, 4);
    testCase.verifyError(@() EIS_score(freq, Z, out_re, out_im, 2.5), ...
        'DRTtools:InvalidBHTScoreInput');
    try
        EIS_score(freq, Z, out_re, out_im, 2.5);
    catch err
        testCase.verifySubstring(err.message, 'N_MC');
    end
end

%% Helpers

function list = parts(b)
% Data, designs and fit of the real and the imaginary part of a BHT result.
    [G_re, G_im] = assemble_A(b.freq, b.tau_basis, b.epsilon, b.rbf_type);
    G_re = G_re(:, 3:end);
    G_im = G_im(:, 3:end);
    M = full(assemble_penalty(b.tau_basis, b.epsilon, b.rbf_type, 1));
    M = M(3:end, 3:end);
    B_im = zeros(numel(b.freq), 0);
    if b.inductance
        B_im = 2*pi*b.freq;
    end
    list = {struct('label', 'real', 'b', real(b.Z), 'B', ones(numel(b.freq), 1), 'G', G_re, ...
        'G_H', G_im, 'M', M, 'out', b.out_dict_real), ...
        struct('label', 'imaginary', 'b', imag(b.Z), 'B', B_im, 'G', G_im, 'G_H', G_re, ...
        'M', M, 'out', b.out_dict_imag)};
end

function [f, Z] = scale_test_spectrum()
% 10 ohm + 50 ohm CPE arc (tau 10 ms, alpha 0.8) + 1 uH, 0.05 ohm noise.
    rng_state = rng;
    restore = onCleanup(@() rng(rng_state));
    rng(2);
    f = logspace(4, -2, 31).';
    w = 2*pi*f;
    Z = 10 + 50./(1 + (1i*w*0.01).^0.8) + 1i*w*1e-6 + 0.05*(randn(31, 1) + 1i*randn(31, 1));
end

function [freq, Z, out_re, out_im] = hand_built_case(sigma_re, sigma_im)
    freq = [0.01; 0.02; 0.03];
    mu_re = [2; 3; 4];
    mu_im = [-1; -2; -3];
    Sigma = diag([0.5, 0.75, 1]);
    out_re = struct('mu_Z_DRT', mu_re, 'mu_Z_H', mu_im, 'Sigma_Z_DRT', Sigma, ...
        'Sigma_Z_H', Sigma, 'mu_gamma', [1; zeros(3, 1)], 'Sigma_gamma', eye(4), ...
        'theta', [sigma_re; 1; 1]);
    out_im = struct('mu_Z_DRT', mu_im, 'mu_Z_H', mu_re, 'Sigma_Z_DRT', Sigma, ...
        'Sigma_Z_H', Sigma, 'mu_gamma', [0.5; zeros(3, 1)], 'Sigma_gamma', eye(4), ...
        'theta', [sigma_im; 1; 1]);
    omega = 2*pi*freq;
    band_re = sqrt(1 + diag(Sigma) + sigma_re^2);
    band_im = sqrt(omega.^2 + diag(Sigma) + sigma_im^2);
    k = [0.5; 1.5; 2.5];
    Z = (1 + mu_re - k.*band_re) + 1i*(0.5*omega + mu_im - k.*band_im);
end

function scores = one_marginal(mu_P, var_P, mu_Q, var_Q, N)
% Scores of one frequency: DRT-fitted Z' ~ N(mu_P, var_P), Hilbert-predicted
% Z' ~ N(mu_Q, var_Q).
    if nargin < 5
        N = 10;
    end
    out_re = struct('mu_Z_DRT', mu_P, 'Sigma_Z_DRT', var_P, 'mu_Z_H', 0, 'Sigma_Z_H', 1, ...
        'mu_gamma', [0; 0], 'Sigma_gamma', eye(2), 'theta', [1; 1; 1]);
    out_im = struct('mu_Z_DRT', 0, 'Sigma_Z_DRT', 1, 'mu_Z_H', mu_Q, 'Sigma_Z_H', var_Q, ...
        'mu_gamma', [0; 0], 'Sigma_gamma', eye(2), 'theta', [1; 1; 1]);
    scores = EIS_score(1, complex(0, 0), out_re, out_im, N);
end


function err = caught(fn)
    err = MException('DRTtools:None', 'no error');
    try
        fn();
    catch err
    end
end


function testNumericOptionsOfAnotherClassGiveTheDoubleBht(testCase)
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    tau = logspace(-6, 2, 33).';
    base = struct('num_mc_samples', 2000, 'seed', 3, 'max_attempts', 2);
    other = base;
    other.coeff_value = single(0.5);
    other.tau_grid = single(tau);
    reference = base;
    reference.coeff_value = double(single(0.5));
    reference.tau_grid = double(single(tau));
    testCase.verifyEqual(rmfield(fit_bht(f, Z, other), 'created'), ...
        rmfield(fit_bht(f, Z, reference), 'created'));
    testCase.verifyError(@() fit_bht(f, Z, struct('progress_fn', 'abc')), ...
        'DRTtools:InvalidBHTOptions');
end

%% Grid-edge check and extension (2.1.3)

function testBhtEdgeCheckAndExtension(testCase)
    % On the legacy grid the fast arc is pinned: the Hilbert prediction of Z'
    % misses the data (1-sigma score 0.02). The extended grid frees it (1.00).
    [f, Z] = fast_arc_spectrum();
    o = struct('num_mc_samples', 500, 'max_attempts', 3);
    first = testCase.verifyWarning(@() fit_bht(f, Z, o), 'DRTtools:GridEdgePeak');
    d = first.diagnostics;
    testCase.verifyTrue(any(d.pinned_re) && any(d.pinned_im));   % both parts
    testCase.verifyEqual(d.pinned_side, -1);
    testCase.verifyNotEmpty(d.suggested_grid);
    testCase.verifyFalse(first.grid_extended);
    testCase.verifyLessThan(first.out_scores.s_res_re(1), 0.3);
    o.extend_on_edge_peak = true;
    refit = fit_bht(f, Z, o);
    testCase.verifyTrue(refit.grid_extended);
    testCase.verifyEqual(refit.grid_extension.grid, d.suggested_grid);
    testCase.verifyGreaterThan(refit.out_scores.s_res_re(1), 0.9);
    testCase.verifyGreaterThan(refit.out_scores.s_HD_re, first.out_scores.s_HD_re + 0.5);
    testCase.verifyError(@() fit_bht(f, Z, struct('extend_on_edge_peak', 2)), ...
        'DRTtools:InvalidBHTOptions');
end

function [f, Z] = fast_arc_spectrum()
% A fast ZARC at tau = 1.5 us, at the fast end of the window of 1e5 Hz, and
% a slow RC: on the legacy grid tau = 1/f (first node 10 us) the fast peak
% is pinned. 0.2 % noise.
    f = logspace(5, -1, 61).';
    w = 2*pi*f;
    Z = 2 + 10./(1 + (1i*w*1.5e-6).^0.9) + 20./(1 + 1i*w*1e-2);
    noise = RandStream('twister', 'Seed', 1);
    Z = Z + 0.002*abs(Z).*complex(randn(noise, size(Z)), randn(noise, size(Z)));
end

%% Grid-support check (2.1.4)

function testBhtGridCheckOnBoundaryCases(testCase)
    % Measured in 2.1.4 (tools/measure_bht_grid.m): on tau = 1/f the BHT DRTs
    % of C10 and C12 (0.1 ohm at 2.5 us beside 10 ohm) have no peak at the
    % grid end, so 2.1.3 raised nothing, while the Hilbert prediction of Z'
    % misses the exact data (s_res_re 0.06 and 0.04 at default options; 1.00
    % on the extended grid). The grid check flags them on the fast side, as
    % it does C06, C09 and C17, whose peaks are pinned, and not the controls
    % C01, C03 and C18.
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture(strcat( ...
        'DRTtools:', {'BHTHyperparameterBoundary', 'BHTNotConverged', 'GridEdgePeak', ...
        'GridSupport'})));
    o = struct('max_attempts', 3, 'num_mc_samples', 500);
    flagged = {'C06', 'C09', 'C10', 'C12', 'C17'};
    pinned = {'C06', 'C09', 'C17'};
    for id = {'C01', 'C03', 'C06', 'C09', 'C10', 'C12', 'C17', 'C18'}
        [f, Z] = boundary20_case(id{1});
        b = fit_bht(f, Z, o);
        d = b.diagnostics;
        testCase.verifyTrue(d.grid_check.needed, id{1});
        testCase.verifyEqual(d.grid_check.flagged, ismember(id{1}, flagged), id{1});
        testCase.verifyEqual(~isempty(d.pinned_side), ismember(id{1}, pinned), id{1});
        if ismember(id{1}, flagged)
            testCase.verifyEqual(d.grid_check.sides, -1, id{1});
            testCase.verifyLessThan(d.suggested_grid.tau_min_s, 1/(2*pi*max(f)), id{1});
            testCase.verifyEqual(d.suggested_grid.tau_max_s, max(b.tau_basis), ...
                'RelTol', 1e-3, id{1});
        else
            testCase.verifyEmpty(d.suggested_grid, id{1});
        end
        if ismember(id{1}, {'C10', 'C12'})
            testCase.verifyLessThan(b.out_scores.s_res_re(1), 0.3, id{1});
        end
    end
end

function testBhtGridCheckWarnsAndExtends(testCase)
    % C10: no BHT peak at the grid end, so no GridEdgePeak, but GridSupport;
    % extend_on_edge_peak refits on the suggested grid, where the Hilbert
    % prediction of Z' meets the data and the check is no longer flagged.
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture(strcat( ...
        'DRTtools:', {'BHTHyperparameterBoundary', 'BHTNotConverged'})));
    state = warning('error', 'DRTtools:GridEdgePeak');
    restore = onCleanup(@() warning(state));
    [f, Z] = boundary20_case('C10');
    o = struct('max_attempts', 3, 'num_mc_samples', 500);
    b = testCase.verifyWarning(@() fit_bht(f, Z, o), 'DRTtools:GridSupport');
    message = lastwarn;
    testCase.verifySubstring(message, 'fast side');
    testCase.verifySubstring(message, sprintf('%.4g to %.4g ohm', b.diagnostics.grid_check.R_inf));
    testCase.verifySubstring(message, 'suggested_grid');
    testCase.verifyEqual(numel(regexp(message, '\n')), 0);
    testCase.verifyEmpty(b.diagnostics.pinned_side);
    o.extend_on_edge_peak = true;
    e = testCase.verifyWarningFree(@() fit_bht(f, Z, o));
    testCase.verifyTrue(e.grid_extended);
    testCase.verifyEqual(fieldnames(e.grid_extension).', ...
        {'first_grid', 'first_peaks', 'grid', 'reason'});
    testCase.verifyEqual(e.grid_extension.reason, 'grid_check');
    testCase.verifyEqual(e.grid_extension.grid, b.diagnostics.suggested_grid);
    testCase.verifyEqual(e.grid_extension.first_grid, b.grid_description);
    testCase.verifyFalse(e.diagnostics.grid_check.flagged);
    testCase.verifyGreaterThan(e.out_scores.s_res_re(1), 0.9);
    % a peak pinned in both parts and a flagged check: both
    clear restore
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
        'DRTtools:GridEdgePeak'));
    [f, Z] = boundary20_case('C06');
    testCase.verifyEqual(fit_bht(f, Z, o).grid_extension.reason, 'both');
end

function testBhtGridCheckIsTheProxyCheckAndChangesNothing(testCase)
    % The check is CHECK_TAU_GRID of the FIT_DRT proxy (lambda 1e-3, no L,
    % same nodes and basis). With grid_check false the result is that of
    % 2.1.3; with it, only diagnostics.grid_check and suggested_grid differ.
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture(strcat( ...
        'DRTtools:', {'BHTHyperparameterBoundary', 'BHTNotConverged', 'GridSupport', ...
        'GridEdgePeak', 'RinfTradeOff'})));
    [f, Z] = boundary20_case('C10');
    o = struct('max_attempts', 2, 'num_mc_samples', 200);
    on = fit_bht(f, Z, o);
    o.grid_check = false;
    off = fit_bht(f, Z, o);
    testCase.verifyEqual(rmfield(on, {'diagnostics', 'created'}), ...
        rmfield(off, {'diagnostics', 'created'}));
    names = fieldnames(on.diagnostics);
    testCase.verifyEqual(names{end}, 'grid_check');
    testCase.verifyEqual(fieldnames(off.diagnostics), names);
    testCase.verifyEqual(rmfield(on.diagnostics, {'grid_check', 'suggested_grid'}), ...
        rmfield(off.diagnostics, {'grid_check', 'suggested_grid'}));
    testCase.verifyEmpty(off.diagnostics.grid_check);
    testCase.verifyEmpty(off.diagnostics.suggested_grid);   % 2.1.3: nothing pinned
    o.grid_check = 0;
    testCase.verifyEmpty(fit_bht(f, Z, o).diagnostics.grid_check);
    proxy = struct('lambda', 1e-3, 'inductance', false, 'rbf_type', on.rbf_type, ...
        'shape_control', 'Shape Factor', 'coeff_value', on.epsilon, ...
        'tau_grid', on.tau_basis, 'grid_check', false);
    testCase.verifyEqual(on.diagnostics.grid_check, check_tau_grid(fit_drt(f, Z, proxy)));
    testCase.verifyError(@() fit_bht(f, Z, struct('grid_check', 2)), ...
        'DRTtools:InvalidBHTOptions');
end

function testShippedSamplesRaiseNoNewBhtWarning(testCase)
    % Regression: at default options no shipped sample gets a grid-edge or
    % grid-support warning from the BHT.
    files = dir(fullfile(testCase.TestData.root, 'import file samples', 'csv files', '*.csv'));
    testCase.assertNumElements(files, 7);
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture(strcat( ...
        'DRTtools:', {'BHTHyperparameterBoundary', 'BHTNotConverged'})));
    state = warning;
    restore = onCleanup(@() warning(state));
    warning('error', 'DRTtools:GridSupport');
    warning('error', 'DRTtools:GridEdgePeak');
    for k = 1:numel(files)
        [f, Z] = read_eis_file(fullfile(files(k).folder, files(k).name));
        b = fit_bht(f, Z, struct('num_mc_samples', 500));
        d = b.diagnostics;
        testCase.verifyTrue(d.grid_check.needed, files(k).name);
        testCase.verifyFalse(d.grid_check.flagged, files(k).name);
        testCase.verifyEmpty(d.pinned_side, files(k).name);
        testCase.verifyEmpty(d.suggested_grid, files(k).name);
    end
end

function testPartWithoutSignalRaisesNoSignal(testCase)
    % 2.1.5: Z'' of a pure resistor is identically zero, log(norm(y)) is
    % -Inf, and every start failed with DRTtools:BHTFitFailed.
    f = logspace(-2, 6, 61).';
    for inductance = [true, false]
        err = caught(@() fit_bht(f, complex(10 + 0*f, 0*f), ...
            struct('inductance', inductance)));
        testCase.verifyEqual(err.identifier, 'DRTtools:BHTNoSignal');
        testCase.verifySubstring(err.message, 'imaginary part');
        testCase.verifySubstring(err.message, 'identically zero');
        testCase.verifySubstring(err.message, 'pure resistor');
    end
    testCase.verifySubstring(err.message, 'zero, so');    % without L nothing is removed
    % Z' of a pure inductor is identically zero after removing R_inf; the
    % hint must not name a resistor.
    err = caught(@() fit_bht(f, complex(0*f, 2*pi*f*1e-6)));
    testCase.verifyEqual(err.identifier, 'DRTtools:BHTNoSignal');
    testCase.verifySubstring(err.message, 'real part');
    testCase.verifySubstring(err.message, 'after removing R_inf');
    testCase.verifySubstring(err.message, 'pure inductor');
    testCase.verifyEmpty(strfind(err.message, 'resistor'));
end

function testPureResistorAndInductorStillRuns(testCase)
    % Round-off leaves the projected data nonzero: these ran on 2.1.5 and
    % must not be caught by the guard.
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture(strcat( ...
        'DRTtools:', {'BHTHyperparameterBoundary', 'BHTNotConverged', ...
        'BHTInductiveDataWithoutL', 'GridEdgePeak', 'GridSupport'})));
    f = logspace(-2, 6, 61).';
    noise = RandStream('twister', 'Seed', 5);
    cases = {complex(10 + 0*f, 2*pi*f*1e-6), true; complex(10 + 0*f, 2*pi*f*1e-6), false; ...
        10 + 1e-9*complex(randn(noise, size(f)), randn(noise, size(f))), true};
    for k = 1:size(cases, 1)
        b = fit_bht(f, cases{k, 1}, struct('inductance', cases{k, 2}, 'num_mc_samples', 500));
        scores = struct2cell(b.out_scores);
        testCase.verifyTrue(all(isfinite(vertcat(scores{:}))), sprintf('case %d', k));
    end
end
