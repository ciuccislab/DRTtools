function tests = test_export
%TEST_EXPORT export_drt, export_fit_eis, the header and the atomic write.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    golden = fullfile(fileparts(mfilename('fullpath')), 'golden');
    data = load(fullfile(golden, 'datasets.mat'));
    lib = data.lib;
    state = warning('off');
    restore = onCleanup(@() warning(state));

    % The export goldens hold the LIB Gaussian fit (combined data, no L, 1st
    % order, lambda 1e-3) on the stored extended grid. The result is
    % refitted on that grid and given the stored coefficients, so that the
    % comparison tests the export, not the fit.
    cases = load(fullfile(golden, 'fit_drt_lib.mat')).cases;
    k = find(strcmp({cases.grid}, 'extended_window') & strcmp({cases.rbf_type}, 'Gaussian') & ...
        strcmp({cases.data_used}, 'Combined Re-Im Data') & ~[cases.inductance] & ...
        strcmp({cases.penalty_type}, '1st-order L2'));
    fit = fit_drt(lib.freq, complex(lib.Z_re, lib.Z_im), ...
        struct('tau_grid', cases(k).tau_basis));
    fit.x = cases(k).x;
    fit.R_inf = fit.x(2);
    fit.gamma_fine = map_array_to_gamma(fit.tau_fine, fit.tau_basis, fit.x(3:end), ...
        fit.epsilon, fit.rbf_type);
    testCase.TestData.fit = fit;

    run = load(fullfile(golden, 'bht_lib.mat')).runs(1);
    % the export goldens hold a BHT without L (inductance false)
    bht = fit_bht(lib.freq, complex(lib.Z_re, lib.Z_im), struct('tau_grid', ...
        run.tau_basis, 'max_attempts', 1, 'num_mc_samples', 100, 'inductance', false));
    for name = {'gamma_coefficients_re', 'gamma_coefficients_im', 'mu_R_inf'}
        bht.(name{1}) = run.(name{1});
    end
    testCase.TestData.bht = bht;
    testCase.TestData.bayes = load(fullfile(golden, 'bayes_lib.mat'));
    testCase.TestData.peaks = load(fullfile(golden, 'peaks_lib.mat')).peaks(3).p_result;
    testCase.TestData.export = load(fullfile(golden, 'export_lib.mat'));
end

function setup(testCase)
    folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
    testCase.TestData.folder = folder.Folder;
    testCase.TestData.file = fullfile(folder.Folder, 'export.csv');
end

% ---------------------------------------------------------------- goldens

function testGoldenDataRows(testCase)
    % Data rows of the golden exports, method by method. 'fine' rows are
    % written on the display grid stored in the goldens; 'measurement' rows
    % are evaluated at tau = 1/(2*pi*f).
    fit = testCase.TestData.fit;
    bayes = testCase.TestData.bayes;
    golden = testCase.TestData.export;
    file = testCase.TestData.file;
    for mode = {'fine', 'measurement'}
        tau_fine = golden.(['simple_' mode{1} '_1'])(:, 1);
        fit.tau_fine = tau_fine;
        bht = testCase.TestData.bht;
        bht.tau_fine = tau_fine;
        post = struct('tau_fine', tau_fine, 'gamma_mean_fine', bayes.gamma_mean_eval, ...
            'gamma_upper_fine', bayes.gamma_hi_eval, 'gamma_lower_fine', bayes.gamma_lo_eval, ...
            'gamma_mean_measurement', bayes.gamma_mean_measurement, ...
            'gamma_upper_measurement', bayes.gamma_hi_measurement, ...
            'gamma_lower_measurement', bayes.gamma_lo_measurement, 'seed', 0, ...
            'total_draws', 20000, 'burn_in', 10000, 'interval_probability', 0.99, ...
            'ess_min', NaN);
        exports = {'simple', fit, struct()
                   'credit', fit, struct('posterior', post)
                   'BHT', bht, struct()
                   'peak', fit, struct('peaks', testCase.TestData.peaks)};
        for m = 1:size(exports, 1)
            export_drt(file, exports{m, 2}, mode{1}, exports{m, 3});
            blocks = numeric_blocks(file);
            names = fieldnames(golden);
            names = sort(names(startsWith(names, [exports{m, 1} '_' mode{1} '_'])));
            verifyEqual(testCase, numel(blocks), numel(names), exports{m, 1});
            for b = 1:numel(names)
                expected = golden.(names{b});
                verifySize(testCase, blocks{b}, size(expected), names{b});
                scale = max(abs(expected), [], 1);
                verifyLessThanOrEqual(testCase, max(abs(blocks{b} - expected)./scale, [], 1), ...
                    1e-10, names{b});
            end
        end
    end
end

% ------------------------------------------ data blocks and display types

function testPeakBlockUsesPhysicalCoordinatesAndUnits(testCase)
    p = [1.25, 2.5, 4.75; -3.0, 0.125, 2.25; 0.2, 0.35, 0.5];
    file = testCase.TestData.file;
    export_drt(file, testCase.TestData.fit, 'fine', struct('peaks', p));
    blocks = numeric_blocks(file);
    text = fileread(file);
    tau_peak = exp(p(2, :)).';
    verifyEqual(testCase, blocks{1}, [(1:3).', p.', tau_peak, 1./(2*pi*tau_peak)], 'AbsTol', 0);
    verifyTrue(testCase, contains(text, ['peak_number, peak_height_ohm, mu_ln_tau, ' ...
        'sigma_ln_tau, tau_peak_s, characteristic_frequency_peak_hz']));
    verifyTrue(testCase, contains(text, '# peak_count: 3'));
    % Profiles: tau, MAP gamma, then one Gaussian per peak.
    tau = testCase.TestData.fit.tau_fine(:);
    verifyEqual(testCase, blocks{2}(:, 5), p(1, 3)*exp(-(log(tau) - p(2, 3)).^2/(2*p(3, 3)^2)), ...
        'AbsTol', 0);
    verifyTrue(testCase, contains(text, ...
        'tau_s, map_gamma_ohm, peak_gamma_ohm_1, peak_gamma_ohm_2, peak_gamma_ohm_3'));
end

function testUnitTauPeakExportsAsOneSecond(testCase)
    file = testCase.TestData.file;
    export_drt(file, testCase.TestData.fit, 'fine', struct('peaks', [2; 0; 0.4]));
    blocks = numeric_blocks(file);
    verifyEqual(testCase, blocks{1}(3), 0, 'AbsTol', 0);
    verifyEqual(testCase, blocks{1}(5), 1, 'AbsTol', 0);
    verifyEqual(testCase, blocks{1}(6), 1/(2*pi), 'AbsTol', 0);
end

function testFineGridUsesPlottedRows(testCase)
    fit = testCase.TestData.fit;
    file = testCase.TestData.file;
    export_drt(file, fit, 'fine', struct('drt_type', 2));
    blocks = numeric_blocks(file);
    verifySize(testCase, blocks{1}, [numel(fit.tau_fine), 2]);
    verifyEqual(testCase, blocks{1}(:, 1), 1./(2*pi*fit.tau_fine(:)), 'AbsTol', 0);
    verifyEqual(testCase, blocks{1}(:, 2), fit.gamma_fine(:), 'AbsTol', 0);
end

function testMeasurementGridEvaluatesRbfAtInputFrequencies(testCase)
    fit = testCase.TestData.fit;
    file = testCase.TestData.file;
    export_drt(file, fit, 'measurement', struct('drt_type', 2));
    blocks = numeric_blocks(file);
    expected = map_array_to_gamma(1./(2*pi*fit.freq), fit.tau_basis, fit.x(3:end), ...
        fit.epsilon, fit.rbf_type);
    verifySize(testCase, blocks{1}, [numel(fit.freq), 2]);
    verifyEqual(testCase, blocks{1}(:, 1), fit.freq, 'AbsTol', 0);
    verifyEqual(testCase, blocks{1}(:, 2), expected, 'AbsTol', 0);
end

function testScientificDataRowsRoundTripDoublePrecision(testCase)
    fit = testCase.TestData.fit;
    fit.active(1) = true;
    fit.x(1:2) = [pi; sqrt(2)];
    file = testCase.TestData.file;
    export_drt(file, fit, 'fine');
    text = fileread(file);
    blocks = numeric_blocks(file);
    verifyEqual(testCase, blocks{1}, [fit.tau_fine(:), fit.gamma_fine(:)], 'AbsTol', 0);
    verifyTrue(testCase, contains(text, ['L_henry, ' sprintf('%.17g', pi)]));
    verifyTrue(testCase, contains(text, ['R_inf_ohm, ' sprintf('%.17g', sqrt(2))]));
end

function testBhtExportRecordsUndeterminedLimit(testCase)
    bht = testCase.TestData.bht;
    bht.out_dict_real.sigma_lambda_limit_status = 'undetermined';
    bht.out_dict_real.sigma_lambda_at_limit = false;
    file = testCase.TestData.file;
    export_drt(file, bht, 'measurement');
    testCase.verifySubstring(fileread(file), 'BHTLimitUndetermined');
end

function testBhtExportLabelsDisabledInductanceAsNotFitted(testCase)
    bht = testCase.TestData.bht;
    bht.mu_L_0 = 123;   % must not be presented as a fitted parameter
    file = testCase.TestData.file;
    export_drt(file, bht, 'measurement');
    text = fileread(file);
    verifyTrue(testCase, contains(text, '# inductance: 0'));
    verifyTrue(testCase, contains(text, '# lambda: not applicable'));
    verifyTrue(testCase, contains(text, 'L_henry_not_fitted, 0'));
    verifyFalse(testCase, contains(text, 'L_henry, 123'));
    verifyTrue(testCase, contains(text, ['R_inf_ohm, ' sprintf('%.17g', bht.mu_R_inf)]));

    % An unfitted R_inf (Im data) of a DRT fit, and a fitted BHT inductance.
    fit = testCase.TestData.fit;
    fit.active(2) = false;
    export_drt(file, fit, 'fine');
    verifyTrue(testCase, contains(fileread(file), 'R_inf_ohm_not_fitted, 0'));
    bht.inductance = true;
    export_drt(file, bht, 'fine');
    verifyTrue(testCase, contains(fileread(file), 'L_henry, 123'));
end

function testEveryMethodAndDisplayTypeUsesItsJacobian(testCase)
    % Column names and values for the six display types, with Jacobians
    % computed here independently of DRT_DISPLAY.
    fit = testCase.TestData.fit;
    file = testCase.TestData.file;
    tau = 1./(2*pi*fit.freq);
    f = fit.freq;
    x = {tau, f, tau, f, 1./tau, 1./tau};
    jacobian = {1, 1, 1./tau, 1./f, 1, tau};
    y = {'gamma_ohm', 'gamma_ohm', 'g_tau_ohm_per_s', 'g_frequency_ohm_per_hz', ...
        'gamma_ohm', 'g_reciprocal_tau_ohm_s'};
    x_name = {'tau_s', 'characteristic_frequency_hz', 'tau_s', ...
        'characteristic_frequency_hz', 'reciprocal_tau_per_s', 'reciprocal_tau_per_s'};
    gamma = map_array_to_gamma(tau, fit.tau_basis, fit.x(3:end), fit.epsilon, fit.rbf_type);
    bht = testCase.TestData.bht;
    gamma_re = map_array_to_gamma(tau, bht.tau_basis, bht.gamma_coefficients_re, ...
        bht.epsilon, bht.rbf_type);
    for t = 1:6
        export_drt(file, fit, 'measurement', struct('drt_type', t));
        blocks = numeric_blocks(file);
        verifyEqual(testCase, blocks{1}, [x{t}, gamma.*jacobian{t}], 'RelTol', 1e-14);
        verifyTrue(testCase, contains(fileread(file), [x_name{t} ', ' y{t} newline]));

        export_drt(file, bht, 'measurement', struct('drt_type', t));
        blocks = numeric_blocks(file);
        verifyEqual(testCase, blocks{1}(:, 2), gamma_re.*jacobian{t}, 'RelTol', 1e-14);
        heads = strcat({'real_mean_', 'imaginary_mean_'}, y{t});
        if strcmp(y{t}, 'gamma_ohm')
            heads = {'gamma_real_mean_ohm', 'gamma_imaginary_mean_ohm'};
        end
        verifyTrue(testCase, contains(fileread(file), strjoin([x_name(t), heads], ', ')));
    end
end

function testPosteriorMeasurementBandsAndCreditExport(testCase)
    % The measurement bands of sample_drt_posterior equal the fine bands
    % computed on the grid tau = 1/(2*pi*f) from the same draws.
    state = warning;
    testCase.addTeardown(@() warning(state));
    warning('off', 'DRTtools:LowEffectiveTailSupport');
    warning('off', 'DRTtools:OpenLowFrequencyTail');
    [freq, Z] = make_zarc_data(4);
    noise = RandStream('twister', 'Seed', 7);
    Z = Z + 0.01*abs(Z).*complex(randn(noise, size(Z)), randn(noise, size(Z)));
    fit = fit_drt(freq, Z, struct('lambda', 1, 'tau_grid', logspace(-6, 2, 17)));
    post = sample_drt_posterior(fit, struct('total_draws', 4000));
    on_measured = fit;
    on_measured.tau_fine = 1./(2*pi*fit.freq);
    reference = sample_drt_posterior(on_measured, struct('total_draws', 4000));
    % Same draws; only the BLAS blocking of the mapping differs (roundoff).
    tol = 1e-12*max(reference.gamma_upper_fine);
    verifyEqual(testCase, post.gamma_mean_measurement, reference.gamma_mean_fine, 'AbsTol', tol);
    verifyEqual(testCase, post.gamma_lower_measurement, reference.gamma_lower_fine, 'AbsTol', tol);
    verifyEqual(testCase, post.gamma_upper_measurement, reference.gamma_upper_fine, 'AbsTol', tol);
    verifyEqual(testCase, [post.total_draws, post.burn_in, post.interval_probability], ...
        [4000, 2000, 0.99]);

    file = testCase.TestData.file;
    export_drt(file, fit, 'measurement', struct('posterior', post));
    blocks = numeric_blocks(file);
    verifyEqual(testCase, blocks{1}(:, 3:5), [post.gamma_mean_measurement, ...
        post.gamma_upper_measurement, post.gamma_lower_measurement], 'AbsTol', 0);
    export_drt(file, fit, 'fine', struct('posterior', post, 'drt_type', 3));
    blocks = numeric_blocks(file);
    verifyEqual(testCase, blocks{1}(:, [1 5]), [post.tau_fine, ...
        post.gamma_lower_fine./post.tau_fine], 'RelTol', 1e-15);
    text = fileread(file);
    verifyTrue(testCase, contains(text, ['tau_s, map_g_tau_ohm_per_s, ' ...
        'posterior_mean_g_tau_ohm_per_s, upper_g_tau_ohm_per_s, lower_g_tau_ohm_per_s']));
    verifyTrue(testCase, contains(text, '# total_draws: 4000') && ...
        contains(text, '# burn_in: 2000') && contains(text, '# seed: 0'));
end

% ------------------------------------------------------------ fitted EIS

function testFittedEisRowsRoundTripDoublePrecision(testCase)
    fit = testCase.TestData.fit;
    fit.Z_fit(1:3) = complex([pi; realmin; 1 + eps], -[sqrt(3); realmax; 1 - eps]);
    fit.residual(1:2) = complex([eps; -1/7], [-realmin; realmax]);
    file = testCase.TestData.file;
    export_fit_eis(file, fit);
    blocks = numeric_blocks(file);
    verifyEqual(testCase, blocks{end}, [fit.freq, real(fit.Z_fit), imag(fit.Z_fit), ...
        real(fit.residual), imag(fit.residual)], 'AbsTol', 0);
    verifyTrue(testCase, contains(fileread(file), ['observation_frequency_hz, mu_Z_re_ohm, ' ...
        'mu_Z_im_ohm, Z_re_res_ohm, Z_im_res_ohm']));
end

function testBhtFittedEisHasHilbertBandsAndScores(testCase)
    bht = testCase.TestData.bht;
    file = testCase.TestData.file;
    export_fit_eis(file, bht);
    blocks = numeric_blocks(file);
    verifyEqual(testCase, blocks{end}, [bht.freq, bht.mu_Z_re, bht.mu_Z_im, ...
        bht.mu_Z_H_re_agm, bht.mu_Z_H_im_agm, bht.band_re_agm, bht.band_im_agm, ...
        bht.res_H_re, bht.res_H_im], 'AbsTol', 0);
    text = fileread(file);
    verifyTrue(testCase, contains(text, ['observation_frequency_hz, mu_Z_re_ohm, ' ...
        'mu_Z_im_ohm, Z_H_re_ohm, Z_H_im_ohm, Z_H_re_band_ohm, Z_H_im_band_ohm, ' ...
        'Z_H_re_res_ohm, Z_H_im_res_ohm']));
    s = bht.out_scores;
    verifyTrue(testCase, contains(text, sprintf('s_res_re, %.17g, %.17g, %.17g\n', s.s_res_re)));
    verifyTrue(testCase, contains(text, sprintf('s_JSD_im, %.17g\n', s.s_JSD_im)));
    header = read_header(file);
    verifyEqual(testCase, str2double(strsplit(header.s_res_im, ',')), s.s_res_im.', 'AbsTol', 0);
    verifyEqual(testCase, str2double(header.s_HD_re), s.s_HD_re, 'AbsTol', 0);
end

% ------------------------------------------------- header and round trip

function testRoundTripReadBack(testCase)
    % A generic CSV reader (comments '#', three label lines) recovers the
    % rows bit for bit, and the header values parse back to the result.
    fit = testCase.TestData.fit;
    file = testCase.TestData.file;
    export_drt(file, fit, 'fine');
    fid = fopen(file);
    cols = textscan(fid, '%f %f', 'Delimiter', ',', 'CommentStyle', '#', 'HeaderLines', 0, ...
        'TreatAsEmpty', {'L_henry_not_fitted', 'R_inf_ohm', 'tau_s', 'gamma_ohm'});
    fclose(fid);
    rows = [cols{:}];
    verifyEqual(testCase, rows(4:end, :), [fit.tau_fine(:), fit.gamma_fine(:)], 'AbsTol', 0);
    verifyEqual(testCase, rows(2, 2), fit.R_inf, 'AbsTol', 0);

    header = read_header(file);
    verifyEqual(testCase, header.software_version, fit.software_version);
    verifyEqual(testCase, header.created, fit.created);
    verifyEqual(testCase, str2double(header.epsilon), fit.epsilon, 'AbsTol', 0);
    verifyEqual(testCase, str2double(header.lambda), fit.lambda, 'AbsTol', 0);
    verifyEqual(testCase, str2double(header.coeff_value), fit.coeff_value, 'AbsTol', 0);
    verifyEqual(testCase, str2double(header.tau_min_s), fit.tau_basis(1), 'AbsTol', 0);
    verifyEqual(testCase, str2double(header.tau_max_s), fit.tau_basis(end), 'AbsTol', 0);
    verifyEqual(testCase, str2double(header.N_tau), numel(fit.tau_basis));
    verifyEqual(testCase, header.tau_grid_policy, 'explicit');
    verifyEqual(testCase, header.data_used, 'Combined Re-Im Data');
    verifyEqual(testCase, header.export_grid, 'fine');
    verifyEqual(testCase, header.drt_type, '1');
    verifyEqual(testCase, str2double(header.sigma_noise), fit.sigma_noise, 'AbsTol', 0);
    verifyEqual(testCase, header.weights, 'none');
end

function testFittedEisReadsBackWithReadEisFile(testCase)
    % The header records the unit and sign of the source file; read_eis_file
    % reads the export by its column names, in Hz with signed Z''.
    [freq, Z] = make_zarc_data(5);
    folder = testCase.TestData.folder;
    sources = {'freq,Z_real,-Z_imag', freq, -imag(Z), 'negative_Z_double_prime', 'Hz'; ...
        'omega (rad/s),Zre,Zim', 2*pi*freq, imag(Z), 'signed_Z_double_prime', 'rad/s'};
    for k = 1:size(sources, 1)
        source = fullfile(folder, sprintf('source_%d.csv', k));
        fid = fopen(source, 'w');
        fprintf(fid, '%s\n', sources{k, 1});
        fprintf(fid, '%.17g,%.17g,%.17g\n', [sources{k, 2}, real(Z), sources{k, 3}].');
        fclose(fid);
        [f_in, Z_in, info] = read_eis_file(source);
        verifyEqual(testCase, {info.imaginary_convention, info.frequency_unit}, ...
            sources(k, 4:5));
        fit = fit_drt(f_in, Z_in);
        file = testCase.TestData.file;
        export_fit_eis(file, fit, struct('import_info', info));
        [f_out, Z_out, info_out] = read_eis_file(file);
        verifyEqual(testCase, {info_out.imaginary_convention, info_out.frequency_unit}, ...
            {'signed_Z_double_prime', 'Hz'}, sources{k, 1});
        verifyEqual(testCase, f_out, fit.freq(:), 'RelTol', 1e-12, sources{k, 1});
        verifyLessThanOrEqual(testCase, max(abs(Z_out - fit.Z_fit(:))), ...
            1e-12*max(abs(fit.Z_fit)), sources{k, 1});
    end
end

function testDrtExportIsNotASpectrum(testCase)
    % read_eis_file refuses every export_drt file, whatever its rows,
    % columns and display type, instead of reading tau as the frequency.
    state = warning;
    testCase.addTeardown(@() warning(state));
    warning('off', 'DRTtools:LowEffectiveTailSupport');
    warning('off', 'DRTtools:OpenLowFrequencyTail');
    [freq, Z] = make_zarc_data(4);
    fit = fit_drt(freq, Z, struct('lambda', 1e-3, 'tau_grid', logspace(-6, 2, 17)));
    post = sample_drt_posterior(fit, struct('total_draws', 4000));
    bht = testCase.TestData.bht;
    p = [1.25, 2.5; -3.0, 0.125; 0.2, 0.35];
    exports = {fit, struct(), 'tau_s, gamma_ohm'; ...
        fit, struct('posterior', post), 'tau_s, map_gamma_ohm, ...'; ...
        bht, struct(), 'tau_s, gamma_real_mean_ohm, ...'; ...
        testCase.TestData.fit, struct('peaks', p), 'peak_number, peak_height_ohm, ...'; ...
        fit, struct('drt_type', 2), 'characteristic_frequency_hz, gamma_ohm'; ...
        bht, struct('drt_type', 4), 'characteristic_frequency_hz, real_mean_g_frequency_ohm_per_hz, ...'};
    file = testCase.TestData.file;
    for k = 1:size(exports, 1)
        for mode = {'fine', 'measurement'}
            export_drt(file, exports{k, 1}, mode{1}, exports{k, 2});
            label = sprintf('export %d, %s', k, mode{1});
            verifyError(testCase, @() read_eis_file(file), 'DRTtools:NotASpectrum', label);
            try
                read_eis_file(file);
            catch err
                verifyEqual(testCase, err.message, sprintf(['"%s" is a DRTtools export ' ...
                    'of a DRT (columns %s), not a spectrum; import the measured data, ' ...
                    'or a fitted-EIS export.'], file, exports{k, 3}), label);
            end
        end
    end
end

function testFittedEisOfFitAndBhtReadsBackExactly(testCase)
    % A fitted-EIS export is a spectrum: its frequency and fitted Z read back
    % bit for bit, for a fit and for a BHT result.
    file = testCase.TestData.file;
    fit = testCase.TestData.fit;
    export_fit_eis(file, fit);
    [f, Z] = read_eis_file(file);
    verifyEqual(testCase, [f, real(Z), imag(Z)], [fit.freq(:), real(fit.Z_fit(:)), ...
        imag(fit.Z_fit(:))], 'AbsTol', 0);
    bht = testCase.TestData.bht;
    export_fit_eis(file, bht);
    [f, Z] = read_eis_file(file);
    verifyEqual(testCase, [f, real(Z), imag(Z)], [bht.freq(:), bht.mu_Z_re(:), ...
        bht.mu_Z_im(:)], 'AbsTol', 0);
end

function testAreaSpecificUnitSurvivesTheFittedEisRoundTrip(testCase)
    % A fitted export of data in mOhm cm^2: the '# impedance_unit:' line
    % gives the unit of a DRTtools export, and the suffix _ohm of the column
    % names stands for it. CSV and TXT, fit and BHT, read back exactly and in
    % ohm cm^2, and a reimported file exported again keeps the unit.
    state = warning;
    testCase.addTeardown(@() warning(state));
    warning('off', 'DRTtools:GridEdgePeak');
    fixtures = fullfile(fileparts(mfilename('fullpath')), 'fixtures', 'area_unit');
    area = [char(937) ' cm' char(178)];
    [freq, Z, info] = read_eis_file(fullfile(fixtures, 'area_minus.csv'));
    verifyEqual(testCase, {info.impedance_unit, info.impedance_unit_source}, {area, ['m' area]});
    fit = fit_drt(freq, Z);
    bht = fit_bht(freq, Z, struct('max_attempts', 1, 'num_mc_samples', 100));
    results = {fit, complex(real(fit.Z_fit), imag(fit.Z_fit)), ...
        'observation_frequency_hz, mu_Z_re_ohm, mu_Z_im_ohm, Z_re_res_ohm, Z_im_res_ohm'; ...
        bht, complex(bht.mu_Z_re, bht.mu_Z_im), ['observation_frequency_hz, mu_Z_re_ohm, ' ...
        'mu_Z_im_ohm, Z_H_re_ohm, Z_H_im_ohm, Z_H_re_band_ohm, Z_H_im_band_ohm, ' ...
        'Z_H_re_res_ohm, Z_H_im_res_ohm']};
    for k = 1:size(results, 1)
        for ext = {'.csv', '.txt'}
            file = fullfile(testCase.TestData.folder, ['fit' ext{1}]);
            export_fit_eis(file, results{k, 1}, struct('import_info', info));
            [h, keys] = read_header(file);
            verifyEqual(testCase, {h.impedance_unit, h.impedance_unit_source}, {area, ['m' area]});
            verifyEqual(testCase, find(strcmp(keys, 'impedance_unit')), ...
                find(strcmp(keys, 'removed_rows')) + 1);
            verifySubstring(testCase, fileread(file), [newline results{k, 3} newline]);
            [f_back, Z_back, info_back] = read_eis_file(file);
            label = sprintf('result %d, %s', k, ext{1});
            verifyEqual(testCase, [f_back, Z_back], [results{k, 1}.freq(:), results{k, 2}(:)], ...
                'AbsTol', 0, label);
            verifyEqual(testCase, {info_back.impedance_unit, info_back.impedance_unit_source}, ...
                {area, area}, label);
            % the reimported file, fitted and exported again
            again = fullfile(testCase.TestData.folder, ['again' ext{1}]);
            export_fit_eis(again, fit_drt(f_back, Z_back), struct('import_info', info_back));
            h = read_header(again);
            verifyEqual(testCase, {h.impedance_unit, h.impedance_unit_source, h.source_file}, ...
                {area, area, file}, label);
            [~, ~, info_again] = read_eis_file(again);
            verifyEqual(testCase, {info_again.impedance_unit, info_again.impedance_unit_source}, ...
                {area, area}, label);
        end
    end
    % mat_area.csv, a fitted DRTtools export with an
    % '# impedance_unit:' line, reads in ohm cm^2, with its values
    file = fullfile(fixtures, 'mat_area.csv');
    lines = readlines(file);
    rows = str2double(split(lines(find(startsWith(lines, 'observation'), 1) + 1:end - ...
        (lines(end) == "")), ','));
    [f, Z, info] = read_eis_file(file);
    verifyEqual(testCase, [f, real(Z), imag(Z)], rows(:, 1:3), 'AbsTol', 0);
    verifyEqual(testCase, {info.impedance_unit, info.impedance_unit_source}, {area, area});
end

function testPlainOhmExportReadsBackInOhm(testCase)
    % Plain-ohm exports keep every header line and read back in ohm, with
    % or without import_info; impedance_unit_source of the reimported file
    % is the unit of its values.
    [freq, Z] = make_zarc_data(5);
    file = testCase.TestData.file;
    source = fullfile(testCase.TestData.folder, 'ohm.csv');
    fid = fopen(source, 'w');
    fprintf(fid, 'freq / Hz,Zreal (Ohm),Zimag (Ohm)\n');
    fprintf(fid, '%.17g,%.17g,%.17g\n', [freq, real(Z), imag(Z)].');
    fclose(fid);
    [f_in, Z_in, info] = read_eis_file(source);
    fit = fit_drt(f_in, Z_in);
    export_fit_eis(file, fit, struct('import_info', info));
    [~, keys] = read_header(file);
    verifyEqual(testCase, keys(3:8), {'source_file', 'frequency_unit', ...
        'imaginary_convention', 'removed_rows', 'impedance_unit', 'impedance_unit_source'});
    [~, ~, back] = read_eis_file(file);
    verifyEqual(testCase, {back.impedance_unit, back.impedance_unit_source}, ...
        {char(937), char(937)});
    export_fit_eis(file, fit);
    verifyFalse(testCase, contains(fileread(file), 'impedance_unit'));
    [~, Z_back, back] = read_eis_file(file);
    verifyEqual(testCase, {back.impedance_unit, back.impedance_unit_source}, ...
        {char(937), char(937)});
    verifyEqual(testCase, Z_back, fit.Z_fit(:), 'AbsTol', 0);
end

function testExportUnitLinesAndColumnNamesMustAgree(testCase)
    % In a DRTtools export the '# impedance_unit:' line gives the unit and
    % the suffix _ohm stands for it. A unit written otherwise in a column
    % name must be that of the line, the source line must have its area,
    % and the line must be one unit of impedance; otherwise the file is
    % refused. '# impedance_unit_source:' converts nothing.
    area = [char(937) ' cm' char(178)];
    [freq, Z] = make_zarc_data(5);
    fit = fit_drt(freq, Z);
    info = struct('source', 'cell.csv', 'frequency_unit', 'Hz', 'imaginary_convention', ...
        'signed_Z_double_prime', 'removed_rows', [], 'impedance_unit', area, ...
        'impedance_unit_source', ['k' area]);
    file = testCase.TestData.file;
    export_fit_eis(file, fit, struct('import_info', info));
    text = fileread(file);
    edited = fullfile(testCase.TestData.folder, 'edited.csv');
    head = 'observation_frequency_hz, mu_Z_re_ohm, mu_Z_im_ohm';
    function [Z_read, info_read] = read_edited(varargin)
        changed = text;
        for n = 1:2:numel(varargin)
            changed = strrep(changed, varargin{n}, varargin{n + 1});
        end
        fid = fopen(edited, 'w', 'n', 'UTF-8');
        fwrite(fid, changed, 'char');
        fclose(fid);
        [~, Z_read, info_read] = read_eis_file(edited);
    end
    % as written, and with a column unit that agrees: ohm cm^2, factor 1
    [Z_read, info_read] = read_edited();
    verifyEqual(testCase, Z_read, fit.Z_fit(:), 'AbsTol', 0);
    verifyEqual(testCase, {info_read.impedance_unit, info_read.impedance_unit_source}, {area, area});
    [Z_read, info_read] = read_edited(head, ['observation_frequency_hz, mu_Z_re (Ohm cm^2), ' ...
        'mu_Z_im (Ohm cm^2)']);
    verifyEqual(testCase, Z_read, fit.Z_fit(:), 'AbsTol', 0);
    verifyEqual(testCase, info_read.impedance_unit, area);
    % a prefixed unit in the line converts the values, as in a column name
    [Z_read, info_read] = read_edited(['# impedance_unit: ' area], ['# impedance_unit: m' area], ...
        ['# impedance_unit_source: k' area], '# impedance_unit_source: Ohm cm^2');
    verifyEqual(testCase, Z_read, 1e-3*fit.Z_fit(:), 'RelTol', 1e-15);
    verifyEqual(testCase, {info_read.impedance_unit, info_read.impedance_unit_source}, ...
        {area, ['m' area]});
    % refused: a column in another unit than the line, a column without
    % the area, a source line without the area, a line that is no unit,
    % two different lines
    refused = {
        {head, 'observation_frequency_hz, mu_Z_re (mOhm cm^2), mu_Z_im (mOhm cm^2)'}, 'DRTtools:ImpedanceUnitMismatch'
        {head, 'observation_frequency_hz, mu_Z_re (Ohm), mu_Z_im_ohm'}, 'DRTtools:ImpedanceUnitMismatch'
        {['# impedance_unit_source: k' area], ['# impedance_unit_source: k' char(937)]}, 'DRTtools:ImpedanceUnitMismatch'
        {['# impedance_unit: ' area], ['# impedance_unit: ' char(937)]}, 'DRTtools:ImpedanceUnitMismatch'
        {['# impedance_unit: ' area], '# impedance_unit: V'}, 'DRTtools:UnsupportedImpedanceUnit'
        {['# impedance_unit: ' area], sprintf('# impedance_unit: %s\n# impedance_unit: %s', area, char(937))}, 'DRTtools:ImpedanceUnitMismatch'};
    for k = 1:size(refused, 1)
        verifyError(testCase, @() read_edited(refused{k, 1}{:}), refused{k, 2}, ...
            sprintf('case %d', k));
    end
    err = caught(@() read_edited(head, ['observation_frequency_hz, mu_Z_re (mOhm cm^2), ' ...
        'mu_Z_im (mOhm cm^2)']));
    verifyEqual(testCase, err.message, sprintf(['Column 2 "mu_Z_re (mOhm cm^2)" (Z'') of ' ...
        'the DRTtools export "%s" is in m%s, but its line "# impedance_unit: %s" gives ' ...
        '%s. In a DRTtools export that line gives the unit of the values; correct the ' ...
        'column name or the line so that they agree.'], edited, area, area, area));
end

function testExportSavedInAnotherEncodingNamesTheEncoding(testCase)
    % An export saved again in Windows-1252 (as a spreadsheet program may do)
    % has "? cm" and the byte 0xB2 where DRTtools wrote UTF-8 "Ω cm²". It is
    % refused, and the message says that the encoding may be the cause.
    [freq, Z] = make_zarc_data(5);
    area = [char(937) ' cm' char(178)];
    info = struct('source', 'cell.csv', 'frequency_unit', 'Hz', 'imaginary_convention', ...
        'signed_Z_double_prime', 'removed_rows', [], 'impedance_unit', area, ...
        'impedance_unit_source', area);
    file = testCase.TestData.file;
    export_fit_eis(file, fit_drt(freq, Z), struct('import_info', info));
    fid = fopen(file, 'r');
    bytes = fread(fid, Inf, '*uint8').';
    fclose(fid);
    utf8 = unicode2native(area, 'UTF-8');
    bytes = strrep(char(bytes), char(utf8), char([uint8('? cm'), uint8(178)]));
    fid = fopen(file, 'w');
    fwrite(fid, uint8(bytes));
    fclose(fid);
    err = caught(@() read_eis_file(file));
    verifyEqual(testCase, err.identifier, 'DRTtools:UnsupportedImpedanceUnit');
    verifySubstring(testCase, err.message, 'saved again in another encoding than UTF-8');
end

function testHeaderNoiseAndWeights(testCase)
    % fit_drt results get sigma_noise and the weights after the lambda lines
    [freq, Z] = make_zarc_data(5);
    file = testCase.TestData.file;
    cases = {[], 'none'; 'relative', 'relative'; 0.25, 'scalar 0.25'; ...
        0.01*abs(Z), sprintf('per-frequency (%d values)', numel(Z))};
    for k = 1:size(cases, 1)
        fit = fit_drt(freq, Z, struct('weights', cases{k, 1}));
        export_drt(file, fit, 'fine', struct('selection', struct('rule', ...
            'one_standard_error', 'rho', 0.1, 'scores', zeros(5, 13), 'folds', 'interleaved')));
        h = read_header(file);
        verifyEqual(testCase, h.weights, cases{k, 2});
        verifyEqual(testCase, str2double(h.sigma_noise), fit.sigma_noise, 'AbsTol', 0);
        keys = fieldnames(h);
        verifyEqual(testCase, find(strcmp(keys, 'sigma_noise')), find(strcmp(keys, 'folds')) + 1);
        verifyEqual(testCase, find(strcmp(keys, 'weights')), find(strcmp(keys, 'sigma_noise')) + 1);
    end
    % the per-frequency std are kept in the sorted order of fit.freq
    fit = fit_drt(flipud(freq), flipud(Z), struct('weights', flipud(0.01*abs(Z))));
    verifyEqual(testCase, fit.weights, 0.01*abs(fit.Z));
    % a BHT result has neither line
    export_drt(file, testCase.TestData.bht, 'fine');
    h = read_header(file);
    verifyFalse(testCase, isfield(h, 'sigma_noise') || isfield(h, 'weights'));
end

function testHeaderKeysSelectionImportAndSanitising(testCase)
    fit = testCase.TestData.fit;
    file = testCase.TestData.file;
    info = struct('source', sprintf('C:\\data\\cell 1\r\nrun 2.txt'), 'frequency_unit', ...
        'rad/s', 'imaginary_convention', 'negative_Z_double_prime', 'removed_rows', [3; 5], ...
        'discarded_inductive_rows', 7);
    sel = struct('rule', 'minimum_mean', 'rule_applied', 'one_standard_error', ...
        'fallback', true, 'rho', 0.1, 'scores', zeros(5, 13), 'folds', 'interleaved');
    export_drt(file, fit, 'measurement', struct('selection', sel, 'import_info', info));
    lines = splitlines(string(fileread(file)));
    header = lines(startsWith(lines, '#'));
    verifyTrue(testCase, all(~cellfun(@isempty, regexp(cellstr(header), '^# \w+: \S'))));
    verifyGreaterThanOrEqual(testCase, numel(header), 20);
    h = read_header(file);
    verifyEqual(testCase, h.source_file, 'C:\data\cell 1 run 2.txt');
    verifyEqual(testCase, h.frequency_unit, 'rad/s');
    verifyEqual(testCase, h.imaginary_convention, 'negative_Z_double_prime');
    verifyEqual(testCase, h.removed_rows, '3, 5');
    verifyEqual(testCase, h.discarded_inductive_rows, '7');
    verifyEqual(testCase, h.selection_rule, 'minimum_mean');
    verifyEqual(testCase, h.selection_rule_applied, 'one_standard_error');
    verifyEqual(testCase, h.selection_fallback, '1');
    verifyEqual(testCase, str2double(h.rho), 0.1);
    verifyEqual(testCase, h.fold_count, '5');
    verifyEqual(testCase, h.folds, 'interleaved');
    verifyEqual(testCase, h.inductance, '0');
    verifyFalse(testCase, isfield(h, 'seed'));
end

% ----------------------------------------------------------- grid support

function testGridSupportLinesOfADefaultFit(testCase)
    % A control spectrum (C01) at default options: the check is ok and no
    % warning is raised. The grid-support lines follow N_tau, warnings ends
    % the header, and the other keys keep their order.
    [freq, Z] = boundary20_case('C01');
    fit = verifyWarningFree(testCase, @() fit_drt(freq, Z));
    file = testCase.TestData.file;
    export_drt(file, fit, 'fine', struct('import_info', struct('source', 'C01.csv', ...
        'frequency_unit', 'Hz', 'imaginary_convention', 'signed_Z_double_prime', ...
        'removed_rows', [])));
    [h, keys] = read_header(file);
    d = fit.diagnostics;
    verifyEqual(testCase, str2double({h.fast_margin_decades, h.slow_margin_decades}), ...
        d.margins, 'AbsTol', 0);
    verifyEqual(testCase, str2double({h.extrapolated_area_fast_ohm, ...
        h.extrapolated_area_slow_ohm}), d.extrapolated_area, 'AbsTol', 0);
    verifyEqual(testCase, {h.grid_extended, h.pinned_peaks, h.grid_check, h.warnings}, ...
        {'0', '0', 'ok', 'none'});
    verifyEqual(testCase, str2double(h.grid_check_peaks_at_new_end), ...
        nnz(d.grid_check.peaks.at_new_end));
    old = {'software_version', 'created', 'source_file', 'frequency_unit', ...
        'imaginary_convention', 'removed_rows', 'data_used', 'inductance', 'rbf_type', ...
        'shape_control', 'coeff_value', 'epsilon', 'penalty_type', 'lambda', ...
        'sigma_noise', 'weights', 'tau_grid_policy', 'tau_min_s', 'tau_max_s', 'N_tau', ...
        'export_grid', 'drt_type'};
    new = {'fast_margin_decades', 'slow_margin_decades', 'grid_extended', 'pinned_peaks', ...
        'extrapolated_area_fast_ohm', 'extrapolated_area_slow_ohm', 'grid_check', ...
        'grid_check_peaks_at_new_end'};
    verifyEqual(testCase, keys, [old(1:20), new, old(21:22), {'warnings'}]);
    verifyEqual(testCase, keys(~ismember(keys, [new, {'warnings'}])), old);
end

function testGridSupportLinesOfAFlaggedFit(testCase)
    % C10 on the legacy grid at lambda 1e-3: the check is flagged on the
    % fast side, and its R_inf change and residual ratio are written.
    state = warning('off', 'DRTtools:GridSupport');
    testCase.addTeardown(@() warning(state));
    [freq, Z] = boundary20_case('C10');
    fit = fit_drt(freq, Z);
    check = fit.diagnostics.grid_check;
    verifyTrue(testCase, check.flagged);
    file = testCase.TestData.file;
    export_drt(file, fit, 'measurement');
    h = read_header(file);
    verifyEqual(testCase, {h.grid_check, h.grid_check_side, h.grid_extended, h.warnings}, ...
        {'flagged', 'fast', '0', 'DRTtools:GridSupport'});
    verifyEqual(testCase, str2double(h.grid_check_delta_R_inf_ohm), check.delta_R_inf, 'AbsTol', 0);
    verifyEqual(testCase, str2double(h.grid_check_rss_ratio), check.rss_ratio, 'AbsTol', 0);
    verifyEqual(testCase, str2double(h.fast_margin_decades), -log10(2*pi), 'AbsTol', 1e-12);
    verifyFalse(testCase, isfield(h, 'tau_extension') || isfield(h, 'first_grid_policy'));
    % 'Im Data' fits no R_inf; the fitted-EIS header has the same lines
    fit = fit_drt(freq, Z, struct('data_used', 'Im Data'));
    export_fit_eis(file, fit);
    h = read_header(file);
    if fit.diagnostics.grid_check.flagged
        verifyEqual(testCase, h.grid_check_delta_R_inf_ohm, 'not fitted');
    end
    verifyEqual(testCase, h.fast_margin_decades, sprintf('%.17g', fit.diagnostics.margins(1)));
end

function testGridSupportLinesOfAnExtendedFit(testCase)
    % extend_on_edge_peak refits C10 on the suggested grid: the first grid,
    % the reason and lambda_reselected = 0 are written, and the file is
    % self-consistent (grid, R_inf, rows). A policy with tau_extension
    % writes it.
    [freq, Z] = boundary20_case('C10');
    fit = fit_drt(freq, Z, struct('extend_on_edge_peak', true));
    verifyTrue(testCase, fit.grid_extended);
    file = testCase.TestData.file;
    export_drt(file, fit, 'fine');
    h = read_header(file);
    first = fit.grid_extension.first_grid;
    verifyEqual(testCase, {h.grid_extended, h.first_grid_policy, h.grid_extension_reason, ...
        h.lambda_reselected, h.tau_grid_policy}, {'1', 'reciprocal_frequency', ...
        'grid_check', '0', 'custom_range'});
    verifyEqual(testCase, str2double({h.first_grid_tau_min_s, h.first_grid_tau_max_s, ...
        h.first_grid_N_tau}), [first.tau_min_s, first.tau_max_s, first.N_taus], 'AbsTol', 0);
    verifyEqual(testCase, str2double({h.tau_min_s, h.tau_max_s, h.N_tau}), ...
        [min(fit.tau_basis), max(fit.tau_basis), numel(fit.tau_basis)], 'AbsTol', 0);
    verifyGreaterThan(testCase, str2double(h.fast_margin_decades), 0);
    verifyEqual(testCase, str2double(h.extrapolated_area_fast_ohm), ...
        fit.diagnostics.extrapolated_area(1), 'AbsTol', 0);
    verifyEqual(testCase, str2double(h.lambda), fit.lambda, 'AbsTol', 0);
    text = fileread(file);
    verifySubstring(testCase, text, sprintf('R_inf_ohm, %.17g \n', fit.R_inf));
    blocks = numeric_blocks(file);
    verifyEqual(testCase, blocks{end}, [fit.tau_fine(:), fit.gamma_fine(:)], 'AbsTol', 0);

    fit = fit_drt(freq, Z, struct('lambda', 1e-5, 'tau_grid', struct('mode', ...
        'reciprocal_frequency', 'tau_extension', [1.5, 1])));
    export_drt(file, fit, 'fine');
    h = read_header(file);
    verifyEqual(testCase, h.tau_extension, '1.5, 1');
    verifyEqual(testCase, h.grid_extended, '0');
end

function testGridSupportLinesOfASelection(testCase)
    % A selection that extends the grid (extend_on_edge_peak in fit_opts)
    % writes the extension of the selection and lambda_reselected = 1; one
    % on the legacy grid lists SelectionGridSupport among the warnings.
    state = warning;
    testCase.addTeardown(@() warning(state));
    warning('off', 'DRTtools:SelectionGridSupport');
    warning('off', 'DRTtools:GridSupport');
    warning('off', 'DRTtools:SelectionAtGridBoundary');
    [freq, Z] = boundary20_case('C10');
    opts = struct('penalty_orders', [1, 2]);
    sel = select_lambda_cv(freq, Z, struct('extend_on_edge_peak', true), opts);
    verifyTrue(testCase, sel.grid_extended);
    fit = fit_drt(freq, Z, sel.fit_options);
    file = testCase.TestData.file;
    export_drt(file, fit, 'fine', struct('selection', sel));
    h = read_header(file);
    first = sel.grid_extension.first_grid;
    verifyEqual(testCase, {h.grid_extended, h.first_grid_policy, h.grid_extension_reason, ...
        h.lambda_reselected}, {'1', first.policy, sel.grid_extension.reason, '1'});
    verifyEqual(testCase, str2double(h.first_grid_tau_min_s), first.tau_min_s, 'AbsTol', 0);
    verifyFalse(testCase, contains(h.warnings, 'SelectionGridSupport'));
    % the selection keys keep their place before sigma_noise
    [~, keys] = read_header(file);
    verifyEqual(testCase, find(strcmp(keys, 'sigma_noise')), find(strcmp(keys, 'folds')) + 1);

    sel = select_lambda_cv(freq, Z, [], opts);
    fit = fit_drt(freq, Z, sel.fit_options);
    export_fit_eis(file, fit, struct('selection', sel));
    h = read_header(file);
    verifyEqual(testCase, h.grid_extended, '0');
    expected = {'DRTtools:SelectionGridSupport'};
    if sel.boundary
        expected{end + 1} = 'DRTtools:SelectionAtGridBoundary';
    end
    if fit.diagnostics.grid_check.flagged
        expected{end + 1} = 'DRTtools:GridSupport';
    end
    verifyEqual(testCase, h.warnings, strjoin(expected, ', '));
end

function testBhtResultExports(testCase)
    % A fit_bht result exports with the grid lines it has: no extrapolated
    % areas. fit_bht checks its grid (a fit_drt proxy), so the verdict is
    % that of its diagnostics.grid_check; without the check it is 'not run'.
    % This BHT is on the stored extended grid of the goldens, which reaches
    % past the data: the check adds no node and needs no refit, which the
    % header says ('not needed').
    bht = testCase.TestData.bht;
    file = testCase.TestData.file;
    export_drt(file, bht, 'fine');
    h = read_header(file);
    verifyFalse(testCase, bht.diagnostics.grid_check.needed);
    verifyEqual(testCase, {h.grid_check, h.grid_extended, h.pinned_peaks}, ...
        {'not needed', '0', sprintf('%d', numel(bht.diagnostics.pinned_side))});
    verifyEqual(testCase, str2double(h.fast_margin_decades), bht.diagnostics.margins(1), 'AbsTol', 0);
    verifyFalse(testCase, isfield(h, 'extrapolated_area_fast_ohm'));
    export_fit_eis(file, bht);
    verifyTrue(testCase, isfield(read_header(file), 'warnings'));
    bht.diagnostics.grid_check = [];
    export_drt(file, bht, 'fine');
    verifyEqual(testCase, read_header(file).grid_check, 'not run');
end

function testBhtGridCheckLines(testCase)
    % C10: the BHT DRTs have no peak at the grid end, but the grid check of
    % the BHT is flagged on the fast side; the extension records its reason.
    [freq, Z] = boundary20_case('C10');
    o = struct('max_attempts', 2, 'num_mc_samples', 100);
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture(strcat( ...
        'DRTtools:', {'GridSupport', 'BHTHyperparameterBoundary', 'BHTNotConverged'})));
    bht = fit_bht(freq, Z, o);
    file = testCase.TestData.file;
    export_drt(file, bht, 'fine');
    h = read_header(file);
    verifyEqual(testCase, {h.grid_check, h.grid_check_side, h.pinned_peaks, h.warnings}, ...
        {'flagged', 'fast', '0', 'DRTtools:GridSupport'});
    verifyEqual(testCase, str2double(h.grid_check_rss_ratio), ...
        bht.diagnostics.grid_check.rss_ratio, 'RelTol', 1e-6);
    % the BHT has no lambda to reselect
    o.extend_on_edge_peak = true;
    export_drt(file, fit_bht(freq, Z, o), 'fine');
    h = read_header(file);
    verifyEqual(testCase, {h.grid_extended, h.grid_extension_reason, h.lambda_reselected}, ...
        {'1', 'grid_check', 'not applicable (BHT hyperparameters)'});
end

% ------------------------------------------------------- writing, errors

function testGridCheckNotNeededOnAGridPastTheData(testCase)
    % A fit on nodes that reach well past the data: the check adds no node
    % and refits nothing, and the header says 'not needed', not 'ok'.
    [freq, Z] = make_zarc_data(5);
    fit = fit_drt(freq, Z, struct('tau_grid', logspace(log10(1/(2*pi*max(freq))) - 3, ...
        log10(1/(2*pi*min(freq))) + 3, 81)));
    verifyFalse(testCase, fit.diagnostics.grid_check.needed);
    file = testCase.TestData.file;
    export_drt(file, fit, 'fine');
    h = read_header(file);
    verifyEqual(testCase, h.grid_check, 'not needed');
    verifyFalse(testCase, isfield(h, 'grid_check_peaks_at_new_end'));
end

function testWarningsOfSamplingPeaksAndBht(testCase)
    % The warnings line lists the warnings of the posterior, the peak fit and
    % the BHT parts, derived from what they record: HMCReflectionLimit
    % (capped_transitions > 0), HMCNotConverged (rhat_max > 1.05),
    % LowEffectiveTailSupport (fewer than 10 effective draws per tail),
    % PeakFitNotConverged (an exit flag <= 0), NoPositivePeakResidual (fewer
    % peaks than requested), BHTNotConverged, BHTHyperparameterBoundary and
    % BHTInductiveDataWithoutL.
    state = warning;
    testCase.addTeardown(@() warning(state));
    warning('off', 'DRTtools:LowEffectiveTailSupport');
    warning('off', 'DRTtools:OpenLowFrequencyTail');
    file = testCase.TestData.file;
    [freq, Z] = make_zarc_data(4);
    fit = fit_drt(freq, Z, struct('lambda', 1, 'tau_grid', logspace(-6, 2, 17)));
    post = sample_drt_posterior(fit, struct('total_draws', 4000));
    post.capped_transitions = 0;
    post.rhat_max = 1.001;
    post.ess_min = 1e5;
    export_drt(file, fit, 'fine', struct('posterior', post));
    base = read_header(file).warnings;
    verifyFalse(testCase, contains(base, {'HMC', 'LowEffective'}));
    post.capped_transitions = 3;
    post.rhat_max = 1.2;
    post.ess_min = 100;   % 0.5 effective draws per 0.5 % tail
    export_drt(file, fit, 'fine', struct('posterior', post));
    verifyEqual(testCase, read_header(file).warnings, warning_list(base, {}, ...
        {'HMCReflectionLimit', 'HMCNotConverged', 'LowEffectiveTailSupport'}));

    p = [1.25, 2.5; -3.0, 0.125; 0.2, 0.35];
    report = struct('peak_count', 2, 'exitflags', [1, 1]);
    export_drt(file, fit, 'fine', struct('peaks', p, 'peak_report', report));
    verifyEqual(testCase, read_header(file).warnings, base);
    report = struct('peak_count', 3, 'exitflags', [0, 1]);
    export_drt(file, fit, 'fine', struct('peaks', p, 'peak_report', report));
    verifyEqual(testCase, read_header(file).warnings, warning_list(base, {}, ...
        {'PeakFitNotConverged', 'NoPositivePeakResidual'}));
    verifyError(testCase, @() export_drt(file, fit, 'fine', struct('peak_report', report)), ...
        'DRTtools:InvalidExportOptions');
    verifyError(testCase, @() export_drt(file, fit, 'fine', struct('peaks', p, ...
        'peak_report', struct('peak_count', 2))), 'DRTtools:InvalidExportOptions');
    % the report of fit_gaussian_peaks
    [~, ~, report] = fit_gaussian_peaks(fit.tau_fine, fit.gamma_fine, 2, struct('freq', fit.freq));
    verifyEqual(testCase, report.peak_count, 2);
    verifyNumElements(testCase, report.exitflags, 2);

    % the BHT parts, set to converged and inside the bounds first
    bht = testCase.TestData.bht;
    for part = {'out_dict_real', 'out_dict_imag'}
        bht.(part{1}).exitflag = 1;
        bht.(part{1}).at_bound = false(3, 1);
        bht.(part{1}).sigma_lambda_at_limit = false;
    end
    export_drt(file, bht, 'fine');
    plain = read_header(file).warnings;
    verifyFalse(testCase, contains(plain, {'BHTNotConverged', 'BHTHyperparameterBoundary'}));
    bht.out_dict_imag.exitflag = 0;
    bht.out_dict_real.at_bound = [true; false; false];
    export_drt(file, bht, 'fine');
    plain_bht = setdiff(split_warnings(plain), 'DRTtools:BHTInductiveDataWithoutL', 'stable');
    verifyEqual(testCase, read_header(file).warnings, strjoin([strcat('DRTtools:', ...
        {'BHTHyperparameterBoundary', 'BHTNotConverged'}), ...
        intersect(split_warnings(plain), {'DRTtools:BHTInductiveDataWithoutL'}), plain_bht], ', '));
    % sigma_lambda at the limit of the search is not at a bound
    bht.out_dict_imag.exitflag = 1;
    bht.out_dict_real.at_bound = [false; false; true];
    bht.out_dict_real.sigma_lambda_at_limit = true;
    export_drt(file, bht, 'fine');
    verifyEqual(testCase, read_header(file).warnings, plain);
    % a BHT without L on an inductive tail
    [f, Z] = make_zarc_data(4);
    Z = Z + 1i*2*pi*f*2e-5;   % L = 20 uH: the highest frequencies are inductive
    bht.freq = f;
    bht.Z = Z;
    bht.inductance = false;
    bht.out_dict_real.sigma_lambda_at_limit = false;
    bht.out_dict_real.at_bound = false(3, 1);
    bht.out_dict_imag.theta(1) = 1e-6;
    export_drt(file, bht, 'fine');
    verifySubstring(testCase, read_header(file).warnings, 'DRTtools:BHTInductiveDataWithoutL');
    bht.inductance = true;
    export_drt(file, bht, 'fine');
    verifyFalse(testCase, contains(read_header(file).warnings, 'BHTInductiveDataWithoutL'));
end

function testSamplerKeysOfAPosteriorHeader(testCase)
    % The header of a Bayesian export records the sampler: sampler,
    % proposal_acceptance_rate ('not applicable (HMC)' for HMC),
    % acceptance_rate and capped_transitions, after the other posterior keys
    % and before warnings. read_eis_file refuses the file as a DRT.
    state = warning;
    testCase.addTeardown(@() warning(state));
    warning('off', 'DRTtools:LowEffectiveTailSupport');
    warning('off', 'DRTtools:OpenLowFrequencyTail');
    file = testCase.TestData.file;
    [freq, Z] = make_zarc_data(4);
    fit = fit_drt(freq, Z, struct('lambda', 1, 'tau_grid', logspace(-6, 2, 17)));
    export_drt(file, fit, 'fine');
    [~, plain] = read_header(file);
    old = [plain(1:end-1), {'seed', 'total_draws', 'burn_in', 'interval_probability', ...
        'ess_min', 'chains', 'max_reflections', 'rhat_max'}];
    new = {'sampler', 'proposal_acceptance_rate', 'acceptance_rate', 'capped_transitions'};
    for sampler = {'hmc', 'rejection'}
        post = sample_drt_posterior(fit, struct('total_draws', 4000, 'seed', 3, ...
            'sampler', sampler{1}));
        verifyEqual(testCase, post.sampler, sampler{1});
        export_drt(file, fit, 'fine', struct('posterior', post));
        [h, keys] = read_header(file);
        verifyEqual(testCase, keys, [old, new, {'warnings'}], sampler{1});
        verifyEqual(testCase, h.sampler, sampler{1});
        verifyEqual(testCase, str2double(h.acceptance_rate), post.acceptance_rate, 'AbsTol', 0);
        verifyEqual(testCase, str2double(h.capped_transitions), post.capped_transitions);
        if strcmp(sampler{1}, 'hmc')
            verifyTrue(testCase, isnan(post.proposal_acceptance_rate));
            verifyEqual(testCase, h.proposal_acceptance_rate, 'not applicable (HMC)');
        else
            verifyEqual(testCase, post.capped_transitions, 0);
            verifyEqual(testCase, str2double(h.proposal_acceptance_rate), ...
                post.proposal_acceptance_rate, 'AbsTol', 0);
        end
        verifyError(testCase, @() read_eis_file(file), 'DRTtools:NotASpectrum', sampler{1});
    end
    % a posterior struct without these fields writes none of them
    post = rmfield(post, new);
    export_drt(file, fit, 'fine', struct('posterior', post));
    [~, keys] = read_header(file);
    verifyEqual(testCase, keys, [old, {'warnings'}]);
end

function text = warning_list(base, before, after)
% The warnings line BASE with the DRTtools warnings BEFORE put in front of
% it and AFTER appended ('none' when there is none).
    ids = [strcat('DRTtools:', before), split_warnings(base), strcat('DRTtools:', after)];
    text = strjoin(ids, ', ');
    if isempty(ids)
        text = 'none';
    end
end

function ids = split_warnings(text)
% The identifiers of a warnings line, {} for 'none'.
    ids = {};
    if ~strcmp(text, 'none')
        ids = strsplit(text, ', ');
    end
end

function testAtomicReplaceKeepsTargetOnFailure(testCase)
    file = testCase.TestData.file;
    fid = fopen(file, 'w');
    fprintf(fid, 'previous contents\n');
    fclose(fid);
    bad = testCase.TestData.bht;
    bad.gamma_coefficients_im = [1; 2];   % fails while the body is written
    verifyError(testCase, @() export_drt(file, bad, 'fine'), 'DRTtools:InvalidDRTCoefficients');
    verifyEqual(testCase, fileread(file), sprintf('previous contents\n'));
    verifyEqual(testCase, {dir(testCase.TestData.folder).name}, {'.', '..', 'export.csv'});

    export_drt(file, testCase.TestData.fit, 'fine');
    verifyTrue(testCase, startsWith(fileread(file), '# software_version: '));
    verifyEqual(testCase, numel(dir(testCase.TestData.folder)), 3);
end

function testWriteProtectedTargetIsNotReplaced(testCase)
    % A read-only target is not replaced (movefile with the force flag
    % would replace it). Windows has the read-only attribute besides the
    % write permission; both protect.
    file = testCase.TestData.file;
    writelines("keep me", file);
    kept = fileread(file);
    exports = {@() export_drt(file, testCase.TestData.fit, 'fine'), ...
        @() export_fit_eis(file, testCase.TestData.fit)};
    protections = {'Writable', false};
    if ispc
        protections(end+1, :) = {'ReadOnly', true};
    end
    for p = 1:size(protections, 1)
        [name, value] = protections{p, :};
        setPermissions(filePermissions(file), name, value);
        testCase.addTeardown(@() setPermissions(filePermissions(file), name, ~value));
        for k = 1:2
            err = caught(exports{k});
            verifyEqual(testCase, err.identifier, 'DRTtools:ExportFailed');
            verifySubstring(testCase, err.message, 'write-protected');
            verifyEqual(testCase, fileread(file), kept);
            verifyEqual(testCase, {dir(testCase.TestData.folder).name}, ...
                {'.', '..', 'export.csv'});
        end
        setPermissions(filePermissions(file), name, ~value);
    end
end

function testFolderTargetIsRefused(testCase)
    % A folder as target is refused and no temporary file is left in it.
    folder = fullfile(testCase.TestData.folder, 'a_folder');
    mkdir(folder);
    verifyError(testCase, @() export_drt(folder, testCase.TestData.fit, 'fine'), ...
        'DRTtools:ExportFailed');
    verifyError(testCase, @() export_fit_eis(folder, testCase.TestData.fit), ...
        'DRTtools:ExportFailed');
    verifyEqual(testCase, {dir(folder).name}, {'.', '..'});
    verifyTrue(testCase, isfolder(folder));
end

function testFileNameMustBeText(testCase)
    % A file name that is not one text, e.g. export_drt(123, ...), is
    % refused and no file (such as char(123) = '{') is written.
    here = cd(testCase.TestData.folder);
    testCase.addTeardown(@() cd(here));
    fit = testCase.TestData.fit;
    for name = {123, '', "", string(missing), ["a.csv", "b.csv"], {'a.csv'}, ['a'; 'b']}
        verifyError(testCase, @() export_drt(name{1}, fit, 'fine'), 'DRTtools:ExportFailed');
        verifyError(testCase, @() export_fit_eis(name{1}, fit), 'DRTtools:ExportFailed');
    end
    verifyEqual(testCase, {dir(testCase.TestData.folder).name}, {'.', '..'});
end

function testIncompleteOptionStructsAreRefused(testCase)
    % An option struct with missing fields is refused with a message that
    % names the struct and the fields. An existing file is not touched.
    fit = testCase.TestData.fit;
    file = testCase.TestData.file;
    writelines("keep me", file);
    kept = fileread(file);
    cases = {
        @() export_drt(file, fit, 'fine', struct('import_info', struct('source', 'x'))), ...
            {'import_info', 'frequency_unit', 'imaginary_convention', 'removed_rows'}
        @() export_drt(file, fit, 'fine', struct('posterior', struct('tau_fine', 1))), ...
            {'posterior', 'seed', 'ess_min', 'gamma_mean_fine'}
        @() export_drt(file, fit, 'measurement', struct('posterior', struct('seed', 0))), ...
            {'posterior', 'total_draws', 'gamma_lower_measurement'}
        @() export_drt(file, fit, 'fine', struct('selection', struct('rule', 'x', ...
            'rule_applied', 'y'))), {'selection', 'rho', 'scores', 'folds', 'fallback'}
        @() export_drt(file, fit, 'fine', struct('import_info', 'x.csv')), {'import_info'}
        @() export_fit_eis(file, fit, struct('import_info', struct('source', 'x'))), ...
            {'export_fit_eis', 'import_info', 'frequency_unit'}
        @() export_fit_eis(file, testCase.TestData.bht, struct('selection', struct())), ...
            {'selection', 'rule'}};
    for k = 1:size(cases, 1)
        err = caught(cases{k, 1});
        verifyEqual(testCase, err.identifier, 'DRTtools:InvalidExportOptions');
        for word = cases{k, 2}
            verifySubstring(testCase, err.message, word{1});
        end
    end
    verifyEqual(testCase, fileread(file), kept);
    verifyEqual(testCase, {dir(testCase.TestData.folder).name}, {'.', '..', 'export.csv'});
end

function testExtraOptionFieldsChangeNothing(testCase)
    % Complete structs with fields of the user's own export the same bytes.
    fit = testCase.TestData.fit;
    file = testCase.TestData.file;
    info = struct('source', 'cell.txt', 'frequency_unit', 'Hz', ...
        'imaginary_convention', 'Z_double_prime', 'removed_rows', []);
    sel = struct('rule', 'minimum_mean', 'rho', 0.1, 'scores', zeros(5, 3), ...
        'folds', 'interleaved');
    export_drt(file, fit, 'fine', struct('import_info', info, 'selection', sel));
    plain = drop_created(fileread(file));
    info.operator = 'me';
    sel.note = 'mine';
    export_drt(file, fit, 'fine', struct('import_info', info, 'selection', sel));
    verifyEqual(testCase, drop_created(fileread(file)), plain);
    export_fit_eis(file, fit, struct('import_info', info, 'selection', sel));
    verifyTrue(testCase, contains(fileread(file), '# source_file: cell.txt'));
end

function testMissingFolderFails(testCase)
    fit = testCase.TestData.fit;
    missing = fullfile(testCase.TestData.folder, 'missing', 'x.csv');
    err = caught(@() export_drt(missing, fit, 'fine'));
    verifyEqual(testCase, err.identifier, 'DRTtools:ExportFailed');
    verifySubstring(testCase, err.message, 'Cannot write in folder');
    verifyFalse(testCase, isfolder(fileparts(missing)));
end


function testWindowsHeldTargetIsPreserved(testCase)
    fit = testCase.TestData.fit;
    % A file locked by another program (as Excel does) is not replaced.
    assumeTrue(testCase, ispc);   % .NET locks the file
    file = testCase.TestData.file;
    writelines("keep me", file);
    kept = fileread(file);
    held = System.IO.File.Open(file, System.IO.FileMode.Open, ...
        System.IO.FileAccess.ReadWrite, System.IO.FileShare.None);
    testCase.addTeardown(@() held.Close());
    err = caught(@() export_drt(file, fit, 'fine'));
    verifyEqual(testCase, err.identifier, 'DRTtools:ExportFailed');
    held.Close();
    verifySubstring(testCase, err.message, 'Cannot replace');
    verifyEqual(testCase, fileread(file), kept);
    verifyEqual(testCase, {dir(testCase.TestData.folder).name}, {'.', '..', 'export.csv'});
end

function testInvalidInputs(testCase)
    fit = testCase.TestData.fit;
    file = testCase.TestData.file;
    verifyError(testCase, @() export_drt(file, fit, 'coarse'), 'DRTtools:InvalidExportMode');
    verifyError(testCase, @() export_drt(file, fit, 'fine', struct('drt_type', 7)), ...
        'DRTtools:InvalidDRTType');
    verifyError(testCase, @() export_drt(file, fit, 'fine', struct('type', 1)), ...
        'DRTtools:UnknownOption');
    verifyError(testCase, @() export_drt(file, testCase.TestData.bht, 'fine', ...
        struct('peaks', [1; 0; 1])), 'DRTtools:InvalidExportResult');
    verifyError(testCase, @() export_drt(file, struct('a', 1), 'fine'), ...
        'DRTtools:InvalidExportResult');
    verifyError(testCase, @() export_drt(file, fit, 'fine', struct('peaks', [1 2; 0 1])), ...
        'DRTtools:InvalidExportResult');
    verifyError(testCase, @() export_fit_eis(file, 1), 'DRTtools:InvalidExportResult');
    verifyError(testCase, @() export_fit_eis(file, fit, struct('drt_type', 1)), ...
        'DRTtools:UnknownOption');
    verifyFalse(testCase, isfile(file));
end

% ---------------------------------------------------------------- helpers

function blocks = numeric_blocks(file)
% Consecutive all-numeric CSV rows with equal column counts form one block
% (the parser that made the export goldens).
    number = '^\s*[-+]?((\d+\.?\d*|\.\d+)([eE][-+]?\d+)?|NaN|Inf)\s*$';
    blocks = {};
    current = [];
    for line = [splitlines(string(fileread(file))); ""].'
        tokens = split(line, ',');
        isRow = strlength(strtrim(line)) > 0 && ...
            all(~cellfun(@isempty, regexp(cellstr(tokens), number, 'once')));
        if ~isempty(current) && ~(isRow && numel(tokens) == size(current, 2))
            blocks{end+1} = current; %#ok<AGROW> block size unknown while parsing
            current = [];
        end
        if isRow
            current(end+1, :) = str2double(tokens).'; %#ok<AGROW> block size unknown while parsing
        end
    end
end

function err = caught(fn)
% The error that FN raises (verifyError with an output calls FN with one).
    err = MException('test:noError', 'No error was raised.');
    try
        fn();
    catch err
    end
end

function text = drop_created(text)
% The export without its time stamp.
    text = regexprep(text, '(?m)^# created: .*?\n', '');
end

function [header, keys] = read_header(file)
% The '# key: value' lines as a struct of text values, and the keys in
% their order in the file.
    tokens = regexp(fileread(file), '(?m)^# (\w+): (.*?)\r?$', 'tokens');
    keys = cellfun(@(t) t{1}, tokens, 'UniformOutput', false);
    header = struct();
    for k = 1:numel(tokens)
        header.(tokens{k}{1}) = tokens{k}{2};
    end
end
