function tests = test_bht_limit
%TEST_BHT_LIMIT Regression tests for the optional upper-limit fit in FIT_BHT.
    tests = functiontests(localfunctions);
end

function testNoiseFreeDoubleRcAtOriginalPrecision(testCase)
    % Synthetic data from the 2026-12-10 DRTtools MATLAB audit, F07.
    % Keep the original decimal representation. Recomputing this circuit
    % in MATLAB changes the last bits and can mask the failed derivative.
    file = fullfile(fileparts(mfilename('fullpath')), 'fixtures', 'bht_asr_signed.csv');
    [f, z] = read_eis_file(file);
    exact = 0.3 + 1./(1 + 2i*pi*f*0.05) + 0.4./(1 + 2i*pi*f*2);
    testCase.assertEqual(z, exact, 'AbsTol', 2e-15);
    b = fit_bht(f, z, struct('num_mc_samples', 500));
    testCase.verifyLessThan(norm(b.mu_Z_re + 1i*b.mu_Z_im - z)/norm(z), 0.01);
    scores = cell2mat(struct2cell(b.out_scores));
    testCase.verifyTrue(all(isfinite(scores) & scores >= 0 & scores <= 1));
    for part = {b.out_dict_real, b.out_dict_imag}
        o = part{1};
        main = min(o.nmll_starts);
        testCase.verifyTrue(isfinite(main) && isfinite(o.nmll));
        testCase.verifyLessThanOrEqual(o.nmll, main + 1e-9*max(1, abs(main)));
        testCase.verifyEqual(o.sigma_lambda_at_limit, ...
            strcmp(o.sigma_lambda_limit_status, 'at_limit'));
    end
end

function testRetryComparesEveryStartAndResolvesTie(testCase)
    % Main result starts the limit fit at x(2) = 0.5. Only that point
    % fails. Of the two retries, the second is within the tie tolerance.
    stand_in(testCase, { ...
        'if numel(x) == 3, x(2) = 0.5;', ...
        'elseif x(2) == 0.5, error(''optim:fminusub:DerivUndefAtX0'', ''Derivative'');', ...
        'elseif x(2) == 0, value = -99;', ...
        'else, value = -100 + 5e-8; end'});
    b = short_fit();
    testCase.verifyEqual(b.out_dict_real.sigma_lambda_limit_status, 'at_limit');
    testCase.verifyTrue(b.sigma_lambda_at_limit_re);
    testCase.verifyEqual(b.out_dict_real.nmll, -100 + 5e-8);
end

function testOutsideToleranceKeepsMainFit(testCase)
    stand_in(testCase, {'if numel(x) == 2, value = -100 + 2e-7; end'});
    b = short_fit();
    testCase.verifyEqual(b.out_dict_imag.sigma_lambda_limit_status, 'interior');
    testCase.verifyFalse(b.sigma_lambda_at_limit_im);
    testCase.verifyEqual(b.out_dict_imag.nmll, -100);
end

function testUnconvergedLimitKeepsMainFitAndWarns(testCase)
    % Even a lower NMLL from a failed limit run cannot replace the fit.
    stand_in(testCase, {'if numel(x) == 2, value = -110; flag = 0; end'});
    b = testCase.verifyWarning(@short_fit, 'DRTtools:BHTLimitUndetermined');
    testCase.verifyEqual(b.out_dict_imag.sigma_lambda_limit_status, 'undetermined');
    testCase.verifyFalse(b.sigma_lambda_at_limit_im);
    testCase.verifyEqual(b.out_dict_imag.nmll, -100);
    testCase.verifyEqual(b.out_dict_imag.nmll_limit, Inf);
end

function testBetterLimitCannotHideUnconvergedMainFit(testCase)
    % The restricted two-variable fit would converge with a lower NMLL.
    % It cannot establish a plateau for an unconverged main search.
    stand_in(testCase, {'if numel(x) == 3, flag = -3; else, value = -110; end'});
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
        'DRTtools:BHTLimitUndetermined'));
    b = testCase.verifyWarning(@short_fit, 'DRTtools:BHTNotConverged');
    for part = {b.out_dict_real, b.out_dict_imag}
        o = part{1};
        testCase.verifyEqual(o.exitflag, -3);
        testCase.verifyEqual(o.nmll, -100);
        testCase.verifyEqual(o.nmll_limit, Inf);
        testCase.verifyEqual(o.sigma_lambda_limit_status, 'undetermined');
        testCase.verifyFalse(o.at_bound(3));
    end
    testCase.verifyFalse(b.sigma_lambda_at_limit_re || b.sigma_lambda_at_limit_im);
end

function testUnconvergedWinnerCannotEstablishInteriorEither(testCase)
    % The second main start converges, but its NMLL is worse.
    stand_in(testCase, { ...
        'if numel(x) == 2, value = -90;', ...
        'elseif x(2) == 0, flag = 0; else, value = -99; end'});
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
        'DRTtools:BHTNotConverged'));
    b = testCase.verifyWarning(@short_fit, 'DRTtools:BHTLimitUndetermined');
    testCase.verifyEqual(b.out_dict_real.nmll_starts, [-100; -99]);
    testCase.verifyEqual(b.out_dict_real.exitflag, 0);
    testCase.verifyEqual(b.out_dict_real.sigma_lambda_limit_status, 'undetermined');
end

function testLimitNotesSurviveLaterWarning(testCase)
    % Dispatch the note callbacks directly, without opening a figure.
    [message, id] = lastwarn;
    testCase.addTeardown(@() lastwarn(message, id));
    part = struct('exitflag', 1, 'at_bound', false(3, 1), 'sigma_lambda_at_limit', false);
    b = struct('diagnostics', struct('pinned_side', []), 'grid_extended', false, ...
        'out_dict_real', part, 'out_dict_imag', part);
    testCase.verifyEmpty(DRTtools('bht_notes', b));  % older result without a status
    b.out_dict_real.sigma_lambda_limit_status = 'undetermined';
    b.out_dict_imag.sigma_lambda_limit_status = 'undetermined';
    lastwarn('Grid support warning.', 'DRTtools:GridSupport');
    testCase.verifyEqual(DRTtools('bht_notes', b), ...
        {'real sigma_lambda upper limit undetermined', ...
         'imaginary sigma_lambda upper limit undetermined'});
    lastwarn('Limit warning.', 'DRTtools:BHTLimitUndetermined');
    testCase.verifyEmpty(DRTtools('warning_note'));
    testCase.verifyTrue(any(strcmp(DRTtools('run_warning_ids'), 'DRTtools:BHTLimitUndetermined')));
end

function testBothExportsIdentifyAffectedPartAndWarnings(testCase)
    stand_in(testCase, {'if numel(x) == 2, value = -90; end'});
    b = short_fit();
    b.out_dict_imag.exitflag = 0;
    b.out_dict_imag.sigma_lambda_limit_status = 'undetermined';
    folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture).Folder;
    drt = fullfile(folder, 'drt.csv');
    eis = fullfile(folder, 'eis.csv');
    export_drt(drt, b, 'measurement');
    export_fit_eis(eis, b);
    for file = {drt, eis}
        text = fileread(file{1});
        testCase.verifySubstring(text, '# sigma_lambda_limit_status_re: interior');
        testCase.verifySubstring(text, '# sigma_lambda_limit_status_im: undetermined');
        testCase.verifySubstring(text, ...
            '# warnings: DRTtools:BHTLimitUndetermined, DRTtools:BHTNotConverged');
    end
end

function testNoValidMainStartStillFails(testCase)
    stand_in(testCase, {'error(''optim:fminusub:DerivUndefAtX0'', ''Derivative'');'});
    testCase.verifyError(@short_fit, 'DRTtools:BHTFitFailed');
end

function testCancellationDuringLimitPropagates(testCase)
    stand_in(testCase, { ...
        'if numel(x) == 2, error(''DRTtools:OperationCancelled'', ''Cancel''); end'});
    testCase.verifyError(@short_fit, 'DRTtools:OperationCancelled');
end

function b = short_fit()
    f = logspace(4, -2, 21).';
    z = 0.3 + 1./(1 + 2i*pi*f*0.05) + 0.4./(1 + 2i*pi*f*2);
    b = fit_bht(f, z, struct('max_attempts', 2, 'grid_check', false, 'num_mc_samples', 100));
end

function stand_in(testCase, body)
% Force solver outcomes independently of platform, BLAS and MATLAB release.
% As in test_grid_check, only the current test sees the temporary function.
    folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture).Folder;
    fid = fopen(fullfile(folder, 'fminunc.m'), 'w');
    testCase.assertGreaterThan(fid, 0);
    closeFile = onCleanup(@() fclose(fid));
    fprintf(fid, '%s\n', 'function [x, value, flag] = fminunc(~, x, ~)', ...
        'value = -100; flag = 1;', body{:}, 'end');
    clear closeFile
    testCase.applyFixture(matlab.unittest.fixtures.PathFixture(folder));
end
