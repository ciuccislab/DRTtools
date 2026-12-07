function tests = test_grid_check
%TEST_GRID_CHECK check_tau_grid and the grid_check option of fit_drt.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.samples = dir(fullfile(root, 'import file samples', 'csv files', '*.csv'));
end

function quiet(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
        'DRTtools:GridEdgePeak', 'DRTtools:GridSupport', 'DRTtools:OpenLowFrequencyTail', ...
        'DRTtools:FitNotIdentifiable', 'DRTtools:NoiseScaleUndefined'}));
end

function flagged = flagged_of(id, options)
    check = check_of(id, options);
    flagged = check.flagged;
end

function [check, fit] = check_of(id, options)
% The grid check of the default fit of a Boundary-20 case, with OPTIONS.
    if nargin < 2
        options = struct();
    end
    [freq, Z] = boundary20_case(id);
    fit = fit_drt(freq, Z, options);
    check = fit.diagnostics.grid_check;
end

%% Acceptance on the Boundary-20 spectra and the shipped samples

function testFlagsTheFastGapOnTheDefaultGrid(testCase)
    quiet(testCase);
    for lambda = [1e-3, 1e-5]
        for id = {'C05', 'C06', 'C07', 'C08', 'C09', 'C10', 'C12', 'C13', 'C15', ...
                'C16', 'C17', 'C19'}
            check = check_of(id{1}, struct('lambda', lambda));
            label = sprintf('%s lambda %g', id{1}, lambda);
            testCase.verifyTrue(check.flagged, label);
            testCase.verifyEqual(check.sides, -1, label);
            testCase.verifyTrue(any(strcmp(check.reasons, 'residual')), label);
        end
    end
end

function testOpenTailIsNotCheckedOnTheSlowSide(testCase)
    % C20 (process slower than the band): -Z'' still rises at f_min, the fit
    % reports an open tail and DRTtools:OpenLowFrequencyTail covers that end.
    % The default check leaves the slow side alone; an explicit extension
    % still shows what nodes past the data would take up.
    quiet(testCase);
    for lambda = [1e-3, 1e-5]
        [check, fit] = check_of('C20', struct('lambda', lambda));
        testCase.verifyTrue(fit.diagnostics.open_tail);
        testCase.verifyEqual(check.tau_extension, [1 + log10(2*pi), 0], 'AbsTol', 1e-12);
        testCase.verifyEqual(check.extension_nodes(2), 0);
        testCase.verifyFalse(check.flagged);
        % the pinned peak at the slow end still sets the suggested grid (2.1.3)
        testCase.verifyTrue(any(fit.diagnostics.pinned_side > 0));
        testCase.verifyNotEmpty(fit.diagnostics.suggested_grid);
        explicit = check_tau_grid(fit, struct('tau_extension', [0, 1]));
        testCase.verifyTrue(explicit.flagged);
        testCase.verifyEqual(explicit.sides, 1);
        testCase.verifyGreaterThan(explicit.area_beyond(2), 1);
    end
    % the shipped LIB spectra end in a diffusion tail: not flagged on the
    % slow side with inductance, on tau = 1/(2*pi*f) or with a 2nd-order
    % penalty, where a slow extension would move about half of the
    % polarization resistance past the measured window
    samples = testCase.TestData.samples;
    lib = samples(contains({samples.name}, 'LIB'));
    testCase.assertNumElements(lib, 3);
    options = {struct('inductance', true), struct('tau_grid', 'characteristic_time'), ...
        struct('penalty_type', '2nd-order L2'), struct('lambda', 1e-2)};
    for k = 1:numel(lib)
        [freq, Z] = read_eis_file(fullfile(lib(k).folder, lib(k).name));
        for o = 1:numel(options)
            fit = fit_drt(freq, Z, options{o});
            label = sprintf('%s, option set %d', lib(k).name, o);
            testCase.verifyTrue(fit.diagnostics.open_tail, label);
            testCase.verifyEqual(fit.diagnostics.grid_check.tau_extension(2), 0, label);
            testCase.verifyFalse(any(fit.diagnostics.grid_check.sides > 0), label);
        end
    end
end

function testClosedArcOnAShortGridIsFlaggedOnTheSlowSide(testCase)
    % The slow side is still checked when the arc is closed: C01 on a grid
    % that ends one decade before its relaxation time.
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
        'DRTtools:GridEdgePeak', 'DRTtools:RinfTradeOff'}));
    [freq, Z, cs] = boundary20_case('C01');
    policy = struct('mode', 'custom_range', 'tau_min_s', 1e-7, ...
        'tau_max_s', cs.tau(cs.target)/10, 'points_per_decade', 20);
    fit = testCase.verifyWarning(@() fit_drt(freq, Z, struct('tau_grid', policy)), ...
        'DRTtools:GridSupport');
    testCase.verifySubstring(lastwarn, 'slow side');
    testCase.verifyFalse(fit.diagnostics.open_tail);
    testCase.verifyEqual(fit.diagnostics.grid_check.sides, 1);
end

function testControlsAreNotFlagged(testCase)
    quiet(testCase);
    for lambda = [1e-3, 1e-5]
        for id = {'C01', 'C02', 'C03', 'C18'}
            check = check_of(id{1}, struct('lambda', lambda));
            label = sprintf('%s lambda %g', id{1}, lambda);
            testCase.verifyTrue(check.needed, label);
            testCase.verifyFalse(check.flagged, label);
            testCase.verifyEmpty(check.sides, label);
            testCase.verifyEmpty(check.reasons, label);
            testCase.verifyEqual(check.rss_ratio, 1, 'AbsTol', 1e-4, label);
            testCase.verifyEqual(check.delta_R_inf, 0, 'AbsTol', 1e-4, label);
        end
    end
end

function testUndecidedCasesAsMeasured(testCase)
    % The rule is not tuned for these; the measured results are pinned.
    % C04 (tau on the first node): the extension lowers the residual at
    % lambda = 1e-3; at 1e-5 the refit trades residual for smoothness
    % (rss_ratio 3) and nothing fires. C11 (0.01 ohm beside 10 ohm) gains
    % 4 to 7 noise variances, below the threshold. C14 (C10 with noise
    % 0.02 ohm) is flagged.
    quiet(testCase);
    expected = {'C04', 1e-3, true; 'C04', 1e-5, false; 'C11', 1e-3, false; ...
        'C11', 1e-5, false; 'C14', 1e-3, true; 'C14', 1e-5, true};
    for k = 1:size(expected, 1)
        check = check_of(expected{k, 1}, struct('lambda', expected{k, 2}));
        testCase.verifyEqual(check.flagged, expected{k, 3}, ...
            sprintf('%s lambda %g', expected{k, 1:2}));
    end
    check = check_of('C11', struct('lambda', 1e-5));
    testCase.verifyGreaterThan(check.rss_drop_score, 4);
    testCase.verifyLessThan(check.rss_drop_score, 10);
end

function testShippedSamplesAreNotFlagged(testCase)
    samples = testCase.TestData.samples;
    testCase.assertNumElements(samples, 7);
    state = warning('error', 'DRTtools:GridSupport');
    restore = onCleanup(@() warning(state));
    others = matlab.unittest.fixtures.SuppressedWarningsFixture({'DRTtools:GridEdgePeak', ...
        'DRTtools:OpenLowFrequencyTail'});
    testCase.applyFixture(others);
    for k = 1:numel(samples)
        [freq, Z] = read_eis_file(fullfile(samples(k).folder, samples(k).name));
        fit = fit_drt(freq, Z);
        testCase.verifyTrue(fit.diagnostics.grid_check.needed, samples(k).name);
        testCase.verifyFalse(fit.diagnostics.grid_check.flagged, samples(k).name);
    end
end

%% fit_drt integration

function testWarningNamesSideAndChange(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
        'DRTtools:GridEdgePeak'));
    [freq, Z] = boundary20_case('C10');
    fit = testCase.verifyWarning(@() fit_drt(freq, Z), 'DRTtools:GridSupport');
    message = lastwarn;
    testCase.verifySubstring(message, 'fast side');
    testCase.verifySubstring(message, sprintf('%.4g to %.4g ohm', ...
        fit.diagnostics.grid_check.R_inf));
    testCase.verifySubstring(message, 'tau_extension');
    testCase.verifySubstring(message, 'suggested_grid');
    testCase.verifyEqual(numel(regexp(message, '\n')), 0);
    % C10 has no peak at the grid end: the edge-peak rule is unchanged.
    % The flagged check sets the suggested grid (fast side).
    testCase.verifyFalse(any(fit.diagnostics.pinned));
    testCase.verifyLessThan(fit.diagnostics.suggested_grid.tau_min_s, 1/(2*pi*max(freq)));
end

function testUnflaggedCheckLeavesTheFitOf213(testCase)
    % With the check on and not flagged, every field of the fit is that of
    % the fit without the check (as in 2.1.3); only diagnostics.grid_check
    % is added.
    for id = {'C01', 'C02'}
        [freq, Z] = boundary20_case(id{1});
        off = testCase.verifyWarningFree(@() fit_drt(freq, Z, struct('grid_check', false)));
        on = testCase.verifyWarningFree(@() fit_drt(freq, Z));
        testCase.verifyEmpty(off.diagnostics.grid_check);
        testCase.verifyFalse(on.diagnostics.grid_check.flagged);
        testCase.verifyEqual(fieldnames(on), fieldnames(off));
        testCase.verifyEqual(fieldnames(on.diagnostics), fieldnames(off.diagnostics));
        testCase.verifyEqual(rmfield(on.diagnostics, 'grid_check'), ...
            rmfield(off.diagnostics, 'grid_check'));
        testCase.verifyEqual(rmfield(on, {'diagnostics', 'created'}), ...
            rmfield(off, {'diagnostics', 'created'}));
    end
end

function testFlaggedCheckDoesNotChangeTheFit(testCase)
    quiet(testCase);
    [freq, Z] = boundary20_case('C10');
    off = fit_drt(freq, Z, struct('grid_check', false));
    on = fit_drt(freq, Z);
    testCase.verifyTrue(on.diagnostics.grid_check.flagged);
    testCase.verifyEqual(rmfield(on, {'diagnostics', 'created'}), ...
        rmfield(off, {'diagnostics', 'created'}));
end

function testGridCheckOption(testCase)
    [freq, Z] = boundary20_case('C01');
    for value = {true, 1, false, 0}
        fit = fit_drt(freq, Z, struct('grid_check', value{1}));
        testCase.verifyEqual(isempty(fit.diagnostics.grid_check), ~logical(value{1}));
    end
    for value = {2, 'yes', [], [true true], NaN, -1}
        testCase.verifyError(@() fit_drt(freq, Z, struct('grid_check', value{1})), ...
            'DRTtools:InvalidFitOptions');
    end
end

function testExtendOnEdgePeakChecksTheResult(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
        'DRTtools:GridEdgePeak'));
    % A pinned peak: the refit carries the check of its own grid, which
    % reaches one decade past the data on the fast side.
    [freq, Z] = boundary20_case('C05');
    fit = fit_drt(freq, Z, struct('extend_on_edge_peak', true));
    testCase.verifyTrue(fit.grid_extended);
    testCase.verifyTrue(isstruct(fit.diagnostics.grid_check));
    testCase.verifyEqual(fit.diagnostics.grid_check.tau_extension(1), 0);
    testCase.verifyGreaterThan(fit.diagnostics.grid_check.tau_extension(2), 0);
    testCase.verifyFalse(fit.diagnostics.grid_check.flagged);
    % No pinned peak (C10, a silent gap case). The flagged
    % check of the first fit leads to the refit, which checks its own grid;
    % without the check there is no refit.
    [freq, Z] = boundary20_case('C10');
    fit = fit_drt(freq, Z, struct('extend_on_edge_peak', true));
    testCase.verifyTrue(fit.grid_extended);
    testCase.verifyEqual(fit.grid_extension.reason, 'grid_check');
    testCase.verifyEqual(fit.diagnostics.grid_check.tau_extension(1), 0);
    off = fit_drt(freq, Z, struct('extend_on_edge_peak', true, 'grid_check', false));
    testCase.verifyFalse(off.grid_extended);
    testCase.verifyEmpty(off.diagnostics.grid_check);
    % Neither pinned nor flagged (C11): no refit, and the first fit is the
    % result with its check.
    [freq, Z] = boundary20_case('C11');
    fit = testCase.verifyWarningFree(@() fit_drt(freq, Z, struct('extend_on_edge_peak', true)));
    testCase.verifyFalse(fit.grid_extended);
    testCase.verifyTrue(fit.diagnostics.grid_check.needed);
    testCase.verifyFalse(fit.diagnostics.grid_check.flagged);
end

function testSelectionChecksTheBaseGrid(testCase)
    % The base fit of select_lambda_cv is checked; its
    % GridSupport is not raised, select_lambda_cv reports the flagged grid
    % once with DRTtools:SelectionGridSupport and keeps the check in
    % sel.grid_diagnostics. The final fit_drt checks its own grid.
    [freq, Z] = boundary20_case('C10');
    state = warning('error', 'DRTtools:GridSupport');
    restore = onCleanup(@() warning(state));
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
        'DRTtools:SelectionAtGridBoundary', 'DRTtools:SelectionFallback'}));
    sel = testCase.verifyWarning(@() select_lambda_cv(freq, Z, struct('grid_check', true), ...
        struct('rho_grid', [1e-2 1e-1])), 'DRTtools:SelectionGridSupport');
    testCase.verifyTrue(sel.fit_options.grid_check);
    testCase.verifyTrue(sel.grid_diagnostics.grid_check.flagged);
    testCase.verifyEqual(sel.grid_diagnostics.grid_check.sides, -1);
    % without the check only a pinned peak would be reported
    sel = testCase.verifyWarningFree(@() select_lambda_cv(freq, Z, ...
        struct('grid_check', false), struct('rho_grid', [1e-2 1e-1])));
    testCase.verifyEmpty(sel.grid_diagnostics.grid_check);
    testCase.verifyError(@() select_lambda_cv(freq, Z, struct('grid_check', 2)), ...
        'DRTtools:InvalidFitOptions');
end

%% check_tau_grid

function testDefaultExtension(testCase)
    quiet(testCase);
    [freq, Z] = boundary20_case('C01');
    fit = fit_drt(freq, Z, struct('grid_check', false));
    check = check_tau_grid(fit, struct('return_fit', true));
    % tau = 1/f ends 0.80 decade inside the window on the fast side and
    % 0.80 decade outside on the slow side.
    testCase.verifyEqual(check.tau_extension, [1 + log10(2*pi), 1], 'AbsTol', 1e-12);
    step = mean(diff(log(fit.tau_basis)));
    testCase.verifyEqual(check.extension_nodes, round(check.tau_extension*log(10)/step));
    testCase.verifyEqual(check.tau_basis(check.extension_nodes(1) + (1:numel(fit.tau_basis))), ...
        fit.tau_basis);
    testCase.verifyEqual(check.fit.tau_basis, check.tau_basis);
    testCase.verifyEqual(check.fit.epsilon, fit.epsilon);
    testCase.verifyEqual(check.fit.lambda, fit.lambda);
    testCase.verifyEqual(check.R_inf, [fit.R_inf, check.fit.R_inf]);
    testCase.verifyEqual(check.L, [NaN, NaN]);
    testCase.verifyEmpty(check.fit.diagnostics.grid_check);
    % tau = 1/(2*pi*f) ends on the window: one decade on each side
    fit = fit_drt(freq, Z, struct('tau_grid', 'characteristic_time', 'grid_check', false));
    check = check_tau_grid(fit);
    testCase.verifyEqual(check.tau_extension, [1, 1], 'AbsTol', 1e-12);
    testCase.verifyEmpty(check.fit);
end

function testExplicitExtension(testCase)
    quiet(testCase);
    [freq, Z] = boundary20_case('C06');
    fit = fit_drt(freq, Z, struct('grid_check', false));
    check = check_tau_grid(fit, struct('tau_extension', [2, 0]));
    testCase.verifyEqual(check.tau_extension, [2, 0]);
    testCase.verifyEqual(check.extension_nodes(2), 0);
    testCase.verifyEqual(check.sides, -1);
    testCase.verifyEqual(check.area_beyond(2), 0, 'AbsTol', 1e-6);
    % slow side only: the fast process stays unreachable, nothing is gained
    check = check_tau_grid(fit, struct('tau_extension', [0, 2]));
    testCase.verifyFalse(check.flagged);
    % no node added: the check is not needed
    for value = {0, [0 0], int8(0)}
        check = check_tau_grid(fit, struct('tau_extension', value{1}));
        testCase.verifyFalse(check.needed);
        testCase.verifyFalse(check.flagged);
        testCase.verifyEqual(check.extension_nodes, [0, 0]);
        testCase.verifyEqual(check.R_inf(2), NaN);
        testCase.verifyEqual(check.rss_ratio, NaN);
    end
end

function testCustomRangePastTheDataNeedsNoCheck(testCase)
    [freq, Z] = boundary20_case('C01');
    policy = struct('mode', 'custom_range', 'tau_min_s', 1e-7, 'tau_max_s', 100, ...
        'points_per_decade', 10);
    fit = testCase.verifyWarningFree(@() fit_drt(freq, Z, struct('tau_grid', policy)));
    check = fit.diagnostics.grid_check;
    testCase.verifyFalse(check.needed);
    testCase.verifyFalse(check.flagged);
    testCase.verifyEqual(check.tau_extension, [0, 0]);
    testCase.verifyEqual(check.tau_basis, fit.tau_basis);
    % half a decade short of the margin on the fast side: that side only
    policy.tau_min_s = 1e-6;
    fit = fit_drt(freq, Z, struct('tau_grid', policy));
    testCase.verifyTrue(fit.diagnostics.grid_check.needed);
    testCase.verifyEqual(fit.diagnostics.grid_check.tau_extension(2), 0);
    testCase.verifyGreaterThanOrEqual(fit.diagnostics.grid_check.tau_extension(1), 1);
end

function testExplicitGrid(testCase)
    quiet(testCase);
    [freq, Z] = boundary20_case('C06');
    fit = fit_drt(freq, Z, struct('tau_grid', logspace(-5, 1, 61)));
    check = fit.diagnostics.grid_check;
    testCase.verifyTrue(check.flagged);
    testCase.verifyEqual(check.sides, -1);
    testCase.verifyEqual(check.tau_extension(2), 0);
    [freq, Z] = boundary20_case('C01');
    fit = fit_drt(freq, Z, struct('tau_grid', logspace(-5, 1, 61)));
    testCase.verifyFalse(fit.diagnostics.grid_check.flagged);
end

function testWeightedFits(testCase)
    quiet(testCase);
    % A constant std gives the unweighted check: only ratios of the
    % weights enter, and the score is in noise variances.
    [freq, Z] = boundary20_case('C10');
    plain = check_of('C10');
    scaled = check_of('C10', struct('weights', 0.003));
    testCase.verifyEqual(scaled.rss_drop_score, plain.rss_drop_score, 'RelTol', 1e-8);
    testCase.verifyEqual(scaled.R_inf_score, plain.R_inf_score, 'RelTol', 1e-6);
    testCase.verifyEqual(scaled.flagged, plain.flagged);
    % relative and per-frequency weights
    for weights = {'relative', 0.01*abs(Z)}
        testCase.verifyTrue(flagged_of('C10', struct('weights', weights)));
        testCase.verifyTrue(flagged_of('C06', struct('weights', weights)));
        testCase.verifyFalse(flagged_of('C01', struct('weights', weights)));
        testCase.verifyFalse(flagged_of('C18', struct('weights', weights)));
    end
    % per-frequency weights in the input order: reversing the data does
    % not change the check
    sd = linspace(1, 3, numel(Z)).';
    forward = fit_drt(freq, Z, struct('weights', sd));
    backward = fit_drt(flipud(freq), flipud(Z), struct('weights', flipud(sd)));
    testCase.verifyEqual(backward.diagnostics.grid_check.rss, ...
        forward.diagnostics.grid_check.rss, 'RelTol', 1e-10);
end

function testRealOrImaginaryDataOnly(testCase)
    quiet(testCase);
    for part = {'Re Data', 'Im Data'}
        options = struct('data_used', part{1});
        check = check_of('C06', options);
        testCase.verifyTrue(check.flagged, part{1});
        testCase.verifyEqual(check.sides, -1, part{1});
        testCase.verifyFalse(flagged_of('C01', options), part{1});
        testCase.verifyFalse(flagged_of('C18', options), part{1});
    end
    % without R_inf (Im Data) the R_inf criterion is undefined
    check = check_of('C06', struct('data_used', 'Im Data'));
    testCase.verifyEqual(check.R_inf, [NaN, NaN]);
    testCase.verifyTrue(isnan(check.R_inf_score));
    testCase.verifyEqual(check.reasons, {'residual'});
end

function testInductance(testCase)
    quiet(testCase);
    options = struct('inductance', true);
    check = check_of('C01', options);
    testCase.verifyFalse(check.flagged);
    testCase.verifyTrue(all(isfinite(check.L)));
    check = check_of('C06', options);
    testCase.verifyTrue(check.flagged);
    testCase.verifyEqual(check.sides, -1);
end

function testPiecewiseLinearBasis(testCase)
    % The hats keep their nodes; the end hats become full hats.
    quiet(testCase);
    options = struct('rbf_type', 'Piecewise linear');
    testCase.verifyFalse(flagged_of('C01', options));
    testCase.verifyFalse(flagged_of('C18', options));
    check = check_of('C06', options);
    testCase.verifyTrue(check.flagged);
    testCase.verifyEqual(check.sides, -1);
    [freq, Z] = boundary20_case('C01');
    fit = fit_drt(freq, Z, struct('rbf_type', 'Piecewise linear', 'grid_check', false));
    check = check_tau_grid(fit, struct('return_fit', true));
    testCase.verifyEqual(check.fit.rbf_type, 'Piecewise linear');
    testCase.verifyEqual(check.fit.epsilon, fit.epsilon);
    % the hat width, one mean spacing, does not change
    testCase.verifyEqual(mean(diff(log(check.tau_basis))), mean(diff(log(fit.tau_basis))), ...
        'RelTol', 1e-12);
end

function testWithoutNoiseScaleUsesTheRelativeRule(testCase)
    % A fit without a noise scale (sigma_noise NaN, e.g. lambda = 0 with
    % too few degrees of freedom) has no drop score: the residual criterion
    % falls back to a relative drop of 5 %.
    quiet(testCase);
    for id = {'C06', 'C10', 'C01'}
        [freq, Z] = boundary20_case(id{1});
        fit = fit_drt(freq, Z, struct('grid_check', false));
        fit.sigma_noise = NaN;
        check = check_tau_grid(fit);
        testCase.verifyTrue(isnan(check.rss_drop_score), id{1});
        testCase.verifyEqual(check.flagged, ~strcmp(id{1}, 'C01'), id{1});
    end
    % lambda = 0 on a well-determined spectrum runs as well
    [freq, Z] = boundary20_case('C01');
    fit = fit_drt(freq, Z, struct('lambda', 0));
    testCase.verifyFalse(fit.diagnostics.grid_check.flagged);
end

function testWarningStateAndLastwarnRestored(testCase)
    quiet(testCase);
    [freq, Z] = boundary20_case('C06');
    fit = fit_drt(freq, Z, struct('grid_check', false, 'lambda', 1e-3));
    lastwarn('before', 'Test:Before');
    warning('error', 'DRTtools:GridEdgePeak');
    state = warning;
    restore = onCleanup(@() warning(state));
    % the refit raises GridEdgePeak internally; it must neither error nor
    % show
    check = testCase.verifyWarningFree(@() check_tau_grid(fit));
    testCase.verifyTrue(check.flagged);
    [message, id] = lastwarn;
    testCase.verifyEqual(message, 'before');
    testCase.verifyEqual(id, 'Test:Before');
    testCase.verifyEqual(warning, state);
    clear restore
    % fit_drt with an unflagged check leaves lastwarn alone
    [freq, Z] = boundary20_case('C01');
    lastwarn('before', 'Test:Before');
    fit_drt(freq, Z);
    [message, id] = lastwarn;
    testCase.verifyEqual(message, 'before');
    testCase.verifyEqual(id, 'Test:Before');
end

function testFailedRefitLeavesTheFitUnchecked(testCase)
    % 2.1.4 had no fallback when the refit of the check failed: fit_drt
    % stopped with the refit's error although the fit itself was fine. A
    % stand-in lsqnonneg (first on the path, removed afterwards) fails on
    % one chosen call: the fit stands, check.failed holds the message,
    % DRTtools:GridCheckFailed is raised and the header says 'failed'. Other
    % errors of the refit are raised.
    quiet(testCase);
    [freq, Z] = boundary20_case('C10');
    reference = fit_drt(freq, Z);
    fail_on_lsqnonneg_call(testCase, 3);   % calls 1-2: the fit, 3-4: the refit
    fit = verifyWarning(testCase, @() fit_drt(freq, Z), 'DRTtools:GridCheckFailed');
    check = fit.diagnostics.grid_check;
    verifyTrue(testCase, check.failed);
    verifyFalse(testCase, check.flagged);
    verifySubstring(testCase, check.failure, 'failed (lsqnonneg exitflag 0)');
    verifyEqual(testCase, [check.rss_ratio, check.R_inf(2)], [NaN, NaN]);
    verifyEqual(testCase, {fit.x, fit.R_inf, fit.gamma_fine}, ...
        {reference.x, reference.R_inf, reference.gamma_fine});
    file = [tempname '.csv'];
    testCase.addTeardown(@() delete(file));
    export_drt(file, fit, 'fine');
    text = fileread(file);
    verifySubstring(testCase, text, sprintf('# grid_check: failed\n'));
    verifySubstring(testCase, text, 'DRTtools:GridCheckFailed');
    verifyFalse(testCase, contains(text, 'grid_check_peaks_at_new_end'));
    % the BHT: its proxy fit fails, the BHT stands, its grid unchecked
    fail_on_lsqnonneg_call(testCase, 1);
    bht = verifyWarning(testCase, @() fit_bht(freq, Z, struct('max_attempts', 1, ...
        'num_mc_samples', 100)), 'DRTtools:GridCheckFailed');
    % reported as a failed check, not as a check that did not run (the
    % audit of 1 December 2026: 2.1.5 stored [], exported 'not run' and
    % listed no warning)
    check = bht.diagnostics.grid_check;
    verifyTrue(testCase, check.failed && check.needed && ~check.flagged);
    verifySubstring(testCase, check.failure, 'failed (lsqnonneg exitflag 0)');
    verifyEqual(testCase, fieldnames(check), fieldnames(reference.diagnostics.grid_check));
    verifyTrue(testCase, all(isfinite([bht.out_scores.s_res_re; bht.out_scores.s_res_im])));
    export_drt(file, bht, 'fine');
    text = fileread(file);
    verifySubstring(testCase, text, sprintf('# grid_check: failed\n'));
    verifySubstring(testCase, text, 'DRTtools:GridCheckFailed');
    verifyFalse(testCase, contains(text, 'grid_check_peaks_at_new_end'));
    verifyTrue(testCase, any(strcmp(DRTtools('bht_notes', bht), ...
        'grid check failed, grid not checked')));
end

function testFailedCheckWarnsWithExtendOnEdgePeak(testCase)
    % 2.1.5: with extend_on_edge_peak, a failed check of a fit that is not
    % refitted set grid_check.failed but raised no DRTtools:GridCheckFailed.
    quiet(testCase);
    [freq, Z] = boundary20_case('C10');
    fail_on_lsqnonneg_call(testCase, 3);   % calls 1-2: the fit, 3-4: the refit
    fit = verifyWarning(testCase, @() fit_drt(freq, Z, ...
        struct('extend_on_edge_peak', true)), 'DRTtools:GridCheckFailed');
    verifyTrue(testCase, fit.diagnostics.grid_check.failed);
    verifyFalse(testCase, fit.grid_extended);
end

function testRefitErrorsThatAreNotNumericalAreRaised(testCase)
    % only numerical failures of the refit count as a failed check
    quiet(testCase);
    [freq, Z] = boundary20_case('C10');
    fit = fit_drt(freq, Z, struct('grid_check', false));
    fit.penalty_type = 'no such penalty';
    verifyError(testCase, @() check_tau_grid(fit), 'DRTtools:InvalidFitOptions');
end

function fail_on_lsqnonneg_call(testCase, failing)
% Put a stand-in lsqnonneg first on the path: call number FAILING returns
% exitflag 0 (an iteration limit), every other call is the real lsqnonneg.
    folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture).Folder;
    setappdata(groot, 'DRTtools_test_lsqnonneg', struct('original', @lsqnonneg, ...
        'calls', 0, 'failing', failing));
    testCase.addTeardown(@() remove_stand_in_state());
    fid = fopen(fullfile(folder, 'lsqnonneg.m'), 'w');
    fprintf(fid, '%s\n', ...
        'function [x, resnorm, residual, exitflag, output, lambda] = lsqnonneg(C, d, varargin)', ...
        's = getappdata(groot, ''DRTtools_test_lsqnonneg'');', ...
        's.calls = s.calls + 1;', ...
        'setappdata(groot, ''DRTtools_test_lsqnonneg'', s);', ...
        'if s.calls == s.failing', ...
        '    x = zeros(size(C, 2), 1); resnorm = norm(d)^2; residual = d;', ...
        '    exitflag = 0; output = struct(); lambda = zeros(size(x));', ...
        'else', ...
        '    [x, resnorm, residual, exitflag, output, lambda] = s.original(C, d, varargin{:});', ...
        'end', 'end');
    fclose(fid);
    testCase.applyFixture(matlab.unittest.fixtures.PathFixture(folder));
end

function remove_stand_in_state()
    if isappdata(groot, 'DRTtools_test_lsqnonneg')
        rmappdata(groot, 'DRTtools_test_lsqnonneg');
    end
end

function testCheckOptionsValidation(testCase)
    [freq, Z] = boundary20_case('C01');
    fit = fit_drt(freq, Z, struct('grid_check', false));
    for value = {-1, 6, [1 2 3], NaN, Inf, 'a', true, 1i}
        testCase.verifyError(@() check_tau_grid(fit, struct('tau_extension', value{1})), ...
            'DRTtools:InvalidGridCheckOptions');
    end
    testCase.verifyError(@() check_tau_grid(fit, struct('return_fit', 2)), ...
        'DRTtools:InvalidGridCheckOptions');
    testCase.verifyError(@() check_tau_grid(fit, struct('lambda', 1)), ...
        'DRTtools:UnknownOption');
    testCase.verifyError(@() check_tau_grid(struct('freq', freq)), ...
        'DRTtools:InvalidGridCheckOptions');
    testCase.verifyError(@() check_tau_grid([]), 'DRTtools:InvalidGridCheckOptions');
    check = check_tau_grid(fit, struct('tau_extension', single(5)));
    testCase.verifyEqual(check.tau_extension, [5, 5]);
    testCase.verifyClass(check.tau_extension, 'double');
end
