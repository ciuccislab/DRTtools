function tests = test_peak_stability
%TEST_PEAK_STABILITY Peak table of check_tau_grid, extrapolated areas,
%   DRTtools:RinfTradeOff and extend_on_edge_peak on a flagged grid check.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.samples = dir(fullfile(root, 'import file samples', 'csv files', '*.csv'));
end

function quiet(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
        'DRTtools:GridEdgePeak', 'DRTtools:GridSupport', 'DRTtools:RinfTradeOff', ...
        'DRTtools:OpenLowFrequencyTail', 'DRTtools:FitNotIdentifiable', ...
        'DRTtools:NoiseScaleUndefined'}));
end

function [fit, cs] = fit_of(id, options)
% The fit of a Boundary-20 case with OPTIONS.
    if nargin < 2
        options = struct();
    end
    [freq, Z, cs] = boundary20_case(id);
    fit = fit_drt(freq, Z, options);
end

function raised = raises_r_inf_tradeoff(freq, Z, options)
% True when fit_drt raises DRTtools:RinfTradeOff (made an error here, so
% that other warnings cannot hide it from lastwarn).
    state = warning;
    restore = onCleanup(@() warning(state));
    warning('off', 'all');
    warning('error', 'DRTtools:RinfTradeOff');
    raised = false;
    try
        fit_drt(freq, Z, options);
    catch err
        if ~strcmp(err.identifier, 'DRTtools:RinfTradeOff')
            rethrow(err);
        end
        raised = true;
    end
end

%% Peak table

function testPeakTableVariables(testCase)
    quiet(testCase);
    names = {'label', 'tau_original', 'gamma_original', 'area_original', ...
        'tau_extended', 'gamma_extended', 'area_extended', 'shift_decades', ...
        'area_ratio', 'beyond_nodes', 'at_new_end'};
    check = check_tau_grid(fit_of('C08', struct('grid_check', false)));
    testCase.verifyClass(check.peaks, 'table');
    testCase.verifyEqual(check.peaks.Properties.VariableNames, names);
    testCase.verifyEqual(fieldnames(check).', {'needed', 'flagged', 'sides', 'reasons', ...
        'tau_extension', 'extension_nodes', 'tau_basis', 'R_inf', 'L', 'delta_R_inf', ...
        'R_inf_sd', 'R_inf_score', 'rss', 'rss_ratio', 'rss_drop_score', 'area_beyond', ...
        'peaks', 'fit', 'failed', 'failure'});   % failed and failure since 2.1.5
    t = check.peaks;
    testCase.verifyTrue(issorted(t.tau_extended));
    testCase.verifyEqual(t.shift_decades, log10(t.tau_extended./t.tau_original), 'AbsTol', 1e-12);
    testCase.verifyEqual(t.area_ratio, t.area_extended./t.area_original, 'AbsTol', 1e-12);
    % no check needed: a table without rows, with the same variables
    [freq, Z] = boundary20_case('C01');
    policy = struct('mode', 'custom_range', 'tau_min_s', 1e-7, 'tau_max_s', 100, ...
        'points_per_decade', 10);
    check = fit_drt(freq, Z, struct('tau_grid', policy)).diagnostics.grid_check;
    testCase.verifyFalse(check.needed);
    testCase.verifyEqual(height(check.peaks), 0);
    testCase.verifyEqual(check.peaks.Properties.VariableNames, names);
end

function testPeaksAreThoseOfTheDiagnosticsAndAreasAddUp(testCase)
    quiet(testCase);
    for id = {'C02', 'C08', 'C17'}
        fit = fit_of(id{1}, struct('lambda', 1e-5, 'grid_check', false));
        check = check_tau_grid(fit, struct('return_fit', true));
        t = check.peaks;
        [tau, k] = unique(t.tau_original(~isnan(t.tau_original)));
        testCase.verifyEqual(tau, fit.diagnostics.peaks(:, 1), id{1});
        area = t.area_original(~isnan(t.tau_original));
        testCase.verifyEqual(sum(area(k)), trapz(log(fit.tau_fine), fit.gamma_fine), ...
            'RelTol', 1e-12, id{1});
        % the refit: its 1 % peaks, and the areas of all its peaks add up
        ext = check.fit;
        [tau, k] = unique(t.tau_extended(~isnan(t.tau_extended)));
        testCase.verifyTrue(all(ismember(ext.diagnostics.peaks(:, 1), tau)), id{1});
        area = t.area_extended(~isnan(t.tau_extended));
        testCase.verifyEqual(sum(area(k)), trapz(log(ext.tau_fine), ext.gamma_fine), ...
            'RelTol', 1e-12, id{1});
    end
end

function testControlPeaksAreStable(testCase)
    quiet(testCase);
    for lambda = [1e-3, 1e-5]
        for id = {'C01', 'C02', 'C03', 'C18'}
            t = fit_of(id{1}, struct('lambda', lambda)).diagnostics.grid_check.peaks;
            label = sprintf('%s lambda %g', id{1}, lambda);
            testCase.verifyGreaterThan(height(t), 0, label);
            testCase.verifyEqual(unique(t.label).', {'stable'}, label);
            testCase.verifyFalse(any(t.at_new_end), label);
            testCase.verifyFalse(any(t.beyond_nodes), label);
            testCase.verifyLessThanOrEqual(abs(t.shift_decades), 0.1, label);
            testCase.verifyLessThanOrEqual(abs(t.area_ratio - 1), 0.2, label);
        end
    end
end

function testPinnedPeakIsShiftedToItsTime(testCase)
    % C06: the peak held at the first node (1e-5 s) moves to the true
    % 2.5 us on the extended grid.
    quiet(testCase);
    for lambda = [1e-3, 1e-5]
        [fit, cs] = fit_of('C06', struct('lambda', lambda));
        t = fit.diagnostics.grid_check.peaks;
        label = sprintf('lambda %g', lambda);
        row = find(abs(log10(t.tau_extended/cs.tau(cs.target))) <= 0.1);
        testCase.verifyNumElements(row, 1, label);
        testCase.verifyTrue(any(strcmp(t.label{row}, {'shifted', 'new'})), label);
        testCase.verifyEqual(t.label{row}, 'shifted', label);
        testCase.verifyEqual(t.tau_original(row), fit.tau_basis(1), 'RelTol', 0.01, label);
        testCase.verifyLessThan(t.shift_decades(row), -0.5, label);
        testCase.verifyTrue(t.beyond_nodes(row), label);
        testCase.verifyFalse(t.at_new_end(row), label);
    end
end

function testWeakFastProcessIsNew(testCase)
    % C10 at lambda = 1e-5 and C12, C13 at both: the weak fast process
    % appears beyond the nodes; the 10-ohm peak is stable.
    quiet(testCase);
    cases = {'C10', 1e-5; 'C12', 1e-3; 'C12', 1e-5; 'C13', 1e-3; 'C13', 1e-5};
    for k = 1:size(cases, 1)
        t = fit_of(cases{k, 1}, struct('lambda', cases{k, 2})).diagnostics.grid_check.peaks;
        label = sprintf('%s lambda %g', cases{k, :});
        testCase.verifyEqual(t.label.', {'new', 'stable'}, label);
        testCase.verifyTrue(t.beyond_nodes(1), label);
        testCase.verifyTrue(isnan(t.tau_original(1)), label);
        testCase.verifyEqual(t.tau_extended(2), 0.01, 'RelTol', 0.05, label);
    end
end

function testMassAtTheNewEndIsMarked(testCase)
    % C11 (0.01 ohm beside 10 ohm): the extension puts a little mass at its
    % new fast end; the peak there is marked at_new_end, not located.
    quiet(testCase);
    for lambda = [1e-3, 1e-5]
        check = fit_of('C11', struct('lambda', lambda)).diagnostics.grid_check;
        t = check.peaks;
        label = sprintf('lambda %g', lambda);
        testCase.verifyFalse(check.flagged, label);
        row = find(t.at_new_end);
        testCase.verifyNumElements(row, 1, label);
        testCase.verifyEqual(t.label{row}, 'new', label);
        testCase.verifyTrue(t.beyond_nodes(row), label);
        testCase.verifyLessThan(log10(t.tau_extended(row)/check.tau_basis(1)), 0.25, label);
        testCase.verifyEqual(t.label{end}, 'stable', label);
    end
    % C14 (noisy) at lambda = 1e-5: one peak at the new end, one in the gap
    t = fit_of('C14', struct('lambda', 1e-5)).diagnostics.grid_check.peaks;
    testCase.verifyEqual(t.label.', {'new', 'new', 'stable'});
    testCase.verifyEqual(t.at_new_end.', [true, false, false]);
end

function testMergedPeaksAsMeasured(testCase)
    % C17 at lambda = 1e-5: the original fit draws the fast process at the
    % first node beside the 20-us process; the refit moves it beyond the
    % nodes (new) and the two original peaks share the 20-us peak.
    quiet(testCase);
    t = fit_of('C17', struct('lambda', 1e-5)).diagnostics.grid_check.peaks;
    testCase.verifyEqual(sort(t.label).', {'merged', 'merged', 'new'});
    merged = strcmp(t.label, 'merged');
    testCase.verifyEqual(t.tau_extended(merged), [1; 1]*t.tau_extended(find(merged, 1)));
    testCase.verifyEqual(t.tau_extended(find(merged, 1)), 2e-5, 'RelTol', 0.1);
end

function testRefitWithoutPeaksLosesEveryPeak(testCase)
    % A fit with peaks and a refit without (gamma = 0 at lambda = 1e300):
    % every peak of the fit is lost. Until 2.1.5 the peaks were assigned to
    % a stretch of the refit, which has none (MATLAB:badsubscript).
    quiet(testCase);
    fit = fit_of('C10', struct('grid_check', false));
    fit.lambda = 1e300;
    check = check_tau_grid(fit, struct('return_fit', true));
    testCase.verifyTrue(check.needed);
    testCase.verifyEqual(max(check.fit.gamma_fine), 0);
    t = check.peaks;
    peaks = fit.diagnostics.peaks;
    testCase.verifyNotEmpty(peaks);
    testCase.verifyEqual(t.label, repmat({'lost'}, size(peaks, 1), 1));
    testCase.verifyEqual(t.tau_original, peaks(:, 1));
    testCase.verifyEqual(t.gamma_original, peaks(:, 2));
    testCase.verifyTrue(all(isnan([t.tau_extended, t.gamma_extended, t.area_extended, ...
        t.shift_decades, t.area_ratio]), 'all'));
    testCase.verifyFalse(any(t.beyond_nodes | t.at_new_end));
end

function testFitWithoutPeaksMakesEveryPeakNew(testCase)
    % The reverse: a fit without peaks (lambda = 1e300) refitted at the
    % default lambda. Every peak of the refit is new, also the 10-ohm peak
    % within the nodes of the fit.
    quiet(testCase);
    fit = fit_of('C10', struct('grid_check', false, 'lambda', 1e300));
    testCase.verifyEqual(max(fit.gamma_fine), 0);
    fit.lambda = 1e-3;
    check = check_tau_grid(fit, struct('return_fit', true));
    t = check.peaks;
    testCase.verifyNotEmpty(t);
    testCase.verifyEqual(t.label, repmat({'new'}, height(t), 1));
    testCase.verifyTrue(all(isnan([t.tau_original, t.gamma_original, t.area_original, ...
        t.shift_decades, t.area_ratio]), 'all'));
    testCase.verifyTrue(any(~t.beyond_nodes));
    testCase.verifyEqual(t.tau_extended(~t.beyond_nodes), 0.01, 'RelTol', 0.05);
    % the areas of the refit's peaks add up to its total
    u = log(check.fit.tau_fine(:));
    testCase.verifyEqual(sum(t.area_extended), trapz(u, check.fit.gamma_fine(:)), ...
        'RelTol', 1e-12);
end

function testNoPeakOnEitherSideGivesAnEmptyTable(testCase)
    % lambda = 1e300: fit and refit both have gamma = 0
    quiet(testCase);
    check = fit_of('C10', struct('lambda', 1e300)).diagnostics.grid_check;
    testCase.verifyTrue(check.needed);
    testCase.verifyFalse(check.failed);
    testCase.verifyEqual(height(check.peaks), 0);
end

%% Extrapolated area

function testExtrapolatedAreaAgreesWithTheFraction(testCase)
    quiet(testCase);
    for id = {'C01', 'C07', 'C19', 'C20'}
        [freq, Z] = boundary20_case(id{1});
        for grid = {'reciprocal_frequency', boundary20_extended_nodes(freq, 1.5)}
            fit = fit_drt(freq, Z, struct('tau_grid', grid{1}));
            d = fit.diagnostics;
            u = log(fit.tau_fine);
            g = fit.gamma_fine;
            total = trapz(u, g);
            testCase.verifySize(d.extrapolated_area, [1, 2]);
            testCase.verifyGreaterThanOrEqual(d.extrapolated_area, 0);
            % equal up to the two display intervals at the window ends
            tolerance = 2*max(g)*max(diff(u))/total;
            testCase.verifyEqual(sum(d.extrapolated_area)/total, ...
                d.extrapolated_fraction, 'AbsTol', tolerance, id{1});
            window = 1./(2*pi*[max(freq), min(freq)]);
            fast = fit.tau_fine < window(1);
            slow = fit.tau_fine > window(2);
            testCase.verifyEqual(d.extrapolated_area, [trapz(u(fast), g(fast)), ...
                trapz(u(slow), g(slow))], 'AbsTol', tolerance*total, id{1});
        end
    end
    % the default grid has no node faster than 1/f_max: no fast area
    fit = fit_of('C07');
    testCase.verifyEqual(fit.diagnostics.extrapolated_area(1), 0);
    fit = fit_of('C07', struct('tau_grid', boundary20_extended_nodes(boundary20_case('C07'), 1.5)));
    testCase.verifyGreaterThan(fit.diagnostics.extrapolated_area(1), 5);
end

%% R_inf trade-off

function testRinfTradeOffFiresOnExtendedGrids(testCase)
    % C19 (process off the band at 1 us) with the extension: R_inf on its
    % bound 0 at lambda = 1e-3, and 1.4 ohm (truth 2) beside 10.5 ohm of
    % fast area at 1e-5. C07 on ext15 at lambda = 1e-3: R_inf 0.80 ohm
    % (truth 2).
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
        'DRTtools:GridEdgePeak', 'DRTtools:GridSupport'}));
    [freq, Z] = boundary20_case('C19');
    fit = testCase.verifyWarning(@() fit_drt(freq, Z, struct('extend_on_edge_peak', true)), ...
        'DRTtools:RinfTradeOff');
    testCase.verifyTrue(fit.grid_extended);
    testCase.verifyEqual(fit.R_inf, 0, 'AbsTol', 1e-9);
    testCase.verifyTrue(fit.diagnostics.R_inf_tradeoff);
    message = lastwarn;
    testCase.verifySubstring(message, 'still determined');
    testCase.verifySubstring(message, sprintf('%.4g ohm', ...
        fit.R_inf + fit.diagnostics.extrapolated_area(1)));
    testCase.verifyEqual(numel(regexp(message, '\n')), 0);
    fit = testCase.verifyWarning(@() fit_drt(freq, Z, struct('lambda', 1e-5, ...
        'extend_on_edge_peak', true)), 'DRTtools:RinfTradeOff');
    testCase.verifyGreaterThan(fit.R_inf, 1);
    [freq, Z] = boundary20_case('C07');
    fit = testCase.verifyWarning(@() fit_drt(freq, Z, struct('lambda', 1e-3, ...
        'tau_grid', boundary20_extended_nodes(freq, 1.5))), 'DRTtools:RinfTradeOff');
    testCase.verifyEqual(fit.R_inf, 0.80, 'AbsTol', 0.01);
    % R_inf doubles from lambda = 1e-3 to 1e-5; the sum moves by less than 5 %
    other = fit_drt(freq, Z, struct('lambda', 1e-5, ...
        'tau_grid', boundary20_extended_nodes(freq, 1.5)));
    testCase.verifyGreaterThan(other.R_inf, 2*fit.R_inf);
    testCase.verifyEqual(other.R_inf + other.diagnostics.extrapolated_area(1), ...
        fit.R_inf + fit.diagnostics.extrapolated_area(1), 'RelTol', 0.05);
end

function testRinfTradeOffSilentOnControlsAndSamples(testCase)
    for lambda = [1e-3, 1e-5]
        for id = {'C01', 'C02', 'C03', 'C18'}
            [freq, Z] = boundary20_case(id{1});
            label = sprintf('%s lambda %g', id{1}, lambda);
            testCase.verifyFalse(raises_r_inf_tradeoff(freq, Z, struct('lambda', lambda)), label);
            fit = fit_drt(freq, Z, struct('lambda', lambda));
            testCase.verifyFalse(fit.diagnostics.R_inf_tradeoff, label);
        end
    end
    samples = testCase.TestData.samples;
    testCase.assertNumElements(samples, 7);
    for k = 1:numel(samples)
        [freq, Z] = read_eis_file(fullfile(samples(k).folder, samples(k).name));
        testCase.verifyFalse(raises_r_inf_tradeoff(freq, Z, struct()), samples(k).name);
    end
end

function testRinfTradeOffNeedsGammaFasterThanTheWindow(testCase)
    % A spectrum without series resistance: R_inf is fitted to its bound 0.
    % On tau = 1/f and on tau = 1/(2*pi*f) no gamma lies faster than the
    % window, so there is nothing to trade with and no warning. On a grid
    % that reaches past the window the same R_inf = 0 is a trade-off.
    quiet(testCase);
    freq = logspace(5, 0, 101).';
    Z = 10./(1 + 1i*2*pi*freq*1e-2);
    for grid = {'reciprocal_frequency', 'characteristic_time'}
        options = struct('tau_grid', grid{1});
        fit = fit_drt(freq, Z, options);
        testCase.verifyEqual(fit.R_inf, 0, 'AbsTol', 1e-9, grid{1});
        testCase.verifyFalse(fit.diagnostics.R_inf_tradeoff, grid{1});
        testCase.verifyFalse(raises_r_inf_tradeoff(freq, Z, options), grid{1});
    end
    [freq, Z] = boundary20_case('C19');
    fit = fit_drt(freq, Z, struct('extend_on_edge_peak', true));
    testCase.verifyEqual(fit.R_inf, 0, 'AbsTol', 1e-9);
    testCase.verifyGreaterThan(fit.diagnostics.extrapolated_area(1), 1);
    testCase.verifyTrue(fit.diagnostics.R_inf_tradeoff);
end

function testRinfTradeOffNeedsAFittedRinf(testCase)
    quiet(testCase);
    [freq, Z] = boundary20_case('C07');
    grid = boundary20_extended_nodes(freq, 1.5);
    fit = fit_drt(freq, Z, struct('tau_grid', grid, 'data_used', 'Im Data'));
    testCase.verifyFalse(fit.diagnostics.R_inf_tradeoff);
    testCase.verifyFalse(raises_r_inf_tradeoff(freq, Z, struct('tau_grid', grid, ...
        'data_used', 'Im Data')));
    fit = fit_drt(freq, Z, struct('tau_grid', grid, 'data_used', 'Re Data'));
    testCase.verifyTrue(fit.diagnostics.R_inf_tradeoff);
    % the field sits before grid_check, which stays the last field
    names = fieldnames(fit.diagnostics);
    testCase.verifyEqual(names(end-1:end).', {'R_inf_tradeoff', 'grid_check'});
end

%% suggested_grid and extend_on_edge_peak on a flagged check

function testFlaggedCheckSetsTheSuggestedGrid(testCase)
    quiet(testCase);
    % C10: no pinned peak; the check flags the fast side
    [fit, ~] = fit_of('C10');
    d = fit.diagnostics;
    testCase.verifyFalse(any(d.pinned));
    testCase.verifyTrue(d.grid_check.flagged);
    g = d.suggested_grid;
    testCase.verifyEqual(g.mode, 'custom_range');
    testCase.verifyEqual(g.tau_min_s, str2double(sprintf('%.4g', 0.1/(2*pi*max(fit.freq)))));
    testCase.verifyEqual(g.tau_max_s, str2double(sprintf('%.4g', max(fit.tau_basis))));
    % C20: the slow side
    g = fit_of('C20').diagnostics.suggested_grid;
    [freq, ~] = boundary20_case('C20');
    testCase.verifyEqual(g.tau_min_s, str2double(sprintf('%.4g', 1/max(freq))));
    testCase.verifyGreaterThan(g.tau_max_s, 10/(2*pi*min(freq)));
    % without the check only pinned peaks set it, as in 2.1.3
    testCase.verifyEmpty(fit_of('C10', struct('grid_check', false)).diagnostics.suggested_grid);
    % controls: not flagged, no suggestion
    for id = {'C01', 'C02', 'C03', 'C18'}
        testCase.verifyEmpty(fit_of(id{1}).diagnostics.suggested_grid, id{1});
    end
end

function testExtensionOnAFlaggedCheckRecordsWhy(testCase)
    quiet(testCase);
    % grid check only (C10, no pinned peak)
    [freq, Z] = boundary20_case('C10');
    first = fit_drt(freq, Z, struct('lambda', 1e-5));
    fit = fit_drt(freq, Z, struct('lambda', 1e-5, 'extend_on_edge_peak', true));
    testCase.verifyTrue(fit.grid_extended);
    testCase.verifyEqual(fieldnames(fit.grid_extension).', ...
        {'first_grid', 'first_peaks', 'grid', 'reason', 'lambda_reselected'});
    testCase.verifyFalse(fit.grid_extension.lambda_reselected);
    testCase.verifyEqual(fit.grid_extension.reason, 'grid_check');
    testCase.verifyEqual(fit.grid_extension.grid, first.diagnostics.suggested_grid);
    testCase.verifyEqual(fit.grid_extension.first_grid, first.grid_description);
    testCase.verifySize(fit.grid_extension.first_peaks, [0, 2]);
    % the same as passing the suggested grid
    direct = fit_drt(freq, Z, struct('lambda', 1e-5, 'tau_grid', fit.grid_extension.grid));
    testCase.verifyEqual(fit.x, direct.x, 'AbsTol', 0);
    testCase.verifyEqual(fit.diagnostics.grid_check, direct.diagnostics.grid_check);
    % pinned peak and grid check (C05), pinned peak only (C04 at 1e-5,
    % whose check is not flagged)
    fit = fit_of('C05', struct('lambda', 1e-5, 'extend_on_edge_peak', true));
    testCase.verifyEqual(fit.grid_extension.reason, 'both');
    fit = fit_of('C04', struct('lambda', 1e-5, 'extend_on_edge_peak', true));
    testCase.verifyEqual(fit.grid_extension.reason, 'pinned_peak');
    % without the check, a flagged case without a pinned peak is not refitted
    fit = fit_of('C10', struct('lambda', 1e-5, 'extend_on_edge_peak', true, ...
        'grid_check', false));
    testCase.verifyFalse(fit.grid_extended);
    testCase.verifyEmpty(fit.diagnostics.grid_check);
end

function testFirstFitWarningsAreNotRaisedForARefit(testCase)
    % The refit of C10 on the suggested grid has its own check, which is
    % not flagged: no warning at all, and lastwarn is left as it was.
    [freq, Z] = boundary20_case('C10');
    lastwarn('before', 'Test:Before');
    fit = testCase.verifyWarningFree(@() fit_drt(freq, Z, struct('lambda', 1e-5, ...
        'extend_on_edge_peak', true)));
    testCase.verifyTrue(fit.grid_extended);
    testCase.verifyFalse(fit.diagnostics.grid_check.flagged);
    % C11 is neither pinned nor flagged: no refit and no warning
    [freq, Z] = boundary20_case('C11');
    fit = testCase.verifyWarningFree(@() fit_drt(freq, Z, struct('extend_on_edge_peak', true)));
    testCase.verifyFalse(fit.grid_extended);
    testCase.verifyTrue(any(fit.diagnostics.grid_check.peaks.at_new_end));
end

function testGridSupportNamesPeaksAtTheNewEnd(testCase)
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
        'DRTtools:GridEdgePeak'));
    [freq, Z] = boundary20_case('C14');
    fit = testCase.verifyWarning(@() fit_drt(freq, Z, struct('lambda', 1e-5)), ...
        'DRTtools:GridSupport');
    testCase.verifyEqual(nnz(fit.diagnostics.grid_check.peaks.at_new_end), 1);
    testCase.verifySubstring(lastwarn, '1 peak(s) of the extended fit lie at its new grid end');
    [freq, Z] = boundary20_case('C10');
    testCase.verifyWarning(@() fit_drt(freq, Z), 'DRTtools:GridSupport');
    testCase.verifyEmpty(strfind(lastwarn, 'new grid end'));
end
