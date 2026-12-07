classdef test_boundary20 < matlab.unittest.TestCase
%TEST_BOUNDARY20 The Boundary-20 spectra of the review of 2.1.3.
%   Yuhao's 20 synthetic RC spectra (tests/fixtures/boundary20) are fitted
%   on the default grid tau = 1/f ('orig') and on the same nodes extended by
%   1.5 decades on both sides ('ext15', BOUNDARY20_EXTENDED_NODES), scored
%   with BOUNDARY20_SCORE and compared with native_2.1.3.csv, the results of
%   DRTtools 2.1.3 under MATLAB R2026b, and with native_2.1.4.csv, those of
%   2.1.4 (tools/run_boundary20.m). C05-C17 put the target in the fast-grid
%   support gap.
%
%   The fitted values on 'orig' and 'ext15' are those of 2.1.3, including
%   its known defects; the warnings, the extension on a flagged grid check
%   and the lambda selection on the extended grid are those of 2.1.4. The
%   cross-validation test is tagged 'slow' (run_all_tests(true)).

    properties
        Native   % native_2.1.3.csv
        Fixed    % fixed-lambda fits: struct array, one element per fit
    end

    methods (TestClassSetup)
        function fitFixedLambda(testCase)
            folder = fullfile(fileparts(mfilename('fullpath')), 'fixtures', 'boundary20');
            testCase.Native = readtable(fullfile(folder, 'native_2.1.3.csv'), ...
                'TextType', 'char', 'Delimiter', ',');
            state = warning('off', 'all');
            restore = onCleanup(@() warning(state));
            fixed = struct('id', {}, 'flow', {}, 'grid', {}, 'status', {}, ...
                'time_ratio', {}, 'R_inf', {}, 'pinned', {}, 'gap_case', {});
            for id = compose('C%02d', 1:20)
                [freq, Z, cs] = boundary20_case(id{1});
                grids = {'orig', 'reciprocal_frequency'; 'ext15', ...
                    boundary20_extended_nodes(freq, 1.5)};
                for lambda = [1e-3, 1e-5]
                    for g = 1:size(grids, 1)
                        fit = fit_drt(freq, Z, struct('lambda', lambda, ...
                            'tau_grid', grids{g, 2}));
                        s = boundary20_score(fit, cs);
                        fixed(end+1) = struct('id', id{1}, ...
                            'flow', sprintf('fixed%.0e', lambda), 'grid', grids{g, 1}, ...
                            'status', s.status, 'time_ratio', s.time_ratio, ...
                            'R_inf', fit.R_inf, 'pinned', any(fit.diagnostics.pinned), ...
                            'gap_case', cs.gap_case); %#ok<AGROW>
                    end
                end
            end
            testCase.Fixed = fixed;
        end
    end

    methods (Test)
        function testFixedLambdaMatchesNative(testCase)
            testCase.verifyNumElements(testCase.Fixed, 80);
            for f = testCase.Fixed
                label = sprintf('%s %s %s', f.id, f.flow, f.grid);
                ref = native_row(testCase.Native, f.id, f.flow, f.grid);
                testCase.verifyEqual(f.status, ref.status{1}, label);
                testCase.verifyEqual(f.time_ratio, ref.time_ratio, 'RelTol', 1e-6, label);
                testCase.verifyEqual(f.R_inf, ref.R_inf, 'RelTol', 1e-6, label);
                testCase.verifyEqual(f.pinned, logical(ref.pinned), label);
            end
        end

        function testRecoveredGapCases(testCase)
            % Recovered out of the 13 gap cases C05-C17, as in 2.1.3.
            gap = testCase.Fixed([testCase.Fixed.gap_case]);
            recovered = strcmp({gap.status}, 'recovered');
            flows = {'fixed1e-03', 'orig', 0; 'fixed1e-03', 'ext15', 7; ...
                'fixed1e-05', 'orig', 0; 'fixed1e-05', 'ext15', 11};
            for k = 1:size(flows, 1)
                in = strcmp({gap.flow}, flows{k, 1}) & strcmp({gap.grid}, flows{k, 2});
                testCase.verifyEqual(nnz(in), 13);
                testCase.verifyEqual(nnz(recovered & in), flows{k, 3}, ...
                    sprintf('%s %s', flows{k, 1:2}));
            end
        end

        function testSilentGapCasesRaiseNoEdgeWarning(testCase)
            % The weak edge peaks of these gap cases stay below the 5 %
            % prominence rule of grid_edge_peaks, or there is no maximum
            % near the edge at all, so 2.1.3 failed silently on the default
            % grid. GridEdgePeak is unchanged; since 2.1.4 the grid check
            % raises DRTtools:GridSupport for all of them but C11 (0.01 ohm
            % beside 10 ohm, below the threshold of the check).
            % IssuesWarnings cannot be negated and lastwarn keeps only the
            % last warning, so both warnings are made errors here; the edge
            % warning would come first.
            state = warning;
            warning('error', 'DRTtools:GridEdgePeak');
            warning('error', 'DRTtools:GridSupport');
            restore = onCleanup(@() warning(state));
            for id = {'C10', 'C11', 'C12', 'C13', 'C14', 'C17'}
                [freq, Z] = boundary20_case(id{1});
                raised = '';
                try
                    fit_drt(freq, Z, struct('lambda', 1e-3));
                catch err
                    raised = err.identifier;
                end
                testCase.verifyNotEqual(raised, 'DRTtools:GridEdgePeak', id{1});
                if strcmp(id{1}, 'C11')
                    testCase.verifyEqual(raised, '', id{1});
                else
                    testCase.verifyEqual(raised, 'DRTtools:GridSupport', id{1});
                end
            end
            clear restore
            % control: a strong gap case is flagged
            [freq, Z] = boundary20_case('C05');
            testCase.verifyWarning(@() fit_drt(freq, Z, struct('lambda', 1e-3)), ...
                'DRTtools:GridEdgePeak');
        end

        function testEdgeExtensionRefitsTheSilentGapCases(testCase)
            % 2.1.3 recovered 8 of 13 at 1e-5 (the native auto_ext rows).
            % Since 2.1.4 extend_on_edge_peak also refits when the grid
            % check is flagged, so the silent cases C10, C12, C13 and C14
            % are refitted (reason 'grid_check'); only C11, neither pinned
            % nor flagged, keeps the default grid. At lambda = 1e-5 C10,
            % C12 and C13 are recovered: 11 of 13, the ext15 count and the
            % same cases. At 1e-3 the count stays lambda-limited at 7,
            % again the ext15 count and cases: C10, C12, C13 and C17 are
            % refitted but displaced.
            testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
                {'DRTtools:GridEdgePeak', 'DRTtools:GridSupport', 'DRTtools:RinfTradeOff'}));
            expected = struct('lambda', {1e-5, 1e-3}, 'flow', {'fixed1e-05', 'fixed1e-03'}, ...
                'recovered', {11, 7});
            for e = expected
                ext15 = testCase.Fixed(strcmp({testCase.Fixed.flow}, e.flow) & ...
                    strcmp({testCase.Fixed.grid}, 'ext15') & [testCase.Fixed.gap_case]);
                recovered = {};
                for id = compose('C%02d', 5:17)
                    label = sprintf('%s lambda %g', id{1}, e.lambda);
                    [freq, Z, cs] = boundary20_case(id{1});
                    fit = fit_drt(freq, Z, struct('lambda', e.lambda, 'extend_on_edge_peak', true));
                    s = boundary20_score(fit, cs);
                    testCase.verifyEqual(fit.grid_extended, ~strcmp(id{1}, 'C11'), label);
                    if any(strcmp(id{1}, {'C10', 'C12', 'C13', 'C14'}))
                        testCase.verifyEqual(fit.grid_extension.reason, 'grid_check', label);
                    end
                    if strcmp(s.status, 'recovered')
                        recovered{end+1} = id{1}; %#ok<AGROW>
                    end
                end
                testCase.verifyNumElements(recovered, e.recovered, sprintf('lambda %g', e.lambda));
                testCase.verifyEqual(recovered, {ext15(strcmp({ext15.status}, 'recovered')).id}, ...
                    sprintf('lambda %g', e.lambda));
                if e.lambda == 1e-5
                    testCase.verifyTrue(all(ismember({'C10', 'C12', 'C13'}, recovered)));
                end
            end
        end

        function testTauExtensionPolicyReproducesExt15(testCase)
            % The tau_extension policy of make_tau_grid builds the ext15 grid
            % itself: same nodes as BOUNDARY20_EXTENDED_NODES, same results.
            state = warning('off', 'all');
            restore = onCleanup(@() warning(state));
            policy = struct('mode', 'reciprocal_frequency', 'tau_extension', [1.5 1.5]);
            for id = compose('C%02d', 1:20)
                [freq, Z, cs] = boundary20_case(id{1});
                for lambda = [1e-3, 1e-5]
                    flow = sprintf('fixed%.0e', lambda);
                    label = sprintf('%s %s ext15 policy', id{1}, flow);
                    fit = fit_drt(freq, Z, struct('lambda', lambda, 'tau_grid', policy));
                    testCase.verifyEqual(fit.tau_basis, boundary20_extended_nodes(freq, 1.5), ...
                        'RelTol', 1e-14, label);
                    testCase.verifyEqual(fit.grid_description.tau_extension, [1.5 1.5], label);
                    s = boundary20_score(fit, cs);
                    ref = native_row(testCase.Native, id{1}, flow, 'ext15');
                    testCase.verifyEqual(s.status, ref.status{1}, label);
                    testCase.verifyEqual(s.time_ratio, ref.time_ratio, 'RelTol', 1e-6, label);
                    testCase.verifyEqual(fit.R_inf, ref.R_inf, 'RelTol', 1e-6, label);
                end
            end
        end

        function testRecordedResultsOf214(testCase)
            % native_2.1.4.csv (tools/run_boundary20.m) is what this code
            % gives, keeps every result of 2.1.3 that no new option touches,
            % and holds the counts quoted in the user guide and changelog.
            folder = fullfile(fileparts(mfilename('fullpath')), 'fixtures', 'boundary20');
            new = readtable(fullfile(folder, 'native_2.1.4.csv'), ...
                'TextType', 'char', 'Delimiter', ',');
            old = testCase.Native;
            names = new.Properties.VariableNames;
            testCase.verifyEqual(names(1:width(old)), old.Properties.VariableNames);
            testCase.verifyEqual(names(width(old) + 1:end), {'grid_check', ...
                'grid_check_side', 'grid_check_ratio', 'target_peak_label', ...
                'peaks_at_new_end', 'R_inf_tradeoff', 'grid_reason', ...
                'lambda_reselected', 'selection_warning'});
            testCase.verifyEqual(height(new), 20*(2*4 + 2*5));

            % the fixed-lambda fits of this class
            for f = testCase.Fixed
                label = sprintf('%s %s %s (2.1.4 file)', f.id, f.flow, f.grid);
                ref = native_row(new, f.id, f.flow, f.grid);
                testCase.verifyEqual(f.status, ref.status{1}, label);
                testCase.verifyEqual(f.time_ratio, ref.time_ratio, 'RelTol', 1e-6, label);
                testCase.verifyEqual(f.R_inf, ref.R_inf, 'RelTol', 1e-6, label);
            end

            % grids that no new option touches give the results of 2.1.3
            same = ismember(old.grid, {'orig', 'ext15', 'char'});
            for k = find(same).'
                label = sprintf('%s %s %s', old.case_id{k}, old.flow{k}, old.grid{k});
                ref = native_row(new, old.case_id{k}, old.flow{k}, old.grid{k});
                testCase.verifyEqual(ref.status{1}, old.status{k}, label);
                testCase.verifyEqual(ref.time_ratio, old.time_ratio(k), 'RelTol', 1e-6, label);
                testCase.verifyEqual(ref.R_inf, old.R_inf(k), 'RelTol', 1e-6, 'AbsTol', 1e-12, label);
            end

            % recovered gap cases (C05-C17) per workflow and grid
            gap = ismember(new.case_id, compose('C%02d', 5:17));
            counts = {'fixed1e-3', 'auto_ext', 7; 'fixed1e-5', 'auto_ext', 11; ...
                'cv_min', 'auto_ext', 10; 'cv_min', 'auto_resel', 11};
            for k = 1:size(counts, 1)
                in = gap & strcmp(new.flow, counts{k, 1}) & strcmp(new.grid, counts{k, 2});
                testCase.verifyEqual(nnz(in), 13);
                testCase.verifyEqual(nnz(in & strcmp(new.status, 'recovered')), ...
                    counts{k, 3}, sprintf('%s %s', counts{k, 1:2}));
            end

            % grid check on the default grid at lambda = 1e-3. C20 (slower
            % than the band) has an open tail: the check leaves the slow
            % side to DRTtools:OpenLowFrequencyTail, and C20 keeps its
            % pinned peak (2.1.3).
            orig = strcmp(new.flow, 'fixed1e-3') & strcmp(new.grid, 'orig');
            flagged = new.case_id(orig & strcmp(new.grid_check, 'flagged'));
            testCase.verifyEqual(sort(flagged), setdiff(compose('C%02d', 4:19), ...
                {'C11', 'C18'}).');
            c20 = orig & strcmp(new.case_id, 'C20');
            testCase.verifyEqual(new.grid_check(c20), {'ok'});
            testCase.verifyEqual(new.pinned(c20), 1);
        end
    end

    methods (Test, TestTags = {'slow'})
        function testCrossValidationMatchesNative(testCase)
            % cv_min: select_lambda_cv with penalty orders 1 and 2, as the GUI
            % calls it, then fit_drt with the selected options.
            state = warning('off', 'all');
            restore = onCleanup(@() warning(state));
            cv = struct('rule', 'minimum_mean', 'penalty_orders', [1 2]);
            recovered = 0;
            reselected = {};
            for id = compose('C%02d', 1:20)
                [freq, Z, cs] = boundary20_case(id{1});
                grids = {'orig', 'reciprocal_frequency'; 'ext15', ...
                    boundary20_extended_nodes(freq, 1.5)};
                for g = 1:size(grids, 1)
                    label = sprintf('%s cv_min %s', id{1}, grids{g, 1});
                    sel = select_lambda_cv(freq, Z, struct('tau_grid', grids{g, 2}), cv);
                    s = boundary20_score(fit_drt(freq, Z, sel.fit_options), cs);
                    ref = native_row(testCase.Native, id{1}, 'cv_min', grids{g, 1});
                    testCase.verifyEqual(s.status, ref.status{1}, label);
                    testCase.verifyEqual(sel.rho, ref.rho, 'RelTol', 1e-12, label);
                    if g == 1 && cs.gap_case
                        % The old route, which still works when asked for
                        % explicitly: lambda selected on the default grid is
                        % reused for the refit on the extended grid
                        % (grid_extension.lambda_reselected false). Since
                        % 2.1.4 the flagged grid check also leads to the
                        % refit, so the silent cases differ from native
                        % auto_ext (7 of 13): C10, C12 and C13 are recovered
                        % and C14 gives 'multiple', 10 of 13.
                        options = sel.fit_options;
                        options.extend_on_edge_peak = true;
                        s = boundary20_score(fit_drt(freq, Z, options), cs);
                        ref = native_row(testCase.Native, id{1}, 'cv_min', 'auto_ext');
                        expected = ref.status{1};
                        changed = {'C10', 'recovered'; 'C12', 'recovered'; ...
                            'C13', 'recovered'; 'C14', 'multiple'};
                        k = find(strcmp(changed(:, 1), id{1}));
                        if ~isempty(k)
                            expected = changed{k, 2};
                        end
                        testCase.verifyEqual(s.status, expected, [id{1} ' cv_min auto_ext']);
                        recovered = recovered + strcmp(s.status, 'recovered');
                    end
                end
                % Since 2.1.4: select_lambda_cv with extend_on_edge_peak
                % selects lambda on the suggested grid, and fit_options fits
                % on it. Every case but C11 (not flagged) and the controls
                % C01, C02, C03, C18 is extended.
                label = sprintf('%s cv_min reselected', id{1});
                sel = select_lambda_cv(freq, Z, struct('extend_on_edge_peak', true), cv);
                fit = fit_drt(freq, Z, sel.fit_options);
                s = boundary20_score(fit, cs);
                testCase.verifyEqual(sel.grid_extended, ~any(strcmp(id{1}, ...
                    {'C01', 'C02', 'C03', 'C11', 'C18'})), label);
                testCase.verifyFalse(fit.grid_extended, label);
                testCase.verifyEqual(fit.lambda, sel.lambda, label);
                if cs.gap_case && strcmp(s.status, 'recovered')
                    reselected{end+1} = id{1}; %#ok<AGROW>
                end
                if strcmp(id{1}, 'C07')
                    % 2.1.3, lambda reused: R_inf = 0.52 ohm (truth 2)
                    testCase.verifyEqual(fit.R_inf, cs.R_inf, 'RelTol', 0.15, label);
                end
            end
            testCase.verifyEqual(recovered, 10);
            % 11 of 13, the ext15 count with lambda selected on that grid:
            % all gap cases but C11 and C14
            testCase.verifyGreaterThanOrEqual(numel(reselected), 11);
            testCase.verifyEqual(reselected, setdiff(compose('C%02d', 5:17), ...
                {'C11', 'C14'}));
        end
    end
end


function row = native_row(native, id, flow, grid)
% The row of native_2.1.3.csv for one case, workflow and grid. The flow
% names of the fixed-lambda fits are written 'fixed1e-3' there.
    flow = regexprep(flow, 'e-0(\d)$', 'e-$1');
    row = native(strcmp(native.case_id, id) & strcmp(native.flow, flow) & ...
        strcmp(native.grid, grid), :);
    assert(height(row) == 1, 'No unique native row for %s %s %s.', id, flow, grid);
end
