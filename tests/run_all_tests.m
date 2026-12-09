function results = run_all_tests(includeSlow)
%RUN_ALL_TESTS Run the DRTtools test suite and error on any failure.
%   RUN_ALL_TESTS runs every test_*.m file in tests/ except those tagged
%   'slow'. RUN_ALL_TESTS(true) also runs the slow tests.

    if nargin < 1
        includeSlow = false;
    end
    testsFolder = fileparts(mfilename('fullpath'));
    addpath(fileparts(testsFolder));
    setup_drttools();
    addpath(fullfile(testsFolder, 'helpers'));

    suite = matlab.unittest.TestSuite.fromFolder(testsFolder, 'IncludingSubfolders', false);
    if ~includeSlow
        suite = suite.selectIf(~matlab.unittest.selectors.HasTag('slow'));
    end
    results = run(suite);

    fprintf('\nMATLAB %s: %d passed, %d failed, %d incomplete, %.1f s\n', ...
        version('-release'), nnz([results.Passed]), nnz([results.Failed]), ...
        nnz([results.Incomplete]), sum([results.Duration]));
    if ~all([results.Passed])
        disp(table(results(~[results.Passed])));
        error('DRTtools:TestsFailed', '%d test(s) did not pass.', nnz(~[results.Passed]));
    end
end
