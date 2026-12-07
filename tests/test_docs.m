function tests = test_docs
%TEST_DOCS The version is the same everywhere, Contents.m lists exactly the
%   public functions, the documentation links resolve, the quickstart
%   example runs and gives the known two-RC result, the workflow tutorial
%   runs and gives its variables, the R_inf table of the
%   user guide and the quick-start block of the README state what the code
%   gives, setup_drttools puts DRTtools on the path, and no tracked file
%   carries the executable bit.
    tests = functiontests(localfunctions);
end


function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    testCase.TestData.root = root;
    testCase.TestData.version = strtrim(fileread(fullfile(root, 'VERSION')));
end


function testVersionsAgree(testCase)
    root = testCase.TestData.root;
    version = testCase.TestData.version;
    verifyMatches(testCase, version, '^\d+\.\d+\.\d+$');
    found = {
        'CITATION.cff', '(?m)^version:\s*(\S+)\s*$'
        'Contents.m', '(?m)^% Version (\S+)'
        'README.md', '\*\*Version (\S+)\*\*'
        'CHANGELOG.md', '(?m)^## \[(\S+)\]'
        fullfile('docs', 'USER_GUIDE.md'), '^# DRTtools (\S+) user guide'};
    for k = 1:size(found, 1)
        token = regexp(fileread(fullfile(root, found{k, 1})), found{k, 2}, 'tokens', 'once');
        verifyEqual(testCase, token, {version}, found{k, 1});
    end
    released = regexp(fileread(fullfile(root, 'CITATION.cff')), ...
        '(?m)^date-released:\s*(\d{4}-\d\d-\d\d)\s*$', 'tokens', 'once');
    verifyNotEmpty(testCase, released);
    verifyFalse(testCase, isnat(datetime(released{1}, 'InputFormat', 'yyyy-MM-dd')));
end


function testContentsListsEveryPublicFunction(testCase)
    root = testCase.TestData.root;
    listed = regexp(fileread(fullfile(root, 'Contents.m')), '(?m)^%\s+(\w+)\s+- ', 'tokens');
    listed = sort(cellfun(@(t) t{1}, listed, 'UniformOutput', false));
    for name = listed
        location = which(name{1});
        verifyTrue(testCase, startsWith(location, root), ...
            sprintf('%s is listed in Contents.m but is not a DRTtools file', name{1}));
    end
    files = [dir(fullfile(root, 'src', '*.m')); dir(fullfile(root, '*.m'))];
    names = setdiff(erase({files.name}, '.m'), 'Contents');
    verifyEqual(testCase, listed, sort(names));
end


function testDocumentLinksResolve(testCase)
    root = testCase.TestData.root;
    for doc = {'README.md', 'CHANGELOG.md', fullfile('docs', 'USER_GUIDE.md')}
        file = fullfile(root, doc{1});
        links = regexp(fileread(file), '\]\(([^)\s]+)\)', 'tokens');
        for link = [links{:}]
            [target, anchor] = deal(link{1}, '');
            hash = find(target == '#', 1);
            if ~isempty(hash)
                [target, anchor] = deal(target(1:hash - 1), target(hash + 1:end));
            end
            if startsWith(target, 'http')
                continue
            end
            if isempty(target)
                target = file;
            else
                target = fullfile(fileparts(file), strrep(target, '%20', ' '));
            end
            verifyTrue(testCase, isfile(target) || isfolder(target), ...
                sprintf('%s: broken link %s', doc{1}, link{1}));
            if ~isempty(anchor) && endsWith(target, '.md')
                verifyTrue(testCase, any(strcmp(anchor, heading_anchors(target))), ...
                    sprintf('%s: no heading for %s', doc{1}, link{1}));
            end
        end
    end
end


function testQuickstartRuns(testCase)
    % 5 ohm + 20 ohm || 2 ms + 8 ohm || 0.2 s, noise-free, lambda = 1e-3
    export = fullfile(tempdir, 'drttools_quickstart.csv');
    if isfile(export)
        delete(export);
    end
    figures = findall(groot, 'Type', 'figure');
    testCase.addTeardown(@() delete(setdiff(findall(groot, 'Type', 'figure'), figures)));
    output = verifyWarningFree(testCase, @() run_quickstart( ...
        fullfile(testCase.TestData.root, 'examples', 'quickstart.m')));

    resistances = sscanf(extractAfter(output, 'R_inf = '), '%f ohm, polarization resistance = %f');
    verifyEqual(testCase, resistances, [5; 28], 'RelTol', 0.06);
    for score = {'s_mu_re', 's_mu_im'}
        verifyGreaterThan(testCase, sscanf(extractAfter(output, [score{1} ': ']), '%f'), 0.95);
    end

    lines = readlines(export);
    verifyEqual(testCase, lines(1), "# software_version: " + testCase.TestData.version);
    verifyTrue(testCase, any(lines == "# interval_probability: 0.94999999999999996"));
    data = lines(find(startsWith(lines, 'tau_s'), 1) + 1:end);
    columns = num2cell(str2double(split(data(strlength(data) > 0), ', ')), 1);
    [tau, map, post_mean, upper, lower] = columns{:};
    % the printed resistance has three decimals
    verifyEqual(testCase, trapz(log(tau), map), resistances(2), 'AbsTol', 6e-4);
    verifyTrue(testCase, all(lower <= post_mean & post_mean <= upper));
    peaks = tau(islocalmax(map, 'MinProminence', 0.05*max(map)));
    verifyEqual(testCase, log10(peaks), log10([0.002; 0.2]), 'AbsTol', 0.1);
end


function testWorkflowTutorialRuns(testCase)
    % The tutorial on LIB_data.txt runs, gives its variables and writes its
    % export to tempdir. It warns on purpose (pinned peak, flagged grid,
    % selection fallback, open tail), so it is not checked warning-free.
    export = fullfile(tempdir, 'drttools_workflow_tutorial.csv');
    if isfile(export)
        delete(export);
    end
    figures = findall(groot, 'Type', 'figure');
    testCase.addTeardown(@() delete(setdiff(findall(groot, 'Type', 'figure'), figures)));
    testCase.addTeardown(@path, path);
    [output, v] = run_script(fullfile(testCase.TestData.root, 'examples', 'workflow_tutorial.m'));

    % requested and applied rule: the fallback of this spectrum
    verifyEqual(testCase, v.sel.rule, 'minimum_mean');
    verifyEqual(testCase, v.sel.rule_applied, 'one_standard_error');
    verifyTrue(testCase, v.sel.fallback);
    verifyEqual(testCase, v.fit.lambda, v.sel.lambda);
    verifySubstring(testCase, output, 'applied one_standard_error, fallback 1');
    % the 1/f grid lacks support on the fast side; the extension keeps its nodes
    verifyTrue(testCase, v.check.flagged);
    verifyEqual(testCase, v.check.sides, -1);
    verifyEqual(testCase, v.fit_extended.lambda, v.sel.lambda);
    verifyGreaterThan(testCase, numel(v.fit_extended.tau_basis), numel(v.fit.tau_basis));
    verifyEqual(testCase, v.fit_extended.tau_basis(end - numel(v.fit.tau_basis) + 1:end), ...
        v.fit.tau_basis, 'RelTol', 1e-12);
    verifyTrue(testCase, isfinite(v.fit_extended.R_inf));
    % peaks, band and progress
    verifySize(testCase, v.peaks, [3 v.peak_count]);
    verifyEqual(testCase, v.peak_report.peak_count, v.peak_count);
    verifyEqual(testCase, v.post.total_draws, 4000);
    verifyEqual(testCase, v.post.interval_probability, 0.95);
    verifyTrue(testCase, all(isfinite(v.post.gamma_mean_fine)));
    verifySubstring(testCase, output, 'transition 4000/4000');
    verifySubstring(testCase, output, '95% credible band by ');
    % lambda and the applied rule in every title
    axes_list = findobj(v.figure_handle, 'Type', 'axes');
    verifyNumElements(testCase, axes_list, 4);
    for ax = axes_list.'
        verifySubstring(testCase, ax.Title.String, ...
            sprintf('\\lambda = %.2g (one standard error)', v.sel.lambda));
    end
    % export written to tempdir only, with the band
    verifyTrue(testCase, isfile(export));
    lines = readlines(export);
    verifyTrue(testCase, any(lines == "# interval_probability: 0.94999999999999996"));
end


function testPyDRTtoolsTableMatchesFitDrt(testCase)
    % The DRTtools column of the R_inf table of section 16.1 is what fit_drt
    % gives on data_1.csv of the pyDRTtools tutorial (data_LIB.csv here).
    root = testCase.TestData.root;
    rows = regexp(fileread(fullfile(root, 'docs', 'USER_GUIDE.md')), ['(?m)^ *\| ' ...
        '([^|,]+), (0th|1st|2nd), (with|without) L[^|]*\| ([\d.]+) \| ([\d.]+) \|'], 'tokens');
    verifyNumElements(testCase, rows, 7);
    [freq, Z] = read_eis_file(fullfile(root, 'import file samples', 'csv files', 'data_LIB.csv'));
    % 'C2 Mat' leaves out the accent of Matérn
    names = {'Gaussian', 'C2 Mat', 'Inverse quadratic', 'Piecewise linear'};
    bases = {'Gaussian', 'C2 Matern', 'Inverse quadratic', 'Piecewise linear'};
    for row = rows
        [basis, order, with, documented] = row{1}{1:4};
        named = cellfun(@(name) startsWith(basis, name), names);
        fit = fit_drt(freq, Z, struct('rbf_type', bases{named}, ...
            'penalty_type', [order '-order L2'], 'inductance', strcmp(with, 'with'), ...
            'lambda', 1e-3));
        verifyEqual(testCase, fit.R_inf, str2double(documented), 'AbsTol', 5e-10, ...
            sprintf('%s, %s, %s L', basis, order, with));
    end
end


function testReadmeQuickStartClaims(testCase)
    % The quick-start block of the README runs, and the scores that its
    % comment calls near 1 are; the stricter s_HD and s_JSD are lower.
    root = testCase.TestData.root;
    readme = fileread(fullfile(root, 'README.md'));
    block = regexp(readme, '## Quick start\s+```matlab\r?\n(.*?)```', 'tokens', 'once');
    verifyNotEmpty(testCase, block);
    export = fullfile(tempdir, 'drt.csv');
    existed = isfile(export);
    figures = findall(groot, 'Type', 'figure');
    testCase.addTeardown(@() delete(setdiff(findall(groot, 'Type', 'figure'), figures)));
    testCase.addTeardown(@path, path);
    testCase.addTeardown(@cd, cd(root));
    if ~existed
        testCase.addTeardown(@() delete(export));
    end
    bht = run_readme_block(block{1});

    comment = regexp(readme, '(?m)^disp\(bht\.out_scores\)[ \t]*%([^\r\n]*)', 'tokens', 'once');
    verifyNotEmpty(testCase, comment);
    near = regexp(comment{1}, '(s_\w+) near 1', 'tokens');
    near = [near{:}];
    if isempty(near) && contains(comment{1}, 'scores near 1')
        near = {'s_mu', 's_HD', 's_JSD'};
    end
    verifyNotEmpty(testCase, near);
    for name = near
        for part = {'_re', '_im'}
            verifyGreaterThan(testCase, bht.out_scores.([name{1} part{1}]), 0.99, ...
                [name{1} part{1} ' is said to be near 1']);
        end
    end
    if contains(comment{1}, 's_HD and s_JSD are stricter')
        for part = {'_re', '_im'}
            s_mu = bht.out_scores.(['s_mu' part{1}]);
            verifyLessThan(testCase, bht.out_scores.(['s_HD' part{1}]), s_mu);
            verifyLessThan(testCase, bht.out_scores.(['s_JSD' part{1}]), s_mu);
        end
    end
end


function testSetupFindsDrtToolsFromAnotherFolder(testCase)
    % setup_drttools alone puts DRTtools and its Contents on the path.
    root = testCase.TestData.root;
    testCase.addTeardown(@path, path);
    testCase.addTeardown(@cd, cd(root));
    folders = {root, fullfile(root, 'src')};
    on_path = folders(ismember(folders, strsplit(path, pathsep)));
    if ~isempty(on_path)
        rmpath(on_path{:});
    end
    setup_drttools();
    cd(tempdir);
    verifyEqual(testCase, which('DRTtools'), fullfile(root, 'DRTtools.m'));
    % Another Contents earlier on the path would shadow ours in HELP
    % CONTENTS; that ours is on the path is what setup_drttools controls.
    contents = which('Contents', '-all');
    verifyTrue(testCase, any(strcmp(contents, fullfile(root, 'Contents.m'))));
    verifySubstring(testCase, help(fullfile(root, 'Contents')), 'DRTtools');
    if ~isempty(contents) && strcmp(contents{1}, fullfile(root, 'Contents.m'))
        verifySubstring(testCase, help('Contents'), 'DRTtools');
    end
end


function testSetupChecksTheToolboxFunctions(testCase)
    % setup_drttools tests that optimoptions, fminunc and fmincon exist, not
    % only the license (verification report of 28 November 2026), and its
    % message tells the three cases apart. It adds the path first, so the
    % functions that need no toolbox still work after the error. The probe
    % of check_optimization_toolbox stands in for the installation.
    testCase.addTeardown(@path, path);
    previous = check_optimization_toolbox('probe');
    testCase.addTeardown(@() check_optimization_toolbox('probe', previous));
    tail =[' fit_bht and fit_gaussian_peaks (the BHT and peak fits of the GUI) need ' ...
        'it; fit_drt, select_lambda_cv, sample_drt_posterior, the import and the ' ...
        'exports do not.'];
    cases = {
        @() true, @(name) true, ''
        @() false, @(name) true, ['DRTtools needs the Optimization Toolbox ' ...
        '(optimoptions, fminunc, fmincon). The toolbox is not licensed on this ' ...
        'installation (license(''test'', ''Optimization_Toolbox'') is false).' tail]
        @() true, @(name) false, ['DRTtools needs the Optimization Toolbox ' ...
        '(optimoptions, fminunc, fmincon). The toolbox is licensed, but it is not ' ...
        'installed: the functions optimoptions, fminunc, fmincon are not found on the ' ...
        'MATLAB path. Install the Optimization Toolbox (Home > Add-Ons), or add its ' ...
        'folder to the path if it is installed.' tail]
        @() false, @(name) ~strcmp(name, 'fmincon'), ['DRTtools needs the ' ...
        'Optimization Toolbox (optimoptions, fminunc, fmincon). The toolbox is not ' ...
        'licensed on this installation, and the function fmincon is not found on the ' ...
        'MATLAB path.' tail]};
    for k = 1:size(cases, 1)
        check_optimization_toolbox('probe', struct('licensed', cases{k, 1}, ...
            'installed', cases{k, 2}));
        err = [];
        try
            setup_drttools();
        catch err
        end
        if isempty(cases{k, 3})
            verifyEmpty(testCase, err, sprintf('case %d', k));
        else
            verifyEqual(testCase, err.identifier, 'DRTtools:MissingToolbox');
            verifyEqual(testCase, err.message, cases{k, 3}, sprintf('case %d', k));
        end
    end
    verifyError(testCase, @() check_optimization_toolbox('probe', struct('licensed', true)), ...
        'DRTtools:InvalidOptions');
    % the default probe finds the toolbox of this installation
    check_optimization_toolbox('probe', []);
    verifyEmpty(testCase, check_optimization_toolbox('probe'));
    setup_drttools();
end


function testNoTrackedFileIsExecutable(testCase)
    % A file tracked with mode 100755 shows as modified for ever in a
    % Windows checkout with core.filemode = true. Outside a git checkout
    % (the unpacked release archive) no file is tracked, so there is
    % nothing to check and the test passes: run_all_tests counts an
    % incomplete test as a failure, which made the suite fail on every
    % unpacked release before 2.1.5.
    root = testCase.TestData.root;
    [status, ~] = system(sprintf('git -C "%s" rev-parse --is-inside-work-tree', root));
    if status ~= 0
        log(testCase, 'Not a git checkout, or git is not on the path: no tracked file.');
        return
    end
    [status, listing] = system(sprintf('git -C "%s" ls-files -s', root));
    assumeTrue(testCase, status == 0, 'git ls-files failed.');
    lines = strsplit(strtrim(listing), newline);
    executable = lines(startsWith(lines, '100755 '));
    verifyEmpty(testCase, executable, strjoin(executable, newline));
end


function output = run_quickstart(script) %#ok<INUSD> used inside evalc
    output = evalc('run(script)');
end


% Runs a script in a workspace of its own; returns its output and variables.
function [output, variables] = run_script(script) %#ok<INUSD> used inside evalc
    output = evalc('run(script)');
    variables = struct();
    for name = setdiff(who, {'script', 'output', 'variables'}).'
        variables.(name{1}) = eval(name{1});
    end
end


% Runs a block of README code in a workspace of its own and returns its bht.
function bht = run_readme_block(code)
    bht = [];
    evalc(code);
end


% GitHub anchors of the headings of a Markdown file: lower case, ASCII
% punctuation removed, spaces as hyphens.
function anchors = heading_anchors(file)
    headings = regexp(fileread(file), '(?m)^#+ +(.+?)\s*$', 'tokens');
    anchors = cellfun(@(h) strrep(lower(erase(h{1}, num2cell('!"#$%&''()*+,./:;<=>?@[\]^`{|}~'))), ...
        ' ', '-'), headings, 'UniformOutput', false);
end
