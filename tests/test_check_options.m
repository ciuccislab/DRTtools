function tests = test_check_options
%TEST_CHECK_OPTIONS Tests for the private option helpers src/private/check_options,
%canonical_option, check_number, check_progress_fn and numerical_failure, the
%pyDRTtools spellings of option values, and the refusal of values of a wrong
%type or a complex value.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    % check_options is private to src/, so run it from its own folder.
    privateFolder = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'src', 'private');
    testCase.applyFixture(matlab.unittest.fixtures.CurrentFolderFixture(privateFolder));
    [testCase.TestData.freq, testCase.TestData.Z] = make_zarc_data(4);
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
        'DRTtools:GridEdgePeak', 'DRTtools:OpenLowFrequencyTail', ...
        'DRTtools:SelectionAtGridBoundary', 'DRTtools:SelectionFallback', ...
        'DRTtools:BHTNotConverged', 'DRTtools:BHTHyperparameterBoundary'}));
end

% pyDRTtools spelling -> DRTtools value
function table = alias_table()
    table = {
        'rbf_type', 'PWL', 'Piecewise linear'
        'rbf_type', 'Inverse Quadratic', 'Inverse quadratic'
        'penalty_type', '0th order', '0th-order L2'
        'penalty_type', 'zeroth order', '0th-order L2'
        'penalty_type', '1st order', '1st-order L2'
        'penalty_type', '2nd order', '2nd-order L2'
        'penalty_type', '0th-order', '0th-order L2'
        'penalty_type', '1st-order', '1st-order L2'
        'penalty_type', '2nd-order', '2nd-order L2'
        'tau_grid', '1/f', 'reciprocal_frequency'
        'tau_grid', '1/(2pi f)', 'characteristic_time'
        'tau_grid', ['1/(2' char(960) 'f)'], 'characteristic_time'};
end

function s = without_created(s)
    s = rmfield(s, 'created');
end

function testDefaultsFillMissingFields(testCase)
    defaults = struct('lambda', 1e-3, 'rbf_type', 'Gaussian');
    opts = check_options(struct('lambda', 0.1), defaults, 'test');
    testCase.verifyEqual(opts.lambda, 0.1);
    testCase.verifyEqual(opts.rbf_type, 'Gaussian');
end

function testEmptyInputGivesDefaults(testCase)
    defaults = struct('lambda', 1e-3, 'coeff_value', 0.5);
    testCase.verifyEqual(check_options([], defaults, 'test'), defaults);
    testCase.verifyEqual(check_options(struct(), defaults, 'test'), defaults);
end

function testUnknownOptionErrors(testCase)
    defaults = struct('lambda', 1e-3);
    testCase.verifyError(@() check_options(struct('der_used', 1), defaults, 'fit_drt'), ...
        'DRTtools:UnknownOption');
    try
        check_options(struct('der_used', 1), defaults, 'fit_drt');
    catch err
        testCase.verifySubstring(err.message, 'der_used');
        testCase.verifySubstring(err.message, 'lambda');
        testCase.verifySubstring(err.message, 'fit_drt');
    end
end

function testFieldNamesAreCaseSensitive(testCase)
    defaults = struct('lambda', 1e-3);
    testCase.verifyError(@() check_options(struct('Lambda', 1), defaults, 'test'), ...
        'DRTtools:UnknownOption');
end

function testNonStructErrors(testCase)
    testCase.verifyError(@() check_options(3, struct('lambda', 1), 'test'), ...
        'DRTtools:InvalidOptions');
end

function testCheckFlagAcceptsTrueFalseOneZero(testCase)
    for value = {true, false, 1, 0, int8(1), uint8(0), single(1)}
        testCase.verifyEqual(check_flag(value{1}, 'legacy_prior', 'Test:Id'), ...
            logical(value{1}), class(value{1}));
    end
end

function testCheckFlagRefusesEverythingElse(testCase)
    for value = {2, 0.5, NaN, -1, 'yes', "true", [1 0], [], {true}, complex(1, 1)}
        err = caught(@() check_flag(value{1}, 'legacy_prior', 'Test:Id'));
        testCase.verifyEqual(err.identifier, 'Test:Id');
        testCase.verifySubstring(err.message, 'legacy_prior must be true or false (1 or 0); got ');
    end
    err = caught(@() check_flag(0.5, 'published_noise_assignment', 'Test:Id'));
    testCase.verifyEqual(err.message, ['published_noise_assignment must be true or ' ...
        'false (1 or 0); got 0.5.']);
end

function testFitDrtStillRefusesInductanceTwoHalfAndNaN(testCase)
    % fit_drt and fit_bht share check_flag; fit_drt keeps its identifier
    % and its messages.
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    err = caught(@() fit_drt(f, Z, struct('inductance', 2)));
    testCase.verifyEqual({err.identifier, err.message}, {'DRTtools:InvalidFitOptions', ...
        ['inductance must be true or false (1 or 0); got 2. In pyDRTtools induct_used ' ...
        '= 2 discards the inductive data; here remove those rows with ' ...
        'discard_inductive_rows and fit with inductance = false.']});
    for value = {0.5, NaN}
        err = caught(@() fit_drt(f, Z, struct('inductance', value{1})));
        testCase.verifyEqual({err.identifier, err.message}, {'DRTtools:InvalidFitOptions', ...
            sprintf('inductance must be true or false (1 or 0); got %s.', mat2str(value{1}))});
    end
    err = caught(@() fit_drt(f, Z, struct('inductance', 'yes')));
    testCase.verifyEqual({err.identifier, err.message}, {'DRTtools:InvalidFitOptions', ...
        'Invalid data_used, penalty_type or inductance; see help fit_drt.'});
end

function testFitBhtRefusesInductanceTwoLikeFitDrt(testCase)
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    drt = caught(@() fit_drt(f, Z, struct('inductance', 2)));
    bht = caught(@() fit_bht(f, Z, struct('inductance', 2)));
    testCase.verifyEqual(bht.identifier, 'DRTtools:InvalidBHTOptions');
    testCase.verifyEqual(bht.message, drt.message);
end

%% pyDRTtools spellings of option values

function testCanonicalOptionMapsEveryAlias(testCase)
    table = alias_table();
    for k = 1:size(table, 1)
        testCase.verifyEqual(canonical_option(table{k, 1}, table{k, 2}), table{k, 3}, table{k, 2});
        testCase.verifyEqual(canonical_option(table{k, 1}, table{k, 3}), table{k, 3}, table{k, 3});
    end
    testCase.verifyEqual(canonical_option('rbf_type', "PWL"), 'Piecewise linear');
    policy = canonical_option('tau_grid', struct('mode', '1/f', 'tau_min_s', []));
    testCase.verifyEqual(policy, struct('mode', 'reciprocal_frequency', 'tau_min_s', []));
    % exact matching, and other values pass through for the caller to check
    for value = {'pwl', 'PWL ', '1st Order', '1/F', 'coefficient identity', 'foo'}
        testCase.verifyEqual(canonical_option('rbf_type', value{1}), value{1});
        testCase.verifyEqual(canonical_option('penalty_type', value{1}), value{1});
        testCase.verifyEqual(canonical_option('tau_grid', value{1}), value{1});
    end
    testCase.verifyEqual(canonical_option('tau_grid', [1e-3; 1]), [1e-3; 1]);
end

function testFitDrtAliasMatchesCanonical(testCase)
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    table = alias_table();
    for k = 1:size(table, 1)
        alias = fit_drt(f, Z, struct(table{k, 1}, table{k, 2}));
        canonical = fit_drt(f, Z, struct(table{k, 1}, table{k, 3}));
        testCase.verifyEqual(without_created(alias), without_created(canonical), table{k, 2});
    end
end

function testFitDrtStoresCanonicalValues(testCase)
    fit = fit_drt(testCase.TestData.freq, testCase.TestData.Z, ...
        struct('rbf_type', 'PWL', 'penalty_type', '1st order', 'tau_grid', '1/f'));
    testCase.verifyEqual(fit.rbf_type, 'Piecewise linear');
    testCase.verifyEqual(fit.penalty_type, '1st-order L2');
    testCase.verifyEqual(fit.grid_description.policy, 'reciprocal_frequency');
    expected = fit_drt(testCase.TestData.freq, testCase.TestData.Z, ...
        struct('rbf_type', 'Piecewise linear', 'penalty_type', '1st-order L2', ...
        'tau_grid', 'reciprocal_frequency'));
    testCase.verifyEqual(without_created(fit), without_created(expected));
end

function testBuildingBlocksAcceptRbfAliases(testCase)
    f = testCase.TestData.freq;
    tau = sort(1./f);
    tau_eval = logspace(log10(tau(1)), log10(tau(end)), 200).';
    x = linspace(0, 1, numel(tau)).';
    table = alias_table();
    for k = find(strcmp(table(:, 1), 'rbf_type')).'
        [alias, canonical] = table{k, 2:3};
        testCase.verifyEqual(drt_kernels(alias), drt_kernels(canonical), alias);
        [e_alias, w_alias] = compute_epsilon(tau, 0.5, alias, 'FWHM Coefficient');
        [epsilon, width] = compute_epsilon(tau, 0.5, canonical, 'FWHM Coefficient');
        testCase.verifyEqual([e_alias, w_alias], [epsilon, width], alias);
        [re_alias, im_alias] = assemble_A(f, tau, epsilon, alias);
        [re, im] = assemble_A(f, tau, epsilon, canonical);
        testCase.verifyEqual({re_alias, im_alias}, {re, im}, alias);
        for order = 0:2
            testCase.verifyEqual(assemble_penalty(tau, epsilon, alias, order), ...
                assemble_penalty(tau, epsilon, canonical, order), alias);
        end
        testCase.verifyEqual(map_array_to_gamma(tau_eval, tau, x, epsilon, alias), ...
            map_array_to_gamma(tau_eval, tau, x, epsilon, canonical), alias);
    end
end

function testMakeTauGridAcceptsModeAliases(testCase)
    f = testCase.TestData.freq;
    table = alias_table();
    for k = find(strcmp(table(:, 1), 'tau_grid')).'
        [alias, canonical] = table{k, 2:3};
        [tau_alias, d_alias] = make_tau_grid(f, alias);
        [tau, d] = make_tau_grid(f, canonical);
        testCase.verifyEqual({tau_alias, d_alias}, {tau, d}, alias);
        testCase.verifyEqual(d_alias.policy, canonical);
        [tau_alias, d_alias] = make_tau_grid(f, struct('mode', alias, 'rbf_type', 'PWL'));
        [tau, d] = make_tau_grid(f, struct('mode', canonical, 'rbf_type', 'Piecewise linear'));
        testCase.verifyEqual({tau_alias, d_alias}, {tau, d}, alias);
    end
end

function testSelectionAcceptsFitOptionAliases(testCase)
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    opts = struct('rho_grid', logspace(-3, 1, 5), 'fold_count', 3);
    table = alias_table();
    for k = 1:size(table, 1)
        alias = select_lambda_cv(f, Z, struct(table{k, 1}, table{k, 2}), opts);
        canonical = select_lambda_cv(f, Z, struct(table{k, 1}, table{k, 3}), opts);
        testCase.verifyEqual(alias, canonical, table{k, 2});
        testCase.verifyEqual(alias.fit_options.(table{k, 1}), table{k, 3}, table{k, 2});
    end
end

function testFitBhtAcceptsAliases(testCase)
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    fast = {'max_attempts', 1, 'num_mc_samples', 200};
    alias = fit_bht(f, Z, struct('rbf_type', 'Inverse Quadratic', ...
        'penalty_type', '2nd order', 'tau_grid', '1/(2pi f)', fast{:}));
    canonical = fit_bht(f, Z, struct('rbf_type', 'Inverse quadratic', ...
        'penalty_type', '2nd-order L2', 'tau_grid', 'characteristic_time', fast{:}));
    testCase.verifyEqual(without_created(alias), without_created(canonical));
    testCase.verifyEqual({alias.rbf_type, alias.penalty_type, alias.grid_description.policy}, ...
        {'Inverse quadratic', '2nd-order L2', 'characteristic_time'});
    alias = fit_bht(f, Z, struct('penalty_type', '1st order', fast{:}));
    canonical = fit_bht(f, Z, struct('penalty_type', '1st-order L2', fast{:}));
    testCase.verifyEqual(without_created(alias), without_created(canonical));
end

function testFitBhtAcceptsDerivativeOrderMenuSpellings(testCase)
    % the entries of the Derivative Order menu, as pyDRTtools accepts them
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    fast = {'max_attempts', 1, 'num_mc_samples', 200};
    for order = {'1st', '2nd'}
        alias = fit_bht(f, Z, struct('penalty_type', [order{1} '-order'], fast{:}));
        canonical = fit_bht(f, Z, struct('penalty_type', [order{1} '-order L2'], fast{:}));
        testCase.verifyEqual(without_created(alias), without_created(canonical), order{1});
        testCase.verifyEqual(alias.penalty_type, [order{1} '-order L2']);
    end
end

function testFitBhtZerothOrderAliasRaisesSameError(testCase)
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    reference = caught(@() fit_bht(f, Z, struct('penalty_type', '0th-order L2')));
    testCase.verifyEqual(reference.identifier, 'DRTtools:InvalidBHTOptions');
    for alias = {'0th order', 'zeroth order', '0th-order'}
        err = caught(@() fit_bht(f, Z, struct('penalty_type', alias{1})));
        testCase.verifyEqual({err.identifier, err.message}, ...
            {reference.identifier, reference.message}, alias{1});
    end
end

function testUnknownValuesStillRaise(testCase)
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    testCase.verifyError(@() fit_drt(f, Z, struct('rbf_type', 'pwl')), 'DRTtools:UnexpectedRBF');
    testCase.verifyError(@() drt_kernels('PWL '), 'DRTtools:UnexpectedRBF');
    testCase.verifyError(@() fit_drt(f, Z, struct('penalty_type', '1st-Order')), ...
        'DRTtools:InvalidFitOptions');
    testCase.verifyError(@() fit_drt(f, Z, struct('penalty_type', 'coefficient identity')), ...
        'DRTtools:InvalidFitOptions');
    testCase.verifyError(@() fit_drt(f, Z, struct('tau_grid', '1/F')), ...
        'DRTtools:InvalidTauGridPolicy');
    testCase.verifyError(@() make_tau_grid(f, '1/(2*pi*f)'), 'DRTtools:InvalidTauGridPolicy');
    testCase.verifyError(@() fit_bht(f, Z, struct('penalty_type', 'coefficient identity')), ...
        'DRTtools:InvalidBHTOptions');

    % the messages keep the DRTtools values and add the pyDRTtools spellings
    err = caught(@() drt_kernels('pwl'));
    testCase.verifyEqual(err.message, ['Unknown rbf_type "pwl". Supported: Gaussian, ' ...
        'C0 Matern, C2 Matern, C4 Matern, C6 Matern, Inverse quadratic, Piecewise ' ...
        'linear. The pyDRTtools spellings ''PWL'' and ''Inverse Quadratic'' are ' ...
        'accepted too.']);
    err = caught(@() make_tau_grid(f, '1/F'));
    testCase.verifyEqual(err.message, ['Unknown tau grid policy "1/F". Use ' ...
        'reciprocal_frequency, characteristic_time or custom_range. The pyDRTtools ' ...
        'spellings ''1/f'', ''1/(2pi f)'' and ''1/(2' char(960) 'f)'' are accepted too.']);
    err = caught(@() fit_bht(f, Z, struct('penalty_type', 'first')));
    testCase.verifyEqual(err.message, ['The Hilbert transform needs penalty_type ' ...
        '''1st-order L2'' or ''2nd-order L2''; got ''first''. The pyDRTtools ' ...
        'spellings ''1st order'', ''1st-order'', ''2nd order'' and ''2nd-order'' ' ...
        'are accepted too.']);
end

%% Numeric classes and wrong types

function testCheckNumberReturnsDoubleOrNamesTheArgument(testCase)
    positive = @(v) isscalar(v) && v > 0;
    for value = {single(0.25), int32(3), uint8(7), 2}
        out = check_number(value{1}, 'x', 'DRTtools:Test', 'positive', positive);
        testCase.verifyClass(out, 'double');
        testCase.verifyEqual(out, double(value{1}));
    end
    for value = {1i, single(2 + 0i)*1i, true, 'a', {1}, -1}
        err = caught(@() check_number(value{1}, 'x', 'DRTtools:Test', 'positive', positive));
        testCase.verifyEqual(err.identifier, 'DRTtools:Test');
        testCase.verifySubstring(err.message, 'x must be positive; got ');
    end
end

function testCheckProgressFnAcceptsEmptyAndHandles(testCase)
    check_progress_fn([], 'DRTtools:Test');
    check_progress_fn(@(varargin) false, 'DRTtools:Test');
    for value = {'abc', 1, {@disp}, struct()}
        err = caught(@() check_progress_fn(value{1}, 'DRTtools:Test'));
        testCase.verifyEqual(err.identifier, 'DRTtools:Test');
        testCase.verifySubstring(err.message, 'progress_fn must be empty or a function handle');
    end
end

function testNumericalFailureIsOnlyANumericalFailure(testCase)
    testCase.verifyTrue(numerical_failure(MException('optim:fminusub:UsrObjUndefAtX0', 'x')));
    testCase.verifyTrue(numerical_failure(MException('MATLAB:posdef', 'x')));
    for id = {'MATLAB:lsqnonneg:NonDoubleInput', 'MATLAB:mixedClasses', ...
            'DRTtools:OperationCancelled', 'MATLAB:badsubscript'}
        testCase.verifyFalse(numerical_failure(MException(id{1}, 'x')), id{1});
    end
end

function testWrongTypesAndComplexValuesNameTheArgument(testCase)
    f = testCase.TestData.freq;
    Z = testCase.TestData.Z;
    tau = logspace(-4, 1, 11).';
    x = ones(11, 1);
    fit = fit_drt(f, Z, struct('lambda', 0.1));
    % {call, identifier, text the message must contain}
    cases = {
        @() fit_drt(f, Z, struct('lambda', 1i)), 'InvalidFitOptions', 'lambda must be'
        @() fit_drt(f, Z, struct('coeff_value', 0.5i)), 'InvalidEpsilon', 'coeff_value must be'
        @() fit_drt(f, Z, struct('shape_control', [])), 'UnexpectedShapeControl', 'shape_control must be text'
        @() fit_drt(f, Z, struct('rbf_type', 1)), 'UnexpectedRBF', 'rbf_type must be text'
        @() fit_drt(f, Z, struct('tau_grid', true)), 'InvalidTauGridPolicy', 'tau_grid must be'
        @() fit_drt(f, Z, struct('tau_grid', tau*(1 + 1i))), 'InvalidEpsilonGrid', 'tau_grid must hold real'
        @() make_tau_grid(f, struct('mode', 3)), 'InvalidTauGridPolicy', 'mode must be text'
        @() fit_bht(f, Z, struct('coeff_value', 0.5i)), 'InvalidEpsilon', 'coeff_value must be'
        @() fit_bht(f, Z, struct('progress_fn', 'abc')), 'InvalidBHTOptions', 'progress_fn must be'
        @() select_lambda_cv(f, Z, struct(), struct('progress_fn', 'abc')), 'InvalidSelectionOptions', 'progress_fn must be'
        @() select_lambda_cv(f, Z, struct(), struct('rho_grid', [0.1 1i])), 'InvalidSelectionOptions', 'rho_grid must be'
        @() select_lambda_cv(f, Z, struct(), struct('fold_count', 5 + 1i)), 'InvalidSelectionOptions', 'fold_count must be'
        @() select_lambda_cv(f, Z, struct(), struct('penalty_orders', 1i)), 'InvalidSelectionOptions', 'penalty_orders must be'
        @() sample_drt_posterior(struct()), 'InvalidSamplingOptions', 'fit must be a result struct of fit_drt'
        @() sample_drt_posterior(fit, struct('total_draws', 4000, 'progress_fn', 'abc')), 'InvalidSamplingOptions', 'progress_fn must be'
        @() compute_epsilon(tau, 0.5i, 'Gaussian', 'FWHM Coefficient'), 'InvalidEpsilon', 'coeff must be'
        @() fit_gaussian_peaks(fit.tau_fine, fit.gamma_fine, 1, struct('max_iterations', 1.5)), 'InvalidOptions', 'max_iterations must be a positive integer'
        @() assemble_penalty(tau, 1, 'Gaussian', true), 'InvalidPenaltyOrder', 'order must be'
        @() map_array_to_gamma(-tau, tau, x, 1, 'Gaussian'), 'InvalidDRTCoefficients', 'tau_eval must hold real'
        @() map_array_to_gamma(tau, -tau, x, 1, 'Gaussian'), 'InvalidDRTCoefficients', 'tau_basis must hold real'
        @() map_array_to_gamma(tau, tau, x, 1i, 'Gaussian'), 'InvalidDRTCoefficients', 'epsilon must be'
        @() drt_display(tau, x(1:10).', 1), 'InvalidDRTType', 'tau and gamma must hold one value'
        };
    for k = 1:size(cases, 1)
        err = caught(cases{k, 1});
        label = sprintf('case %d: %s', k, func2str(cases{k, 1}));
        testCase.verifyEqual(err.identifier, ['DRTtools:' cases{k, 2}], label);
        testCase.verifySubstring(err.message, cases{k, 3}, label);
    end
end

function err = caught(fn)
    err = MException('DRTtools:None', 'no error');
    try
        fn();
    catch err
    end
end
