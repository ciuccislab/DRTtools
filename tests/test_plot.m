function tests = test_plot
%TEST_PLOT drttools_plot from scripts: data in any order, checks, constant data,
%   the axis labels and the impedance unit (also of drt_display).
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    % Noisy ZARC (31 points, 1 % noise); the fit and the BHT result are
    % sorted by descending frequency whatever the order of the data.
    [freq, Z] = make_zarc_data(4);
    noise = RandStream('twister', 'Seed', 7);
    Z = Z + 0.01*abs(Z).*complex(randn(noise, size(Z)), randn(noise, size(Z)));
    state = warning('off');
    restore = onCleanup(@() warning(state));
    testCase.TestData.freq = freq;
    testCase.TestData.Z = Z;
    testCase.TestData.fit = fit_drt(flipud(freq), flipud(Z), struct('lambda', 1e-3));
    testCase.TestData.bht = fit_bht(flipud(freq), flipud(Z), struct('num_mc_samples', 200, 'seed', 3));
    testCase.TestData.fig = figure('Visible', 'off');
    testCase.TestData.ax = axes(testCase.TestData.fig);
end

function teardownOnce(testCase)
    close(testCase.TestData.fig);
end

% Data views: each with its transform of Z
function views = data_views()

    views = {'re', @real; 'im', @(z) -imag(z); 'magnitude', @abs; ...
        'phase', @(z) rad2deg(angle(z))};
end

% Data in ascending and in shuffled order
function orders = data_orders(testCase)

    n = numel(testCase.TestData.freq);
    orders = {'ascending', (n:-1:1)'; 'shuffled', randperm(RandStream('twister', 'Seed', 11), n)'};
end

% Y of a line drawn at frequencies X equals SERIES at those frequencies of
% the result (frequencies F_RESULT); every frequency of the result once.
function verify_at_frequencies(testCase, line, f_result, series, name)

    [found, at] = ismember(line.XData(:), f_result);
    verifyTrue(testCase, all(found), name);
    verifyEqual(testCase, sort(at), (1:numel(f_result))', name);
    verifyEqual(testCase, line.YData(:), series(at(found)), 'AbsTol', 1e-12, name);
end

function testDataAsGivenModelAndResidualsAtTheirFrequencies(testCase)
    d = testCase.TestData;
    ax = d.ax;
    fit = d.fit;
    bht = d.bht;
    views = data_views();
    orders = data_orders(testCase);
    for o = 1:size(orders, 1)
        [order, perm] = orders{o, :};
        data = struct('freq', d.freq(perm), 'Z', d.Z(perm));
        for v = 1:size(views, 1)
            [view, transform] = views{v, :};
            name = [order ' ' view];
            drttools_plot(setfield(data, 'fit', fit), ax, view); %#ok<SFLD> inline copy with one field changed
            items = ax.Legend.PlotChildren;
            verify_at_frequencies(testCase, items(2), fit.freq, transform(fit.Z_fit), [name ' fit']);

            drttools_plot(setfield(data, 'bht', bht), ax, view); %#ok<SFLD> inline copy with one field changed
            items = ax.Legend.PlotChildren;
            verify_at_frequencies(testCase, items(2), bht.freq, ...
                transform(bht.mu_Z_re + 1i*bht.mu_Z_im), [name ' bht Z_mu']);
            verify_at_frequencies(testCase, items(3), bht.freq, ...
                transform(bht.mu_Z_H_re_agm + 1i*bht.mu_Z_H_im_agm), [name ' bht Z_H']);
            if any(strcmp(view, {'re', 'im'}))
                % band: lower edge over the frequencies, then the upper edge back
                band = items(4);
                centre = transform(bht.mu_Z_H_re_agm + 1i*bht.mu_Z_H_im_agm);
                width = 3*bht.(['band_' view '_agm']);
                verifyEqual(testCase, band.XData(:), [bht.freq; flipud(bht.freq)], [name ' band']);
                verifyEqual(testCase, band.YData(:), [centre - width; flipud(centre + width)], ...
                    'AbsTol', 1e-12, [name ' band']);
            end
        end
        for part = {'re', 'im'}
            name = [order ' residual_' part{1}];
            if strcmp(part{1}, 're')
                take = @real;
            else
                take = @imag;
            end
            drttools_plot(setfield(data, 'fit', fit), ax, ['residual_' part{1}]); %#ok<SFLD> inline copy with one field changed
            markers = findobj(ax, 'Type', 'line', 'Marker', 'o');
            verify_at_frequencies(testCase, markers, fit.freq, take(fit.residual), [name ' fit']);
            drttools_plot(setfield(data, 'bht', bht), ax, ['residual_' part{1}]); %#ok<SFLD> inline copy with one field changed
            markers = findobj(ax, 'Type', 'line', 'Marker', 'o');
            verify_at_frequencies(testCase, markers, bht.freq, bht.(['res_H_' part{1}]), [name ' bht']);
        end
        % the measured points are the data as given
        [f, Z] = deal(data.freq, data.Z);
        result = setfield(data, 'fit', fit); %#ok<SFLD> inline copy with one field changed
        drttools_plot(result, ax, 'nyquist');
        markers = findobj(ax, 'Type', 'line', 'Marker', 'o');
        verifyEqual(testCase, [markers.XData(:), markers.YData(:)], [real(Z), -imag(Z)], [order ' nyquist']);
        drttools_plot(result, ax, 're');
        markers = findobj(ax, 'Type', 'line', 'Marker', 'o');
        verifyEqual(testCase, [markers.XData(:), markers.YData(:)], [f, real(Z)], [order ' re']);
    end
end

function testConstantSpectrumDrawsInEveryView(testCase)
    % The model of a constant spectrum differs from it by round-off only.
    ax = testCase.TestData.ax;
    f = logspace(5, -1, 31).';
    Z = complex(5*ones(31, 1), 0);
    state = warning('off');
    restore = onCleanup(@() warning(state));
    result = struct('freq', f, 'Z', Z, 'fit', fit_drt(f, Z, struct('lambda', 1e-3)));
    for view = {'nyquist', 'magnitude', 'phase', 're', 'im', 'residual_re', 'residual_im'}
        drttools_plot(result, ax, view{1});
        verifyNotEmpty(testCase, findobj(ax, 'Type', 'line'), view{1});
    end
    drttools_plot(result, ax, 'nyquist');
    verifyGreaterThan(testCase, diff(ax.XLim), 0);
    verifyTrue(testCase, ax.XLim(1) <= 5 && 5 <= ax.XLim(2));
    for type = 1:6
        drttools_plot(result, ax, 'drt', type);
        verifyNotEmpty(testCase, findobj(ax, 'Type', 'line'), sprintf('drt %d', type));
    end
end

function testInconsistentDataRefused(testCase)
    d = testCase.TestData;
    ax = d.ax;
    drttools_plot(struct('freq', d.freq, 'Z', d.Z, 'fit', d.fit), ax, 're');
    before = ax.Children;
    shorter = struct('freq', d.freq(2:end), 'Z', d.Z(2:end));
    shorter_fit = setfield(shorter, 'fit', d.fit); %#ok<SFLD> inline copy with one field changed
    shorter_bht = setfield(shorter, 'bht', d.bht); %#ok<SFLD> inline copy with one field changed
    for view = {'nyquist', 're', 'residual_re', 'drt'}
        verifyError(testCase, @() drttools_plot(shorter_fit, ax, view{1}), 'DRTtools:InvalidPlotData', view{1});
        verifyError(testCase, @() drttools_plot(shorter_bht, ax, view{1}), 'DRTtools:InvalidPlotData', view{1});
    end
    other = struct('freq', 2*d.freq, 'Z', d.Z, 'fit', d.fit);
    verifyError(testCase, @() drttools_plot(other, ax, 're'), 'DRTtools:InvalidPlotData');
    mismatched = struct('freq', d.freq, 'Z', d.Z(2:end));
    verifyError(testCase, @() drttools_plot(mismatched, ax, 'nyquist'), 'DRTtools:InvalidPlotData');
    verifyEqual(testCase, ax.Children, before);
end

function testInvalidDrtTypeLeavesTheAxes(testCase)
    d = testCase.TestData;
    ax = d.ax;
    result = struct('freq', d.freq, 'Z', d.Z, 'fit', d.fit);
    for held = {'on', 'off'}
        drttools_plot(result, ax, 're');
        hold(ax, held{1});
        before = ax.Children;
        verifyError(testCase, @() drttools_plot(result, ax, 'drt', 7), 'DRTtools:InvalidDRTType');
        verifyError(testCase, @() drttools_plot(result, ax, 'bode'), 'DRTtools:UnknownOption');
        verifyEqual(testCase, ax.Children, before, held{1});
        verifyEqual(testCase, ishold(ax), strcmp(held{1}, 'on'), held{1});
        drttools_plot(result, ax, 'nyquist');
        verifyEqual(testCase, ishold(ax), strcmp(held{1}, 'on'), held{1});
    end
    hold(ax, 'off');
end

% Views, results and the axis labels of 2.1.5 (as written, before the
% label macros are replaced), for the label tests.
function cases = label_cases(testCase)

    d = testCase.TestData;
    data = struct('freq', d.freq, 'Z', d.Z);
    with_fit = setfield(data, 'fit', d.fit); %#ok<SFLD> inline copy with one field added
    with_bht = setfield(data, 'bht', d.bht); %#ok<SFLD> inline copy with one field added
    cross = with_fit;
    cross.fit.data_used = 'Re Data';
    f_obs = '{\itf}_{obs} / Hz';
    if d.bht.inductance
        bht_im = '(\omega{\itL}_{0} + {\itZ}\dprime_{H} \minus {\itZ}\dprime_{exp}) / \Omega';
    else
        bht_im = '({\itZ}\dprime_{H} \minus {\itZ}\dprime_{exp}) / \Omega';
    end
    cases = { ...
        'nyquist', data, 1, '{\itZ}\prime / \Omega', '\minus{\itZ}\dprime / \Omega'; ...
        'nyquist', with_bht, 1, '{\itZ}\prime / \Omega', '\minus{\itZ}\dprime / \Omega'; ...
        'magnitude', with_fit, 1, f_obs, '|{\itZ}| / \Omega'; ...
        'phase', with_fit, 1, f_obs, 'arg {\itZ} / \degsign'; ...
        're', with_bht, 1, f_obs, '{\itZ}\prime / \Omega'; ...
        'im', with_fit, 1, f_obs, '\minus{\itZ}\dprime / \Omega'; ...
        'residual_re', with_fit, 1, f_obs, '({\itZ}\prime_{model} \minus {\itZ}\prime_{exp}) / \Omega'; ...
        'residual_im', with_fit, 1, f_obs, '({\itZ}\dprime_{model} \minus {\itZ}\dprime_{exp}) / \Omega'; ...
        'residual_im', cross, 1, f_obs, ['({\itZ}\dprime_{cross} \minus {\itZ}\dprime_{exp}) / \Omega ' ...
            '(cross-prediction; {\itL} not identified)']; ...
        'residual_re', with_bht, 1, f_obs, '({\itR}_{\infty} + {\itZ}\prime_{H} \minus {\itZ}\prime_{exp}) / \Omega'; ...
        'residual_im', with_bht, 1, f_obs, bht_im; ...
        'scores', with_bht, 1, '', 'Score / %'};
    gamma_label = '\gamma(ln \tau) / \Omega';
    drt = { ...
        '\tau / s', gamma_label; ...
        '{\itf}_{char} / Hz', gamma_label; ...
        '\tau / s', '{\itg}_{\tau}(\tau) / (\Omega s^{\minus1})'; ...
        '{\itf}_{char} / Hz', '{\itg}_{f}({\itf}_{char}) / (\Omega Hz^{\minus1})'; ...
        '\tau^{\minus1} / s^{\minus1}', gamma_label; ...
        '\tau^{\minus1} / s^{\minus1}', '{\itg}_{1/\tau}(\tau^{\minus1}) / (\Omega s)'};
    for type = 1:6
        cases(end+1, :) = {'drt', with_fit, type, drt{type, :}}; %#ok<AGROW> six types
        cases(end+1, :) = {'drt', with_bht, type, drt{type, :}}; %#ok<AGROW> six types
    end
end

% The label macros as the characters drawn.
function text = drawn(text)

    macros = {'\minus', char(8722); '\dprime', char(8243); '\prime', char(8242); '\degsign', char(176)};
    for k = 1:size(macros, 1)
        text = strrep(text, macros{k, 1}, macros{k, 2});
    end
end

% X label, Y label and legend entries of the axes.
function labels = drawn_labels(ax)

    entries = {};
    if ~isempty(ax.Legend)
        entries = ax.Legend.String;
    end
    labels = {ax.XLabel.String, ax.YLabel.String, entries};
end

function testDefaultLabelsAreThoseOf215(testCase)
    % Without an impedance unit (no option, no import_info, or an
    % import_info in ohm) every label is that of 2.1.5, character for
    % character; legends do not name the unit.
    ax = testCase.TestData.ax;
    cases = label_cases(testCase);
    ohm = char(937);
    for k = 1:size(cases, 1)
        [view, result, type, x_label, y_label] = cases{k, :};
        name = sprintf('%s %d (case %d)', view, type, k);
        drttools_plot(result, ax, view, type);
        default = drawn_labels(ax);
        verifyEqual(testCase, default(1:2), drawn({x_label, y_label}), name);
        calls = {{type, struct()}, {type, struct('impedance_unit', [])}, ...
            {type, struct('impedance_unit', ohm)}, {type, struct('impedance_unit', 'Ohm')}};
        if type == 1
            calls{end+1} = {struct('impedance_unit', '')}; %#ok<AGROW> a few call forms
        end
        for c = 1:numel(calls)
            drttools_plot(result, ax, view, calls{c}{:});
            verifyEqual(testCase, drawn_labels(ax), default, sprintf('%s, call form %d', name, c));
        end
        result.import_info = struct('impedance_unit', ohm, 'impedance_unit_source', '');
        drttools_plot(result, ax, view, type);
        verifyEqual(testCase, drawn_labels(ax), default, [name ', import_info in ohm']);
    end
end

function testAreaSpecificUnitInEveryLabel(testCase)
    % With an area-specific unit, from the option or from the import_info
    % of the result, every label that names ohm names that unit; the
    % legends, the other labels and the data drawn do not change. The
    % option wins over import_info.
    ax = testCase.TestData.ax;
    cases = label_cases(testCase);
    ohm = char(937);
    area = [ohm ' cm' char(178)];
    for k = 1:size(cases, 1)
        [view, result, type, x_label, y_label] = cases{k, :};
        name = sprintf('%s %d (case %d)', view, type, k);
        drttools_plot(result, ax, view, type);
        default = drawn_labels(ax);
        lines = findobj(ax, 'Type', 'line');
        data = {get(lines, 'XData'), get(lines, 'YData')};
        expected = [strrep(drawn({x_label, y_label}), '\Omega', '\Omega cm^{2}'), default(3)];
        drttools_plot(result, ax, view, type, struct('impedance_unit', area));
        verifyEqual(testCase, drawn_labels(ax), expected, [name ', option']);
        lines = findobj(ax, 'Type', 'line');
        verifyEqual(testCase, {get(lines, 'XData'), get(lines, 'YData')}, data, [name ', data']);
        with_info = result;
        with_info.import_info = struct('impedance_unit', area, 'impedance_unit_source', '');
        drttools_plot(with_info, ax, view, type);
        verifyEqual(testCase, drawn_labels(ax), expected, [name ', import_info']);
        drttools_plot(with_info, ax, view, type, struct('impedance_unit', ohm));
        verifyEqual(testCase, drawn_labels(ax), default, [name ', option over import_info']);
    end
    % other spellings of the same unit, and the other areas
    result = cases{1, 2};
    for spelling = {'Ohm cm^2', 'ohm*cm2', [ohm 'cm' char(178)], "Ohm cm^2"}
        drttools_plot(result, ax, 'nyquist', struct('impedance_unit', spelling{1}));
        verifyEqual(testCase, ax.XLabel.String, ['{\itZ}' char(8242) ' / \Omega cm^{2}'], char(spelling{1}));
    end
    for other = {'mm', 'm'}
        drttools_plot(result, ax, 'magnitude', struct('impedance_unit', [ohm ' ' other{1} char(178)]));
        verifyEqual(testCase, ax.YLabel.String, ['|{\itZ}| / \Omega ' other{1} '^{2}'], other{1});
    end
end

function testInvalidImpedanceUnitLeavesTheAxes(testCase)
    % Units that read_eis_file never returns (a prefix, no ohm, not text)
    % and unknown options are refused before the axes change.
    d = testCase.TestData;
    ax = d.ax;
    result = struct('freq', d.freq, 'Z', d.Z, 'fit', d.fit);
    drttools_plot(result, ax, 're');
    before = ax.Children;
    for unit = {['m' char(937)], 'V', 'Ohm/cm^2', 3, {char(937)}}
        verifyError(testCase, @() drttools_plot(result, ax, 'nyquist', struct('impedance_unit', unit(1))), ...
            'DRTtools:InvalidOptions');
        verifyError(testCase, @() drttools_plot(result, ax, 'drt', 2, struct('impedance_unit', unit(1))), ...
            'DRTtools:InvalidOptions');
        verifyError(testCase, @() drt_display(d.fit.tau_fine, d.fit.gamma_fine, 1, ...
            struct('impedance_unit', unit(1))), 'DRTtools:InvalidOptions');
    end
    bad_info = setfield(result, 'import_info', struct('impedance_unit', 'V')); %#ok<SFLD> inline copy with one field added
    verifyError(testCase, @() drttools_plot(bad_info, ax, 'nyquist'), 'DRTtools:InvalidOptions');
    verifyError(testCase, @() drttools_plot(result, ax, 'nyquist', struct('unit', 'V')), ...
        'DRTtools:UnknownOption');
    verifyError(testCase, @() drt_display(1, 1, 1, struct('unit', 'V')), 'DRTtools:UnknownOption');
    verifyEqual(testCase, ax.Children, before);
end

function testDrtDisplayUnit(testCase)
    % drt_display: without a unit (or in ohm) the labels of 2.1.5; with an
    % area-specific unit the labels name it; X and Y never change.
    fit = testCase.TestData.fit;
    tau = fit.tau_fine;
    gamma = fit.gamma_fine;
    gamma_label = '\gamma(ln \tau) / \Omega';
    labels_215 = { ...
        '\tau / s', gamma_label; ...
        '{\itf}_{char} / Hz', gamma_label; ...
        '\tau / s', '{\itg}_{\tau}(\tau) / (\Omega s^{\minus1})'; ...
        '{\itf}_{char} / Hz', '{\itg}_{f}({\itf}_{char}) / (\Omega Hz^{\minus1})'; ...
        '\tau^{\minus1} / s^{\minus1}', gamma_label; ...
        '\tau^{\minus1} / s^{\minus1}', '{\itg}_{1/\tau}(\tau^{\minus1}) / (\Omega s)'};
    ohm = char(937);
    for type = 1:6
        [x, y, labels] = drt_display(tau, gamma, type);
        verifyEqual(testCase, labels, labels_215(type, :), sprintf('type %d', type));
        for unit = {[], '', ohm, 'ohm'}
            [x_u, y_u, labels_u] = drt_display(tau, gamma, type, struct('impedance_unit', unit(1)));
            verifyEqual(testCase, {x_u, y_u, labels_u}, {x, y, labels}, sprintf('type %d', type));
        end
        [x_a, y_a, labels_a] = drt_display(tau, gamma, type, ...
            struct('impedance_unit', [ohm ' cm' char(178)]));
        verifyEqual(testCase, {x_a, y_a}, {x, y}, sprintf('type %d', type));
        verifyEqual(testCase, labels_a, strrep(labels_215(type, :), '\Omega', '\Omega cm^{2}'), ...
            sprintf('type %d', type));
    end
end
