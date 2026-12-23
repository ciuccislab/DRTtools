function tests = test_gui_smoke
%TEST_GUI_SMOKE Drive the GUI headless through its GUIDE callbacks: import,
%   the simple, Bayesian, BHT and peak runs, every view and DRT type, the
%   count limits, number fields that refuse a decimal comma, complex and
%   hexadecimal text, untouched rounded fields that change nothing, stale and
%   failed runs, Discard Inductive Data and the Peak Count, the exports,
%   automatic selection,
%   the tau-grid row, the Imaginary Column menu, a DRT export refused on
%   import, a cancelled run, a window closed during a run, a resized window,
%   DRTtools called again, the grid notes and the extend button for the
%   fast-gap case C10 of the Boundary-20 fixtures, and the selection of
%   lambda before a Bayesian extend & refit in an automatic mode (C17).
    tests = functiontests(localfunctions);
end


function setup(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    file = fullfile(root, 'import file samples', 'synthetic', 'quickstart_two_rc.csv');
    % the .fig stores the panel ShadowColor, which current MATLAB ignores
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
        'MATLAB:Uipanel:UnsupportedProperty'));
    % GUIDE reuses a running instance. Never import into a user's session.
    existing = findall(groot, 'Type', 'figure');
    testCase.addTeardown(@() delete(new_figures(existing)));
    fig = DRTtools;
    assertFalse(testCase, any(existing == fig), ...
        'Save your work and close the open DRTtools window before running GUI tests.');
    callback(fig, 'import_file', fig, file);
    [freq, Z] = read_eis_file(file);
    [freq, Z] = validate_eis(freq, Z);
    testCase.TestData = struct('fig', fig, 'file', file, 'freq', freq, 'Z', Z, ...
        'existing', existing, ...
        'folder', testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture).Folder);
end


function figs = new_figures(existing, varargin)
    figs = findall(groot, 'Type', 'figure', varargin{:});
    figs = setdiff(figs, existing(isgraphics(existing)));
end


function figs = suite_figures(testCase, varargin)
    figs = new_figures(testCase.TestData.existing, varargin{:});
end


function verify_png(testCase, filename)
    % Decode the entire image so truncated or blank exports cannot pass.
    assertTrue(testCase, isfile(filename));
    pixels = imread(filename);
    verifyGreaterThan(testCase, min(size(pixels, 1), size(pixels, 2)), 1);
    verifyTrue(testCase, any(pixels ~= pixels(1, 1, :), 'all'), filename);
end


function testStartupAndImport(testCase)
    h = guidata(testCase.TestData.fig);
    kernels = drt_kernels();
    verifyEqual(testCase, get(h.dis_button, 'String'), {kernels.name}');
    verifyNumElements(testCase, get(h.DRT_type, 'String'), 6);
    verifyEqual(testCase, str2double(get(h.sample_number, 'String')), 20000);
    verifyEqual(testCase, get(h.derivative, 'String'), {'0th-order'; '1st-order'; '2nd-order'});
    % the title names the version of the VERSION file
    root = fileparts(fileparts(mfilename('fullpath')));
    verifyEqual(testCase, get(testCase.TestData.fig, 'Name'), ...
        ['DRTtools ' strtrim(fileread(fullfile(root, 'VERSION')))]);
    % the Imaginary Column menu stands at Auto, and the import used it
    verifyEqual(testCase, get(h.imaginary_convention, 'String'), {'Auto (from header)'; ...
        'Z'''' (signed)'; '-Z'''' (positive Nyquist convention)'});
    verifyEqual(testCase, get(h.imaginary_convention, 'Value'), 1);
    verifyEqual(testCase, get(h.imaginary_convention_label, 'String'), 'Imaginary Column');
    verifyEqual(testCase, h.import_info.imaginary_convention, 'signed_Z_double_prime');

    % the measured data are drawn, and only the data views are enabled
    line = findobj(h.axes_panel_drt, 'Type', 'line');
    verifyEqual(testCase, line.XData(:), real(testCase.TestData.Z));
    verifyEqual(testCase, line.YData(:), -imag(testCase.TestData.Z));
    verify_enabled(testCase, h, true, false);
    verifySubstring(testCase, get(h.selection_status, 'String'), ...
        'Imported quickstart_two_rc.csv: 21 frequencies');
    for view = {'Magnitude_Callback', 'Phase_Callback', 'Re_data_Callback', 'Im_data_Callback'}
        callback(testCase.TestData.fig, view{1}, testCase.TestData.fig);
        line = findobj(h.axes_panel_drt, 'Type', 'line');
        verifyEqual(testCase, line.XData(:), testCase.TestData.freq);
    end

    % the C0 Matern basis has no 2nd-order penalty
    set(h.dis_button, 'Value', find(strcmp({kernels.name}, 'C0 Matern')));
    callback(testCase.TestData.fig, 'dis_button_Callback', h.dis_button);
    verifyEqual(testCase, get(h.derivative, 'String'), {'0th-order'; '1st-order'});
    verifyEqual(testCase, popup(h.derivative), '1st-order');
end


function testLayoutAndTheme(testCase)
    % Labels, cards, tabs and their colours
    fig = testCase.TestData.fig;
    h = guidata(fig);
    labels = {'text5', 'Data File'; 'imaginary_convention_label', 'Imaginary Column'; ...
        'text47', 'DRT Type'; 'text2', 'Discretization'; ...
        'text9', 'Fitted Data'; 'text37', 'Inductance'; 'text23', 'Derivative Order'; ...
        'text30', ['Regularization (' char(955) ')']; 'text43', 'Bayesian Samples'; ...
        'text32', 'Shape Control'; 'text1', 'Shape Value'; 'text40', 'Simple DRT'; ...
        'text42', 'Bayesian DRT'; 'text45', 'Hilbert Transform'; 'text48', 'Peak Count'; ...
        'text49', 'Peak Fit'; 'text31', 'DRT Results'; 'text46', 'EIS Fit'; 'text8', 'Figure'};
    for k = 1:size(labels, 1)
        verifyEqual(testCase, get(h.(labels{k, 1}), 'String'), labels{k, 2});
    end
    % card titles and positions in cm; the Imaginary Column row is the
    % first row below Data File. The settings column is 9.9 cm wide where
    % the menu entries fit and wider otherwise; the plot card and the tabs
    % start 0.25 cm to its right.
    column = sidebar_width(fig);
    verifyGreaterThanOrEqual(testCase, column, 9.9 - 1e-9);
    widest = widest_sidebar_entry(fig);
    if widest + 0.85 <= 5.9
        verifyEqual(testCase, column, 9.9, 'AbsTol', 1e-9);
    else
        verifyEqual(testCase, column, 3.6 + widest + 0.85 + 0.4, 'AbsTol', 0.01);
    end
    % Reference positions apply to the full-size .fig. A constrained
    % MATLAB Online window still has to fit all controls and the plot.
    window = get(fig, 'Position');
    compact = window(3) < column + 1.05 + 21.65 || window(4) < 20.5;
    cards = {'uipanel1', 'Settings', [0.4, 12.57, column, 7.59]; ...
        'RBF_option', 'RBF Options', [0.4, 9.90, column, 2.42]; ...
        'uipanel7', 'Run', [0.4, 6.49, column, 3.16]; ...
        'uipanel13', 'Peak Analysis', [0.4, 3.81, column, 2.42]; ...
        'uipanel4', 'Export', [0.4, 0.4, column, 3.16]; ...
        'panel_drt', '', [0.65 + column, 0.4, 21.7, 18.8]};
    for k = 1:size(cards, 1)
        card = h.(cards{k, 1});
        verifyEqual(testCase, get(card, 'Title'), cards{k, 2});
        if compact
            p = get(card, 'Position');
            verifyEqual(testCase, p(1), cards{k, 3}(1), 'AbsTol', 0.05);
            verifyGreaterThan(testCase, p(3:4), [0, 0]);
            verifyLessThanOrEqual(testCase, p(1:2) + p(3:4), window(3:4) + 0.05);
        else
            verifyEqual(testCase, get(card, 'Position'), cards{k, 3}, 'AbsTol', 0.05);
        end
        verifyEqual(testCase, get(card, 'BackgroundColor'), [1, 1, 1]);
    end
    rows = cellfun(@(tag) get(h.(tag), 'Position'), {'pushbutton19', 'imaginary_convention', ...
        'DRT_type'}, 'UniformOutput', false);
    verifyEqual(testCase, rows{1}(2) - rows{2}(2), rows{2}(2) - rows{3}(2), 'AbsTol', 1e-9);
    verifyEqual(testCase, get(h.imaginary_convention, 'Parent'), h.uipanel1);
    tabs = {'EIS_data', 'EIS Data'; 'pushbutton34', 'Magnitude'; 'pushbutton35', 'Phase'; ...
        'pushbutton29', 'Re Part'; 'pushbutton30', 'Im Part'; 'pushbutton32', 'Residual-Re'; ...
        'pushbutton33', 'Residual-Im'; 'deconvolved_DRT', 'DRT'; 'pushbutton36', 'EIS Scores'};
    for k = 1:size(tabs, 1)
        tab = h.(tabs{k, 1});
        verifyEqual(testCase, get(tab, 'String'), tabs{k, 2});
        position = get(tab, 'Position');
        if compact
            verifyGreaterThanOrEqual(testCase, position(3), 2.29);
            verifyEqual(testCase, position(4), 0.75, 'AbsTol', 0.05);
            verifyGreaterThan(testCase, position(2), sum(h.panel_drt.Position([2 4])));
        else
            verifyEqual(testCase, position([2, 4]), [19.4, 0.75], 'AbsTol', 0.05);
            verifyEqual(testCase, position(1), 0.65 + column + (k - 1)*2.42, 'AbsTol', 0.05);
        end
        verifyEqual(testCase, get(tab, 'BackgroundColor'), [0.89, 0.905, 0.925]);
    end
    % filled accent Import and Start buttons, plain Export and Save buttons
    for tag = {'pushbutton19', 'regularization_button', 'pushbutton27', 'pushbutton31', 'pushbutton37'}
        verifyEqual(testCase, get(h.(tag{1}), 'BackgroundColor'), [0, 0.42, 0.76]);
        verifyEqual(testCase, get(h.(tag{1}), 'ForegroundColor'), [1, 1, 1]);
    end
    for tag = {'pushbutton21', 'pushbutton28', 'Save_butt'}
        verifyEqual(testCase, get(h.(tag{1}), 'BackgroundColor'), [0.96, 0.965, 0.975]);
    end
    verifyEqual(testCase, get(fig, 'Color'), [0.937, 0.945, 0.957]);
    if compact
        verify_layout_fits(testCase, fig, []);
        for obj = [h.tau_grid_info, h.running_signal, h.operation_progress, h.operation_cancel]
            verifyGreaterThan(testCase, obj.Position(3:4), [0, 0], obj.Tag);
        end
        frame = h.axes_panel_drt.Position;
        verifyGreaterThan(testCase, frame, [0 0 0.4 0.2]);
        verifyLessThan(testCase, sum(frame([2 4])), h.operation_progress.Position(2));
    else
        verifyEqual(testCase, h.axes_panel_drt.Position([2, 4]), [0.115, 0.715], 'AbsTol', 0.002);
    end
    % no popup entry is cut off: each fits its control, arrow included
    for tag = {'DRT_type', 'dis_button', 'plot_pop', 'inductance', 'derivative', 'shape', ...
            'selection_mode', 'tau_grid_mode', 'imaginary_convention'}
        control = h.(tag{1});
        entries = get(control, 'String');
        position = getpixelposition(control);
        for k = 1:numel(entries)
            probe = uicontrol(get(control, 'Parent'), 'Style', 'text', 'Visible', 'off', ...
                'Units', 'pixels', 'FontName', get(control, 'FontName'), ...
                'FontSize', get(control, 'FontSize'), 'String', entries{k});
            width = probe.Extent(3);
            delete(probe);
            verifyLessThan(testCase, width + 24, position(3), sprintf('%s: %s', tag{1}, entries{k}));
        end
    end
    verifyEqual(testCase, get(h.inductance, 'String'), {'Fitting w/o Inductance'; ...
        'Fitting with Inductance'; 'Discard Inductive Data'});
    verifyEqual(testCase, [h.axes_panel_drt.GridAlpha, h.axes_panel_drt.FontSize], [0.08, 13]);

    % screenshot for a manual check of the layout
    drawnow;
    file = fullfile(testCase.TestData.folder, 'DRTtools_layout.png');
    exportapp(fig, file);
    verify_png(testCase, file);
end


function testSettingsColumnFitsLongestEntry(testCase)
    % The settings column takes its width from its menu entries: with an
    % entry about twice as long as the longest one, the menus and the cards
    % widen, the plot card keeps its start-up size and the window grows.
    % The window is hidden, as in testWindowResize.
    fig = testCase.TestData.fig;
    h = guidata(fig);
    set(fig, 'Units', 'centimeters', 'Visible', 'off');
    plot_card = get(h.panel_drt, 'Position');
    heights = control_heights(fig);
    menu = h.imaginary_convention;
    entries = get(menu, 'String');
    long = [entries{end} ' ' entries{end}];
    set(menu, 'String', [entries; {long}]);
    callback(fig, 'figure_resized', fig);

    probe = uicontrol(get(menu, 'Parent'), 'Style', 'text', 'Visible', 'off', ...
        'Units', 'pixels', 'FontName', get(menu, 'FontName'), ...
        'FontSize', get(menu, 'FontSize'), 'String', long);
    width = probe.Extent(3);
    delete(probe);
    position = getpixelposition(menu);
    verifyGreaterThanOrEqual(testCase, position(3), width + 24);
    column = sidebar_width(fig);
    verifyGreaterThan(testCase, column, 9.9);
    for tag = {'RBF_option', 'uipanel7', 'uipanel13', 'uipanel4'}
        card = get(h.(tag{1}), 'Position');
        verifyEqual(testCase, card([1, 3]), [0.4, column], 'AbsTol', 1e-9, tag{1});
    end
    % every control of the column is as wide as the menu and ends in its card
    menu_position = get(menu, 'Position');
    for tag = {'pushbutton19', 'DRT_type', 'value', 'shape', 'regularization_button', ...
            'peak_num', 'Save_butt'}
        verifyEqual(testCase, get(h.(tag{1}), 'Position')*[0; 0; 1; 0], menu_position(3), ...
            'AbsTol', 1e-9, tag{1});
    end
    verifyLessThan(testCase, menu_position(1) + menu_position(3), column);
    % the plot card moves right and keeps its start-up size; the window
    % holds the column, the plot card, the gap and the two margins
    moved = get(h.panel_drt, 'Position');
    verifyEqual(testCase, moved, [0.65 + column, plot_card(2:4)], 'AbsTol', 0.05);
    window = get(fig, 'Position');
    verifyGreaterThanOrEqual(testCase, window(3), column + plot_card(3) + 1.05 - 0.05);
    verify_layout_fits(testCase, fig, heights);

    % a window narrower than that is set back to it
    resize(fig, [window(1:2), window(3) - 2, window(4)]);
    narrowed = get(fig, 'Position');
    verifyEqual(testCase, narrowed(3:4), window(3:4), 'AbsTol', 0.05);
    verifyEqual(testCase, get(h.panel_drt, 'Position'), moved, 'AbsTol', 0.05);
end


function testWindowResize(testCase)
    % The window resizes and maximizes: the sidebar cards keep their size
    % and stay at the top left, the plot card takes the rest, the controls
    % keep their height, and the start-up size is the minimum. The window is
    % hidden for the sizes, as the window manager fits a visible window to
    % the screen later and 1.5 x 1.3 times the start-up size can exceed it;
    % a hidden window gets no SizeChangedFcn, so resize calls it.
    fig = testCase.TestData.fig;
    h = guidata(fig);
    verifyEqual(testCase, char(get(fig, 'Resize')), 'on');
    verifySubstring(testCase, func2str(get(fig, 'SizeChangedFcn')), 'figure_resized');
    set(fig, 'Units', 'centimeters', 'Visible', 'off');
    initial = get(fig, 'Position');
    layout = layout_positions(fig);
    heights = control_heights(fig);
    cards = {'uipanel1', 'RBF_option', 'uipanel7', 'uipanel13', 'uipanel4'};
    sidebar = cell2mat(cellfun(@(tag) get(h.(tag), 'Position'), cards', 'UniformOutput', false));
    plot_card = get(h.panel_drt, 'Position');

    resize(fig, [initial(1:2), 1.5*initial(3), 1.3*initial(4)]);
    larger = get(fig, 'Position');
    verifyEqual(testCase, larger(3:4), [1.5, 1.3].*initial(3:4), 'AbsTol', 0.05);
    verify_plot_card(testCase, h, larger);
    verifyEqual(testCase, h.panel_drt.Position(1:2), plot_card(1:2), 'AbsTol', 0.05);
    for k = 1:numel(cards)
        position = get(h.(cards{k}), 'Position');
        verifyEqual(testCase, position([1, 3, 4]), sidebar(k, [1, 3, 4]), 'AbsTol', 1e-9, cards{k});
        % same distance from the top edge of the window
        verifyEqual(testCase, larger(4) - position(2), initial(4) - sidebar(k, 2), 'AbsTol', 0.05, cards{k});
    end
    % Across a change in row count the plot gets back the space freed
    % by the wrapped controls. Otherwise its margins stay fixed.
    frame = h.axes_panel_drt.Position.*repmat(h.panel_drt.Position(3:4), 1, 2);
    frame_start = layout(strcmp({layout.tag}, 'axes_panel_drt')).position;
    verifyGreaterThan(testCase, frame(3:4), frame_start(3:4));
    if (plot_card(3) < 21.4) == (h.panel_drt.Position(3) < 21.4)
        verifyEqual(testCase, frame(1:2), frame_start(1:2), 'AbsTol', 0.01);
        growth = h.panel_drt.Position(3:4) - plot_card(3:4);
        verifyEqual(testCase, frame(3:4), frame_start(3:4) + growth, 'AbsTol', 0.05);
    end
    verify_resize_controls(testCase, fig, plot_card, heights);

    % back to the start-up size: the start-up layout
    resize(fig, initial);
    verify_layout_positions(testCase, fig, layout, 0.01);

    % a size below the minimum ends at the minimum, in one or both directions
    for request = [0.6, 0.7; 1.2, 0.5]'
        resize(fig, [initial(1:2), request'.*initial(3:4)]);
        position = get(fig, 'Position');
        verifyEqual(testCase, position(3:4), max(request', 1).*initial(3:4), 'AbsTol', 0.05);
    end
    resize(fig, initial);
    verify_layout_positions(testCase, fig, layout, 0.01);

    % maximized (an error here fails the test); the window manager applies
    % it asynchronously, and under -batch on macOS sometimes takes it back,
    % so the layout is checked at whatever size results
    set(fig, 'Visible', 'on');
    set(fig, 'WindowState', 'maximized');
    drawnow;
    pause(1);
    drawnow;
    position = get(fig, 'Position');
    % The host owns the work area. A virtual desktop can report maximized
    % at the original size. Check the actual client area and its layout.
    % Growth of both axes was exercised by the explicit resize above.
    verifyGreaterThan(testCase, position(3:4), [sidebar_width(fig) + 1.05, 1.8]);
    verify_plot_card(testCase, h, position);
    verify_resize_controls(testCase, fig, plot_card, heights);
    fprintf('Maximized: WindowState %s, %.1f x %.1f cm\n', fig.WindowState, position(3:4));
    set(fig, 'WindowState', 'normal');
    drawnow;
end


function verify_plot_card(testCase, h, window)
    % The last tab is in the bottom row even when the strip wraps.
    width = window(3) - sidebar_width(h.figure1) - 1.05;
    height = h.pushbutton36.Position(2) - 0.25 - 0.4;
    verifyEqual(testCase, h.panel_drt.Position(3:4), [width height], 'AbsTol', 0.05);
    if width >= 21.4
        verifyEqual(testCase, height, window(4) - 1.8, 'AbsTol', 0.05);
    end
end


function verify_resize_controls(testCase, fig, initial_card, heights)
    h = guidata(fig);
    if (initial_card(3) < 21.4) ~= (h.panel_drt.Position(3) < 21.4)
        % Only controls in the plot card can change height when reflowing.
        controls = findall(fig, 'Type', 'uicontrol');
        inside = arrayfun(@(c) c.Parent == h.panel_drt, controls);
        actual = control_heights(fig);
        verifyTrue(testCase, all(actual(inside) > 0));
        verifyEqual(testCase, actual(~inside), heights(~inside), 'AbsTol', 0.5);
        heights = [];
    end
    verify_layout_fits(testCase, fig, heights);
end


function testResizeAroundSimpleRun(testCase)
    % Resizing between the import and a run, and with the result shown,
    % keeps the result, the plot, its legend and the views working
    fig = testCase.TestData.fig;
    set(fig, 'Units', 'centimeters');
    initial = get(fig, 'Position');
    wait_until(@() fig.FigureViewReady);   % as in testResizeDuringRun
    set(fig, 'Position', [initial(1:2), 1.2*initial(3), 1.1*initial(4)]);
    drawnow;
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'simple');
    fit = fit_drt(testCase.TestData.freq, testCase.TestData.Z);
    verifyEqual(testCase, h.result.fit.x, fit.x, 'AbsTol', 1e-12*max(abs(fit.x)));

    callback(fig, 'EIS_data_Callback', fig);
    ax = h.axes_panel_drt;
    model = findobj(ax, 'Type', 'line', 'LineStyle', '-');
    legend_text = ax.Legend.String;
    verifyEqual(testCase, legend_text, {'Measured', 'DRT model'});
    set(fig, 'Position', initial);
    drawnow;
    verifyTrue(testCase, isgraphics(ax.Legend));
    verifyEqual(testCase, ax.Legend.String, legend_text);
    verifyEqual(testCase, findobj(ax, 'Type', 'line', 'LineStyle', '-'), model);
    verifyEqual(testCase, model.XData(:) + 1i*model.YData(:), conj(h.result.fit.Z_fit));
    % the status line is wrapped again to the narrower window
    status = h.selection_status;
    verifySubstring(testCase, get(status, 'Tooltip'), 'DRT fit: Gaussian, 1st-order L2');
    verifyLessThanOrEqual(testCase, numel(textwrap(status, {get(status, 'String')})), 2);

    for v = 1:6
        verify_drt_view(testCase, fig, v, h.result.fit.tau_fine, h.result.fit.gamma_fine);
    end
    callback(fig, 'Residual_Re_Callback', fig);
    markers = findobj(ax, 'Type', 'line', 'Marker', 'o');
    verifyEqual(testCase, markers.YData(:), real(h.result.fit.residual));
    verify_exports(testCase, fig, h.result.fit, struct());
end


function testResizeDuringRun(testCase)
    % A resize while a Bayesian run is busy re-lays the window out without
    % an error and without stopping the run
    fig = testCase.TestData.fig;
    h = guidata(fig);
    set(h.sample_number, 'String', '4000');
    callback(fig, 'sample_number_Callback', h.sample_number);
    set(fig, 'Units', 'centimeters');
    initial = get(fig, 'Position');
    larger = [initial(1:2), 1.2*initial(3), 1.1*initial(4)];
    % a size set before the window is shown (FigureViewReady) is lost: the
    % window then opens at its start-up size
    wait_until(@() fig.FigureViewReady);
    resizer = timer('ExecutionMode', 'fixedSpacing', 'Period', 0.01, ...
        'TimerFcn', @(t, ~) resize_when_busy(t, h, larger));
    testCase.addTeardown(@() delete(resizer));
    start(resizer);
    callback(fig, 'bayesian_button_Callback', fig);   % an error here fails the test
    stop(resizer);
    verifyEqual(testCase, resizer.UserData, {'on', 'on'});   % resized while busy; the busy row stayed
    verifyEmpty(testCase, suite_figures(testCase, 'Name', 'Bayesian Sampling Failed'));
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'credit');
    verifyEqual(testCase, h.result.posterior.total_draws, 4000);
    verifySubstring(testCase, get(h.selection_status, 'String'), '4000 draws');
    verifyEqual(testCase, arrayfun(@(c) char(c.Visible), [h.operation_progress; h.running_signal; ...
        h.operation_cancel], 'UniformOutput', false), {'off'; 'off'; 'off'});
    % the window takes a new size asynchronously and first reports its old
    % size, so the run can end before it reports the new one
    wait_until(@() fig.Position(3) > initial(3) + 1);
    position = get(fig, 'Position');
    verifyGreaterThan(testCase, position(3), initial(3) + 1);
    verifyEqual(testCase, h.panel_drt.Position(3), position(3) - sidebar_width(fig) - 1.05, 'AbsTol', 0.05);
    verify_layout_fits(testCase, fig, control_heights(fig));
end


% Width in cm of the settings column, read from its first card.
function width = sidebar_width(fig)
    h = guidata(fig);
    card = h.uipanel1;
    units = get(card, 'Units');
    set(card, 'Units', 'centimeters');
    width = get(card, 'Position')*[0; 0; 1; 0];
    set(card, 'Units', units);
end


% Width in cm of the widest entry of the pop-up menus of the settings column.
function widest = widest_sidebar_entry(fig)
    h = guidata(fig);
    widest = 0;
    for tag = {'imaginary_convention', 'DRT_type', 'dis_button', 'plot_pop', 'inductance', ...
            'derivative', 'shape'}
        control = h.(tag{1});
        entries = cellstr(get(control, 'String'));
        for k = 1:numel(entries)
            probe = uicontrol(get(control, 'Parent'), 'Style', 'text', 'Visible', 'off', ...
                'Units', 'centimeters', 'FontName', get(control, 'FontName'), ...
                'FontSize', get(control, 'FontSize'), 'String', entries{k});
            widest = max(widest, probe.Extent(3));
            delete(probe);
        end
    end
end


% Set the window POSITION and run its SizeChangedFcn, as a hidden window
% does not.
function resize(fig, position)
    set(fig, 'Position', position);
    callback(fig, 'figure_resized', fig);
end


% Process events until CONDITION holds, for at most 30 s; a condition that
% never holds is reported by the check that follows.
function wait_until(condition)
    started = tic;
    drawnow;
    while ~condition() && toc(started) < 30
        pause(0.02);
        drawnow;
    end
end


% Resize the GUI once its busy row is shown; record that the run was still
% busy and the busy row still shown after the resize.
function resize_when_busy(t, h, position)
    if isempty(t.UserData) && h.operation_cancel.Visible
        set(h.figure1, 'Position', position);
        t.UserData = {char(h.operation_cancel.Visible), get(h.operation_cancel, 'Enable')};
    end
end


% Position in cm of every card, control and the axes, by tag; controls in
% normalized units are taken relative to the size of their card.
function layout = layout_positions(fig)
    objects = [findall(fig, 'Type', 'uipanel'); findall(fig, 'Type', 'uicontrol'); ...
        findall(fig, 'Type', 'axes')];
    layout = struct('tag', get(objects, 'Tag'), 'position', []);
    for k = 1:numel(objects)
        position = get(objects(k), 'Position');
        if strcmp(get(objects(k), 'Units'), 'normalized')
            parent = get(get(objects(k), 'Parent'), 'Position');
            position = position.*repmat(parent(3:4), 1, 2);
        end
        layout(k).position = position;
    end
end


function verify_layout_positions(testCase, fig, expected, tolerance)
    layout = layout_positions(fig);
    verifyEqual(testCase, {layout.tag}, {expected.tag});
    for k = 1:numel(layout)
        verifyEqual(testCase, layout(k).position, expected(k).position, 'AbsTol', tolerance, layout(k).tag);
    end
end


% Height in pixels of every control.
function heights = control_heights(fig)
    controls = findall(fig, 'Type', 'uicontrol');
    heights = zeros(numel(controls), 1);
    for k = 1:numel(controls)
        position = getpixelposition(controls(k));
        heights(k) = position(4);
    end
end


% Every control lies inside its card and the window and keeps its start-up
% HEIGHTS; no two cards or tabs overlap.
function verify_layout_fits(testCase, fig, heights)
    window = getpixelposition(fig);
    controls = findall(fig, 'Type', 'uicontrol');
    if ~isempty(heights)
        verifyEqual(testCase, control_heights(fig), heights, 'AbsTol', 0.5);
    end
    for k = 1:numel(controls)
        position = getpixelposition(controls(k), true);
        parent = get(controls(k), 'Parent');
        bounds = [0, 0, window(3:4)];
        if parent ~= fig
            bounds = getpixelposition(parent, true);
        end
        verifyTrue(testCase, position(1) >= bounds(1) - 1 && position(2) >= bounds(2) - 1 && ...
            sum(position([1, 3])) <= sum(bounds([1, 3])) + 1 && ...
            sum(position([2, 4])) <= sum(bounds([2, 4])) + 1, get(controls(k), 'Tag'));
    end
    blocks = [findall(fig, 'Type', 'uipanel'); findobj(controls, 'Parent', fig)];
    for a = 1:numel(blocks)
        for b = a + 1:numel(blocks)
            [p, q] = deal(getpixelposition(blocks(a)), getpixelposition(blocks(b)));
            overlap = min(p([1, 2]) + p([3, 4]), q([1, 2]) + q([3, 4])) - max(p([1, 2]), q([1, 2]));
            verifyFalse(testCase, all(overlap > 0.5), [get(blocks(a), 'Tag') ' / ' get(blocks(b), 'Tag')]);
        end
    end
end


function testPlotViewsMatchSpec(testCase)
    % Every view, drawn by drttools_plot into the GUI
    % axes, with its axis labels, legend entries and style
    d = testCase.TestData;
    ax = guidata(d.fig).axes_panel_drt;
    fit = fit_drt(d.freq, d.Z);
    bht = fit_bht(d.freq, d.Z);
    data = struct('freq', d.freq, 'Z', d.Z);
    simple = setfield(data, 'fit', fit); %#ok<*SFLD> inline copies with one field changed
    credit = setfield(simple, 'posterior', sample_drt_posterior(fit, struct('total_draws', 4000)));
    peak = setfield(simple, 'peaks', fit_gaussian_peaks(fit.tau_fine, fit.gamma_fine, 2, ...
        struct('freq', d.freq)));
    cross = setfield(data, 'fit', fit_drt(d.freq, d.Z, struct('data_used', 'Im Data')));
    hilbert = setfield(data, 'bht', bht);
    [f_obs, f_char, tau, rate] = deal('{\itf}_{obs} / Hz', '{\itf}_{char} / Hz', '\tau / s', ...
        '\tau^{\minus1} / s^{\minus1}');
    [re, im, gamma] = deal('{\itZ}\prime / \Omega', '\minus{\itZ}\dprime / \Omega', '\gamma(ln \tau) / \Omega');
    fit_legend = {'Measured', 'DRT model'};
    bht_legend = {'Measured', '{\itZ}_{\mu} (regressed)', '{\itZ}_{H} (Hilbert transform)'};
    inductive = {'', '\omega{\itL}_{0} + '};
    % name, result, view, DRT type, x label, y label, legend
    views = {
        'nyquist_data', data, 'nyquist', 1, re, im, {}
        'nyquist_fit', simple, 'nyquist', 1, re, im, fit_legend
        'nyquist_bht', hilbert, 'nyquist', 1, re, im, bht_legend
        'magnitude', simple, 'magnitude', 1, f_obs, '|{\itZ}| / \Omega', fit_legend
        'phase_bht', hilbert, 'phase', 1, f_obs, 'arg {\itZ} / \degsign', bht_legend
        're_fit', simple, 're', 1, f_obs, re, fit_legend
        're_bht', hilbert, 're', 1, f_obs, re, [bht_legend, {'\pm3\sigma band'}]
        'im_bht', hilbert, 'im', 1, f_obs, im, [bht_legend, {'\pm3\sigma band'}]
        'residual_re', simple, 'residual_re', 1, f_obs, '({\itZ}\prime_{model} \minus {\itZ}\prime_{exp}) / \Omega', {}
        'residual_im', simple, 'residual_im', 1, f_obs, '({\itZ}\dprime_{model} \minus {\itZ}\dprime_{exp}) / \Omega', {}
        'residual_re_cross', cross, 'residual_re', 1, f_obs, ['({\itZ}\prime_{cross} \minus {\itZ}\prime_{exp}) / \Omega ' ...
            '(cross-prediction; {\itR}_{\infty} not identified)'], {}
        'residual_re_bht', hilbert, 'residual_re', 1, f_obs, '({\itR}_{\infty} + {\itZ}\prime_{H} \minus {\itZ}\prime_{exp}) / \Omega', {}
        'residual_im_bht', hilbert, 'residual_im', 1, f_obs, ['(' inductive{1 + bht.inductance} ...
            '{\itZ}\dprime_{H} \minus {\itZ}\dprime_{exp}) / \Omega'], {}
        'drt_gamma_tau', simple, 'drt', 1, tau, gamma, {}
        'drt_gamma_fchar', simple, 'drt', 2, f_char, gamma, {}
        'drt_gamma_rate', simple, 'drt', 5, rate, gamma, {}
        'drt_g_tau', simple, 'drt', 3, tau, '{\itg}_{\tau}(\tau) / (\Omega s^{\minus1})', {}
        'drt_g_f', simple, 'drt', 4, f_char, '{\itg}_{f}({\itf}_{char}) / (\Omega Hz^{\minus1})', {}
        'drt_g_rate', simple, 'drt', 6, rate, '{\itg}_{1/\tau}(\tau^{\minus1}) / (\Omega s)', {}
        'drt_bayesian', credit, 'drt', 1, tau, gamma, {'99% credible interval', 'Posterior mean', 'MAP'}
        'drt_bht', hilbert, 'drt', 1, tau, gamma, {'Mean, from {\itZ}\prime', 'Mean, from {\itZ}\dprime'}
        'drt_peaks', peak, 'drt', 1, tau, gamma, {'DRT', 'Peak 1', 'Peak 2'}
        'scores', hilbert, 'scores', 1, '', 'Score / %', {'Real', 'Imaginary'}};
    folder = testCase.TestData.folder;
    for k = 1:size(views, 1)
        [name, result, view, type, x_label, y_label, entries] = views{k, :};
        drttools_plot(result, ax, view, type);
        verifyEqual(testCase, {ax.XLabel.String, ax.YLabel.String}, tex({x_label, y_label}), name);
        if isempty(entries)
            verifyEmpty(testCase, ax.Legend, name);
        else
            verifyEqual(testCase, ax.Legend.String, tex(entries), name);
            verifyEqual(testCase, [ax.Legend.FontSize; ax.Legend.ItemTokenSize(:)], [12; 22; 12], name);
            verifyEqual(testCase, {char(ax.Legend.Box), ax.Legend.Interpreter}, {'off', 'tex'}, name);
        end
        verifyEqual(testCase, [ax.FontSize, ax.XLabel.FontSize, ax.YLabel.FontSize, ax.LineWidth, ...
            ax.GridAlpha], [13, 15, 15, 0.9, 0.08], name);
        verifyEqual(testCase, {ax.FontName, ax.TickDir, ax.Layer}, {'Helvetica', 'in', 'top'}, name);
        for marker = findobj(ax, 'Type', 'line', 'Marker', 'o')'
            verifyEqual(testCase, [marker.MarkerSize, marker.MarkerEdgeColor, marker.MarkerFaceColor], ...
                [5.5, 0.80, 0.22, 0.13, 0.99, 0.84, 0.80], name);
        end
        for band = findobj(ax, 'Type', 'patch')'
            verifyEqual(testCase, band.EdgeColor, 'none', name);
        end
        switch view
            case 'nyquist'   % square box, one length scale, same tick step
                verifyEqual(testCase, ax.DataAspectRatio, [1, 1, 1], name);
                verifyEqual(testCase, ax.PlotBoxAspectRatio(1), ax.PlotBoxAspectRatio(2), name);
                verifyEqual(testCase, diff(ax.XLim), diff(ax.YLim), 'RelTol', 1e-12, name);
                verifyEqual(testCase, diff(ax.XTick(1:2)), diff(ax.YTick(1:2)), 'RelTol', 1e-12, name);
            case 'scores'
                verifyEqual(testCase, ax.XTickLabel', {'{\its}_{1\sigma}', '{\its}_{2\sigma}', ...
                    '{\its}_{3\sigma}', '{\its}_{\mu}', '{\its}_{HD}', '{\its}_{JSD}'});
                verifyEqual(testCase, [ax.XLim, ax.YLim], [0.5, 6.5, 0, 125]);
            otherwise        % log x axis on whole decades, labelled 10^n
                verifyEqual(testCase, ax.XScale, 'log', name);
                verifyEqual(testCase, log10(ax.XLim), round(log10(ax.XLim)), 'AbsTol', 1e-12, name);
                verifyTrue(testCase, all(startsWith(ax.XTickLabel, '10^{')), name);
        end
        imageFile = fullfile(folder, [name '.png']);
        exportgraphics(ax, imageFile);
        verify_png(testCase, imageFile);
    end
    drttools_plot(peak, ax, 'drt');
    verifyEqual(testCase, get(findobj(ax, 'Type', 'patch'), 'FaceAlpha'), {0.15; 0.15});
end


function testSimpleFitEveryViewAndDrtType(testCase)
    fig = testCase.TestData.fig;
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'simple');
    verify_enabled(testCase, h, true, true);
    fit = fit_drt(testCase.TestData.freq, testCase.TestData.Z);
    verifyEqual(testCase, h.result.fit.x, fit.x, 'AbsTol', 1e-12*max(abs(fit.x)));
    verifySubstring(testCase, get(h.selection_status, 'String'), 'DRT fit: Gaussian, 1st-order L2');

    callback(fig, 'EIS_data_Callback', fig);
    model = findobj(h.axes_panel_drt, 'Type', 'line', 'LineStyle', '-');
    verifyEqual(testCase, model.XData(:) + 1i*model.YData(:), conj(h.result.fit.Z_fit));
    callback(fig, 'Residual_Re_Callback', fig);
    markers = findobj(h.axes_panel_drt, 'Type', 'line', 'Marker', 'o');
    verifyEqual(testCase, markers.YData(:), real(h.result.fit.residual));
    callback(fig, 'Residual_Im_Callback', fig);
    markers = findobj(h.axes_panel_drt, 'Type', 'line', 'Marker', 'o');
    verifyEqual(testCase, markers.YData(:), imag(h.result.fit.residual));
    callback(fig, 'EIS_Scores_Callback', fig);
    verifySubstring(testCase, get(h.selection_status, 'String'), 'BHT');

    for v = 1:6
        verify_drt_view(testCase, fig, v, h.result.fit.tau_fine, h.result.fit.gamma_fine);
    end
    verify_exports(testCase, fig, h.result.fit, struct());
end


function testBayesianBands(testCase)
    fig = testCase.TestData.fig;
    h = guidata(fig);
    set(h.sample_number, 'String', '4000');
    callback(fig, 'sample_number_Callback', h.sample_number);
    callback(fig, 'bayesian_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'credit');
    post = h.result.posterior;
    verifyEqual(testCase, post.total_draws, 4000);
    verifySubstring(testCase, get(h.selection_status, 'String'), '4000 draws');
    % the status line names the sampler
    names = struct('hmc', '4 chains, HMC sampler, ', 'rejection', ...
        sprintf('4 chains, rejection sampler, acceptance %.3g%%, ', 100*post.proposal_acceptance_rate));
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), names.(post.sampler));

    for v = 1:6
        [x, ~, types] = verify_drt_view(testCase, fig, v, post.tau_fine, h.result.fit.gamma_fine);
        [~, lower] = drt_display(post.tau_fine, post.gamma_lower_fine, types(v));
        [~, upper] = drt_display(post.tau_fine, post.gamma_upper_fine, types(v));
        [~, mean_y] = drt_display(post.tau_fine, post.gamma_mean_fine, types(v));
        band = findobj(h.axes_panel_drt, 'Type', 'patch');
        verifyEqual(testCase, band.YData, [lower; flipud(upper)]);
        mean_line = findobj(h.axes_panel_drt, 'Type', 'line', 'LineStyle', '-');
        verifyEqual(testCase, [mean_line.XData(:), mean_line.YData(:)], [x, mean_y]);
        verifyTrue(testCase, all(lower <= mean_y & mean_y <= upper));
    end
    verify_exports(testCase, fig, h.result.fit, struct('posterior', post));
end


function testBhtViewsAndScores(testCase)
    fig = testCase.TestData.fig;
    callback(fig, 'BHT_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'BHT');
    bht = h.result.bht;
    verifySubstring(testCase, get(h.selection_status, 'String'), 'BHT: s_mu');
    % the BHT fits L whatever the inductance menu says
    verifyNotEqual(testCase, get(h.inductance, 'Value'), 2);
    verifyTrue(testCase, bht.inductance);
    verifyEqual(testCase, bht.out_dict_imag.nuisance_count, 1);

    callback(fig, 'EIS_Scores_Callback', fig);
    s = bht.out_scores;
    real_bars = findobj(h.axes_panel_drt, 'Type', 'bar', 'FaceColor', [0, 0.42, 0.76]);
    imaginary_bars = findobj(h.axes_panel_drt, 'Type', 'bar', 'FaceColor', [0.85, 0.37, 0.01]);
    verifyEqual(testCase, real_bars.YData, 100*[s.s_res_re(:)', s.s_mu_re, s.s_HD_re, s.s_JSD_re]);
    verifyEqual(testCase, imaginary_bars.YData, 100*[s.s_res_im(:)', s.s_mu_im, s.s_HD_im, s.s_JSD_im]);

    callback(fig, 'Re_data_Callback', fig);
    band = findobj(h.axes_panel_drt, 'Type', 'patch');
    width = 3*bht.band_re_agm;
    verifyEqual(testCase, band.YData, [bht.mu_Z_H_re_agm - width; flipud(bht.mu_Z_H_re_agm + width)]);
    callback(fig, 'Residual_Im_Callback', fig);
    markers = findobj(h.axes_panel_drt, 'Type', 'line', 'Marker', 'o');
    verifyEqual(testCase, markers.YData(:), bht.res_H_im);
    for view = {'EIS_data_Callback', 'Magnitude_Callback', 'Phase_Callback', ...
            'Im_data_Callback', 'Residual_Re_Callback'}
        callback(fig, view{1}, fig);
        verifyNotEmpty(testCase, findobj(h.axes_panel_drt, 'Type', 'line'));
    end

    codes = [1, 2, 5, 3, 4, 6];
    for v = 1:6
        set(h.DRT_type, 'Value', v);
        callback(fig, 'deconvolved_DRT_Callback', h.DRT_type);
        [x, y_re] = drt_display(bht.tau_fine, bht.gamma_fine_re, codes(v));
        [~, y_im] = drt_display(bht.tau_fine, bht.gamma_fine_im, codes(v));
        lines = findobj(h.axes_panel_drt, 'Type', 'line');
        verifyEqual(testCase, sortrows([[lines.XData]', [lines.YData]']), sortrows([[x; x], [y_re; y_im]]));
    end

    % peaks are not fitted to a BHT result; the status line says so
    callback(fig, 'peak_analysis_Callback', fig);
    verifyEqual(testCase, guidata(fig).method_tag, 'BHT');
    verifyEqual(testCase, get(h.selection_status, 'Tooltip'), ['Peak Fit applies to a ' ...
        'simple DRT fit, not to the BHT result shown; run the simple DRT first.']);
    verify_exports(testCase, fig, bht, struct());
end


function testPeaks(testCase)
    fig = testCase.TestData.fig;
    h = guidata(fig);
    set(h.peak_num, 'String', '2');
    callback(fig, 'peak_num_Callback', h.peak_num);
    callback(fig, 'peak_analysis_Callback', fig);   % runs the simple fit first
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'peak');
    fit = h.result.fit;
    p = fit_gaussian_peaks(fit.tau_fine, fit.gamma_fine, 2, struct('freq', testCase.TestData.freq));
    verifyEqual(testCase, h.result.peaks, p);

    for v = 1:6
        [~, ~, types] = verify_drt_view(testCase, fig, v, fit.tau_fine, fit.gamma_fine);
        for k = 1:2
            [x, y] = drt_display(fit.tau_fine, p(1, k)*exp(-(log(fit.tau_fine) - p(2, k)).^2/(2*p(3, k)^2)), types(v));
            verifyNotEmpty(testCase, findobj(h.axes_panel_drt, 'Type', 'line', 'YData', y'));
            verifyNotEmpty(testCase, findobj(h.axes_panel_drt, 'Type', 'patch', 'XData', [x; flipud(x)]));
        end
    end
    verify_exports(testCase, fig, fit, struct('peaks', p));

    % a new peak count makes the peak result stale
    set(h.peak_num, 'String', '3');
    callback(fig, 'peak_num_Callback', h.peak_num);
    verifyEqual(testCase, guidata(fig).method_tag, 'none');
end


function testLimitsFailedRunsAndStaleResults(testCase)
    fig = testCase.TestData.fig;
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    result = h.result;

    % out-of-range counts are refused with one message and restored
    set(h.sample_number, 'String', '3999');
    callback(fig, 'sample_number_Callback', h.sample_number);
    verify_dialog(testCase, 'Invalid Sample Number');
    verifyEqual(testCase, get(h.sample_number, 'String'), '20000');
    set(h.sample_number, 'String', '40001');
    callback(fig, 'bayesian_button_Callback', fig);
    verify_dialog(testCase, 'Invalid Sample Number');
    set(h.peak_num, 'String', num2str(max_gaussian_peak_count(testCase.TestData.freq) + 1));
    callback(fig, 'peak_num_Callback', h.peak_num);
    verify_dialog(testCase, 'Invalid Peak Number');
    verifyEqual(testCase, get(h.peak_num, 'String'), '1');
    set(h.value, 'String', '-1');
    callback(fig, 'value_Callback', h.value);
    verify_dialog(testCase, 'Invalid Numeric Input');
    verifyEqual(testCase, guidata(fig).result, result);

    % a failed run keeps the previous result (BHT has no 0th-order penalty)
    set(h.derivative, 'Value', 1);
    callback(fig, 'BHT_button_Callback', fig);
    verify_dialog(testCase, 'BHT Fit Failed', ['The Hilbert transform needs penalty_type ' ...
        '''1st-order L2'' or ''2nd-order L2''; got ''0th-order L2''.']);
    verifyEqual(testCase, guidata(fig).method_tag, 'simple');
    verifyEqual(testCase, guidata(fig).result, result);

    % a changed setting clears the result and says so in the status line
    set(h.value, 'String', '1e-2');
    callback(fig, 'value_Callback', h.value);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'none');
    verifyEmpty(testCase, h.result);
    verifyEqual(testCase, h.lambda, 1e-2);
    verifySubstring(testCase, get(h.selection_status, 'String'), 'Settings changed');
    verify_enabled(testCase, h, true, false);
    verifyEmpty(testCase, suite_figures(testCase, 'Name', 'Stale Results'));
end


function testImportLowersPeakCount(testCase)
    % 10 peaks on 107 frequencies, then the 21-point file (at most 7): the
    % import lowers the count to 7 and says so, and the Peak Fit runs
    d = testCase.TestData;
    fig = d.fig;
    h = guidata(fig);
    root = fileparts(fileparts(mfilename('fullpath')));
    wide = fullfile(root, 'import file samples', 'csv files', 'LIB_data.csv');
    callback(fig, 'import_file', fig, wide);
    verifyEqual(testCase, max_gaussian_peak_count(guidata(fig).freq), 10);
    set(h.peak_num, 'String', '10');
    callback(fig, 'peak_num_Callback', h.peak_num);
    callback(fig, 'import_file', fig, d.file);
    verifyEqual(testCase, get(h.peak_num, 'String'), '7');
    verifySubstring(testCase, get(h.selection_status, 'String'), ...
        'Peak Count lowered to 7 (at most N/3 peaks for 21 frequencies).');
    callback(fig, 'peak_analysis_Callback', fig);
    verifyEmpty(testCase, suite_figures(testCase, 'Name', 'Invalid Peak Number'));
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'peak');
    verifyEqual(testCase, get(h.peak_num, 'String'), '7');

    % a count the new data allow stays as it is
    callback(fig, 'import_file', fig, wide);
    set(h.peak_num, 'String', '5');
    callback(fig, 'peak_num_Callback', h.peak_num);
    callback(fig, 'import_file', fig, d.file);
    verifyEqual(testCase, get(h.peak_num, 'String'), '5');
    verifyFalse(testCase, contains(get(h.selection_status, 'String'), 'Peak Count'));

    % a failed import changes nothing
    callback(fig, 'import_file', fig, wide);
    set(h.peak_num, 'String', '10');
    callback(fig, 'peak_num_Callback', h.peak_num);
    callback(fig, 'import_file', fig, fullfile(d.folder, 'missing.csv'));
    verify_dialog(testCase, 'Import Error');
    verifyNumElements(testCase, guidata(fig).freq, 107);
    verifyEqual(testCase, get(h.peak_num, 'String'), '10');
end


function testDiscardInductiveDataLowersPeakCount(testCase)
    % 31 frequencies, 8 of them inductive: Discard Inductive Data leaves 23
    % (at most 7 peaks), so a Peak Count of 10 is lowered to 7, the status
    % line says what is in use, and the Peak Fit runs
    d = testCase.TestData;
    fig = d.fig;
    h = guidata(fig);
    f = logspace(5, -1, 31).';
    Z = 5 + 1i*2*pi*f*2e-5 + 20./(1 + 1i*2*pi*f*0.002);
    file = fullfile(d.folder, 'inductive.csv');
    writematrix([f, real(Z), imag(Z)], file);
    callback(fig, 'import_file', fig, file);
    set(h.peak_num, 'String', '10');
    callback(fig, 'peak_num_Callback', h.peak_num);
    set(h.inductance, 'Value', 3);
    callback(fig, 'inductance_Callback', h.inductance);
    verify_dialog(testCase, 'EIS Data Filtered', 'Discarded 8 EIS data row(s).');
    verifyNumElements(testCase, guidata(fig).freq, 23);
    verifyEqual(testCase, get(h.peak_num, 'String'), '7');
    status = get(h.selection_status, 'Tooltip');
    verifySubstring(testCase, status, 'Using 23 of the 31 imported frequencies');
    verifySubstring(testCase, status, 'Discarded 8 inductive row(s).');
    verifySubstring(testCase, status, 'Peak Count lowered to 7 (at most N/3 peaks for 23 frequencies).');
    callback(fig, 'peak_analysis_Callback', fig);
    verifyEmpty(testCase, suite_figures(testCase, 'Name', 'Invalid Peak Number'));
    verifyEqual(testCase, guidata(fig).method_tag, 'peak');

    % back to all points: 31 in use, and the count is not raised again
    set(h.inductance, 'Value', 1);
    callback(fig, 'inductance_Callback', h.inductance);
    verifyNumElements(testCase, guidata(fig).freq, 31);
    verifyEqual(testCase, get(h.peak_num, 'String'), '7');
    status = get(h.selection_status, 'Tooltip');
    verifySubstring(testCase, status, 'Using all 31 imported frequencies');
    verifySubstring(testCase, status, 'Settings changed');
    verifyFalse(testCase, contains(status, 'Peak Count'));

    % a refused discard (12 points, 11 inductive) changes nothing: the menu
    % goes back to the entry it had, and the fit and its status stay
    for entry = [1, 2]
        f = logspace(5, 3, 12).';
        Z = 5 + 1i*2*pi*f*2e-4 + 20./(1 + 1i*2*pi*f*0.002);
        few = fullfile(d.folder, 'few.csv');
        writematrix([f, real(Z), imag(Z)], few);
        set(h.inductance, 'Value', entry);
        callback(fig, 'inductance_Callback', h.inductance);
        callback(fig, 'import_file', fig, few);
        callback(fig, 'regularization_button_Callback', fig);
        before = guidata(fig);
        status = get(h.selection_status, 'Tooltip');
        set(h.inductance, 'Value', 3);
        callback(fig, 'inductance_Callback', h.inductance);
        verify_dialog(testCase, 'Cannot Discard EIS Data', ['Discarding the 11 inductive ' ...
            'high-frequency points would leave 1; at least 10 are required.']);
        after = guidata(fig);
        verifyEqual(testCase, get(h.inductance, 'Value'), entry);
        verifyEqual(testCase, after.method_tag, 'simple');
        verifyEqual(testCase, after.result, before.result);
        verifyEqual(testCase, after.freq, before.freq);
        verifyEqual(testCase, get(h.selection_status, 'Tooltip'), status);
    end

    % a previous count the new data do not allow is not restored: the
    % nearest allowed value is written instead
    h = guidata(fig);
    h.peak_previous = '10';
    guidata(fig, h);
    set(h.peak_num, 'String', '99');
    callback(fig, 'peak_num_Callback', h.peak_num);
    verify_dialog(testCase, 'Invalid Peak Number');
    verifyEqual(testCase, get(h.peak_num, 'String'), num2str(max_gaussian_peak_count(h.freq)));
end

function testNumberFieldsRefuseCommaAndNonFinite(testCase)
    % str2double reads '1,5e-3' as 0.015 and '0,5' as 5: a comma is refused,
    % as is a value that is not a finite number, and the previous value stays
    fig = testCase.TestData.fig;
    h = guidata(fig);
    hint = 'written with a decimal point, e.g. 0.001 or 1e-3.';
    for entry = {'1,5e-3', '1,000', 'inf', '0', '1e-3x'}
        set(h.value, 'String', entry{1});
        callback(fig, 'value_Callback', h.value);
        verify_dialog(testCase, 'Invalid Numeric Input', ...
            ['Regularization parameter must be a finite number greater than zero, ' hint]);
        verifyEqual(testCase, [guidata(fig).lambda, str2double(get(h.value, 'String'))], [1e-3, 1e-3]);
    end
    set(h.coeff, 'String', '0,5');
    callback(fig, 'coeff_Callback', h.coeff);
    verify_dialog(testCase, 'Invalid Numeric Input', ...
        ['FWHM/shape coefficient must be a finite number greater than zero, ' hint]);
    verifyEqual(testCase, [guidata(fig).coeff_value, str2double(get(h.coeff, 'String'))], [0.5, 0.5]);
    set(h.peak_num, 'String', '1,5');
    callback(fig, 'peak_num_Callback', h.peak_num);
    verify_dialog(testCase, 'Invalid Peak Number');
    verifyEqual(testCase, get(h.peak_num, 'String'), '1');
    set(h.sample_number, 'String', '20,000');
    callback(fig, 'sample_number_Callback', h.sample_number);
    verify_dialog(testCase, 'Invalid Sample Number');
    verifyEqual(testCase, get(h.sample_number, 'String'), '20000');
    % blanks and an exponent are read
    for entry = {' 2e-3 ', '2e4'}
        set(h.value, 'String', entry{1});
        callback(fig, 'value_Callback', h.value);
        verifyEmpty(testCase, suite_figures(testCase, 'Name', 'Invalid Numeric Input'));
        verifyEqual(testCase, guidata(fig).lambda, str2double(entry{1}));
    end

    % Custom tau fields: the dialog names the decimal point and the field,
    % and the previous range is kept
    set(h.tau_grid_mode, 'Value', 3);
    callback(fig, 'tau_grid_Callback', h.tau_grid_mode);
    fields = [h.tau_grid_min; h.tau_grid_max; h.tau_grid_density];
    names = {'tau_min_s', 'tau_max_s', 'points_per_decade'};
    shown = get(fields, 'String');
    policy = guidata(fig).tau_grid_policy;
    for entry = {1, '1,5e-5'; 2, '1,5'; 3, '1,5'; 2, 'inf'}'
        set(fields(entry{1}), 'String', entry{2});
        callback(fig, 'tau_grid_Callback', fields(entry{1}));
        verify_dialog(testCase, 'Invalid Relaxation-Time Grid', ['Each field must be a finite ' ...
            'number ' hint ' custom_range needs ' names{entry{1}} ' to be a real finite ' ...
            'positive scalar; got NaN.']);
        verifyEqual(testCase, get(fields, 'String'), shown);
        verifyEqual(testCase, guidata(fig).tau_grid_policy, policy);
    end
end


function testNumberFieldsRefuseComplexAndHexText(testCase)
    % str2double reads '2+1i' as a complex number and '0x10' as 16: only a
    % plain decimal number is read; any other text opens the dialog of the
    % field, restores its previous text and leaves the value in use
    fig = testCase.TestData.fig;
    h = guidata(fig);
    set(h.tau_grid_mode, 'Value', 3);
    callback(fig, 'tau_grid_Callback', h.tau_grid_mode);
    fields = {h.value, 'value_Callback', 'Invalid Numeric Input', 'lambda'; ...
        h.coeff, 'coeff_Callback', 'Invalid Numeric Input', 'coeff_value'; ...
        h.peak_num, 'peak_num_Callback', 'Invalid Peak Number', 'peak_previous'; ...
        h.sample_number, 'sample_number_Callback', 'Invalid Sample Number', 'sample_previous'; ...
        h.tau_grid_min, 'tau_grid_Callback', 'Invalid Relaxation-Time Grid', 'tau_grid_policy'; ...
        h.tau_grid_max, 'tau_grid_Callback', 'Invalid Relaxation-Time Grid', 'tau_grid_policy'; ...
        h.tau_grid_density, 'tau_grid_Callback', 'Invalid Relaxation-Time Grid', 'tau_grid_policy'};
    for k = 1:size(fields, 1)
        [control, name, title, setting] = fields{k, :};
        for entry = {'2+1i', '0x10', '1e3i', 'inf'}
            shown = get(control, 'String');
            in_use = guidata(fig).(setting);
            set(control, 'String', entry{1});
            try
                callback(fig, name, control);
            catch err
                verifyFail(testCase, sprintf('%s "%s" reached the Command Window: %s', ...
                    get(control, 'Tag'), entry{1}, err.message));
            end
            verify_dialog(testCase, title);
            verifyEqual(testCase, get(control, 'String'), shown, ...
                sprintf('%s "%s"', get(control, 'Tag'), entry{1}));
            verifyEqual(testCase, guidata(fig).(setting), in_use, ...
                sprintf('%s "%s"', get(control, 'Tag'), entry{1}));
        end
    end
    verifyEmpty(testCase, setdiff(suite_figures(testCase), fig));

    % plain decimal numbers are read
    for entry = {'1e-3', '0.001', ' 2E-3 ', '+5e-4', '.5'}
        set(h.value, 'String', entry{1});
        callback(fig, 'value_Callback', h.value);
        verifyEmpty(testCase, setdiff(suite_figures(testCase), fig));
        verifyEqual(testCase, guidata(fig).lambda, str2double(entry{1}));
        set(h.coeff, 'String', entry{1});
        callback(fig, 'coeff_Callback', h.coeff);
        verifyEmpty(testCase, setdiff(suite_figures(testCase), fig));
        verifyEqual(testCase, guidata(fig).coeff_value, str2double(entry{1}));
    end
end


function testUntouchedNumberFieldChangesNothing(testCase)
    % A field that shows a rounded text (lambda after an automatic
    % selection, a custom range with more digits than the field shows)
    % stands for the exact value in use: Enter in it changes nothing
    d = testCase.TestData;
    fig = d.fig;
    h = guidata(fig);
    root = fileparts(fileparts(mfilename('fullpath')));
    callback(fig, 'import_file', fig, fullfile(root, 'import file samples', 'text files', 'zarc_data.txt'));
    set(h.selection_mode, 'Value', 2);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    callback(fig, 'regularization_button_Callback', fig);
    set(h.selection_mode, 'Value', 1);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    callback(fig, 'regularization_button_Callback', fig);
    lambda = guidata(fig).lambda;
    verifyEqual(testCase, lambda, 0.017785771709537029, 'RelTol', 1e-6);
    verifyEqual(testCase, get(h.value, 'String'), sprintf('%.4G', lambda));
    callback(fig, 'value_Callback', h.value);
    verifyEqual(testCase, {guidata(fig).lambda, guidata(fig).method_tag}, {lambda, 'simple'});
    % a refused entry restores the rounded text, which still stands for lambda
    set(h.value, 'String', '2+1i');
    callback(fig, 'value_Callback', h.value);
    verify_dialog(testCase, 'Invalid Numeric Input');
    verifyEqual(testCase, get(h.value, 'String'), sprintf('%.4G', lambda));
    callback(fig, 'value_Callback', h.value);
    verifyEqual(testCase, {guidata(fig).lambda, guidata(fig).method_tag}, {lambda, 'simple'});
    % another number changes lambda and clears the result
    set(h.value, 'String', '0.02');
    callback(fig, 'value_Callback', h.value);
    verifyEqual(testCase, {guidata(fig).lambda, guidata(fig).method_tag}, {0.02, 'none'});

    % the Custom fields show 10 significant digits of the range in use
    set(h.tau_grid_mode, 'Value', 3);
    callback(fig, 'tau_grid_Callback', h.tau_grid_mode);
    set(h.tau_grid_min, 'String', '1.234567890123e-5');
    callback(fig, 'tau_grid_Callback', h.tau_grid_min);
    policy = guidata(fig).tau_grid_policy;
    verifyEqual(testCase, policy.tau_min_s, 1.234567890123e-5);
    verifyEqual(testCase, get(h.tau_grid_min, 'String'), '1.23456789e-05');
    callback(fig, 'regularization_button_Callback', fig);
    callback(fig, 'tau_grid_Callback', h.tau_grid_max);
    callback(fig, 'tau_grid_Callback', h.tau_grid_min);
    verifyEqual(testCase, {guidata(fig).tau_grid_policy, guidata(fig).method_tag}, {policy, 'simple'});
    set(h.tau_grid_max, 'String', '10');
    callback(fig, 'tau_grid_Callback', h.tau_grid_max);
    verifyEqual(testCase, [guidata(fig).tau_grid_policy.tau_min_s, guidata(fig).tau_grid_policy.tau_max_s], ...
        [1.234567890123e-5, 10]);
    verifyEqual(testCase, guidata(fig).method_tag, 'none');
end


function testAutomaticSelectionShowsResolvedModel(testCase)
    % One-SE selection of lambda
    % and the penalty order; the kernel stays, the locked controls show the
    % selected values, and these are the manual values afterwards
    d = testCase.TestData;
    fig = d.fig;
    h = guidata(fig);
    set(h.selection_mode, 'Value', 3);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    verifyEqual(testCase, get([h.value; h.derivative], 'Enable'), {'off'; 'off'});
    verifyEqual(testCase, get([h.dis_button; h.shape; h.coeff], 'Enable'), {'on'; 'on'; 'on'});
    verifySubstring(testCase, get(h.selection_status, 'String'), 'one-standard-error');

    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    sel = h.result.selection;
    verifyEqual(testCase, {sel.rule, sel.rule_applied, sel.fallback, sel.penalty_orders, max(sel.fold_index)}, ...
        {'one_standard_error', 'one_standard_error', false, [1, 2], 5});
    verifyEqual(testCase, h.result.fit.x, fit_drt(d.freq, d.Z, sel.fit_options).x, 'AbsTol', 1e-12*max(h.result.fit.x));
    verifyEqual(testCase, [h.result.fit.lambda, h.lambda], [sel.lambda, sel.lambda]);
    verifyEqual(testCase, h.result.fit.penalty_type, sel.penalty_type);
    verifyEqual(testCase, h.result.fit.rbf_type, 'Gaussian');
    verifyEqual(testCase, get(h.value, 'String'), sprintf('%.4G', sel.lambda));
    verifyEqual(testCase, [popup(h.derivative) ' L2'], sel.penalty_type);
    verifyEqual(testCase, get([h.value; h.derivative], 'Enable'), {'off'; 'off'});
    verifyEqual(testCase, char(h.operation_cancel.Visible), 'off');
    status = get(h.selection_status, 'String');
    verifySubstring(testCase, status, sprintf('Automatic selected: Gaussian, %s, shape 0.5; lambda %.4g (rho %.3g), one-SE CV, 5 folds.', ...
        sel.penalty_type, sel.lambda, sel.rho));
    % the status line shows at most two lines; the tooltip has the whole text
    verifyLessThanOrEqual(testCase, numel(textwrap(h.selection_status, {status})), 2);
    verifyTrue(testCase, startsWith(get(h.selection_status, 'Tooltip'), erase(status, ' ...')));

    % both exports record the selection, and which data were fitted
    files = fullfile(d.folder, {'auto_drt.csv', 'auto_fit.txt'});
    callback(fig, 'export_drt_file', fig, files{1}, 'fine');
    callback(fig, 'export_fit_file', fig, files{2});
    for k = 1:2
        text = fileread(files{k});
        verifySubstring(testCase, text, sprintf(['# selection_rule: one_standard_error\n' ...
            '# selection_rule_applied: one_standard_error\n# selection_fallback: 0\n# rho: %.17g\n'], sel.rho));
        verifySubstring(testCase, text, sprintf('# discarded_inductive_rows: 0\n'));
    end

    % Manual again: the result is kept, and a manual run repeats the fit
    set(h.selection_mode, 'Value', 1);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    verifyEqual(testCase, get([h.value; h.derivative], 'Enable'), {'on'; 'on'});
    verifyEqual(testCase, guidata(fig).method_tag, 'simple');
    callback(fig, 'regularization_button_Callback', fig);
    verifyEqual(testCase, guidata(fig).result.fit.x, h.result.fit.x, 'AbsTol', 1e-12*max(h.result.fit.x));

    % min CV on a spectrum whose minimum is the smallest rho: the one-SE
    % choice is used, said in the status line, the plot title and the
    % exports, and shown in the locked controls; no BOUNDARY
    root = fileparts(fileparts(mfilename('fullpath')));
    file = fullfile(root, 'import file samples', 'csv files', 'zarc_data.csv');
    callback(fig, 'import_file', fig, file);
    h = guidata(fig);
    set(h.selection_mode, 'Value', 2);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    verifyWarningFree(testCase, @() callback(fig, 'regularization_button_Callback', fig));
    h = guidata(fig);
    sel = h.result.selection;
    verifyEqual(testCase, {sel.rule, sel.rule_applied, sel.fallback}, ...
        {'minimum_mean', 'one_standard_error', true});
    [best, at] = min(sel.mean(:));
    [~, j] = ind2sub(size(sel.mean), at);
    [~, j_se] = find(sel.mean <= best + sel.se(at));
    verifyEqual(testCase, [j, find(sel.rho_grid == sel.rho)], [1, max(j_se)]);
    verifyGreaterThan(testCase, max(j_se), 1);
    verifyEqual(testCase, [h.result.fit.lambda, h.lambda], [sel.lambda, sel.lambda]);
    verifyEqual(testCase, get(h.value, 'String'), sprintf('%.4G', sel.lambda));
    verifyEqual(testCase, [popup(h.derivative) ' L2'], sel.penalty_type);
    status = get(h.selection_status, 'Tooltip');
    verifySubstring(testCase, status, sprintf(['lambda %.4g (rho %.3g), minimum-mean CV at the ' ...
        'lower end of the search, one-SE choice used, 5 folds.'], sel.lambda, sel.rho));
    verifyFalse(testCase, contains(status, 'BOUNDARY'));
    verifyFalse(testCase, contains(status, 'Warning'));
    verifyEqual(testCase, get(get(h.axes_panel_drt, 'Title'), 'String'), ...
        '[automatic selection: CV minimum at the lower end of the search; one-SE choice used]');
    callback(fig, 'export_drt_file', fig, files{1}, 'fine');
    verifySubstring(testCase, fileread(files{1}), sprintf(['# selection_rule: minimum_mean\n' ...
        '# selection_rule_applied: one_standard_error\n# selection_fallback: 1\n# rho: %.17g\n'], sel.rho));
end


function testCustomRangeLimitsInTheWindow(testCase)
    % pts / decade below 1 and a grid of more than 2000 nodes give the
    % dialog, and the field and the range in use stay
    fig = testCase.TestData.fig;
    h = guidata(fig);
    set(h.tau_grid_mode, 'Value', 3);
    callback(fig, 'tau_grid_Callback', h.tau_grid_mode);
    fields = [h.tau_grid_min; h.tau_grid_max; h.tau_grid_density];
    shown = get(fields, 'String');
    policy = guidata(fig).tau_grid_policy;
    n_taus = round(log10(policy.tau_max_s/policy.tau_min_s)*1000) + 1;
    verifyGreaterThan(testCase, n_taus, 2000);
    messages = {'custom_range needs at least 1 point per decade; got 0.5.', ...
        sprintf(['custom_range would have %d nodes; at most 2000 are allowed. ' ...
        'Narrow the range or lower the points per decade.'], n_taus)};
    entries = {'0.5', '1000'};
    for k = 1:2
        set(h.tau_grid_density, 'String', entries{k});
        callback(fig, 'tau_grid_Callback', h.tau_grid_density);
        verify_dialog(testCase, 'Invalid Relaxation-Time Grid', messages{k});
        verifyEqual(testCase, get(fields, 'String'), shown, entries{k});
        verifyEqual(testCase, guidata(fig).tau_grid_policy, policy, entries{k});
    end
end


function testTauGridRow(testCase)
    % Three policies, the legacy 1/f grid first and default; the resolved
    % grid in disabled fields, the suggested and the edited custom range,
    % and runs that print no warning to the Command Window
    d = testCase.TestData;
    fig = d.fig;
    h = guidata(fig);
    verifyEqual(testCase, get(h.tau_grid_mode, 'String'), {[char(964) ' = 1/f (legacy)']; ...
        [char(964) ' = 1/(2' char(960) 'f)']; 'Custom range'});
    verifyEqual(testCase, get(h.tau_grid_mode, 'Value'), 1);
    fields = [h.tau_grid_min; h.tau_grid_max; h.tau_grid_density];
    [~, g] = make_tau_grid(d.freq, 'reciprocal_frequency');
    verifyEqual(testCase, get(fields, 'String'), compose('%.4g', [g.tau_min_s; g.tau_max_s; g.points_per_decade]));
    verifyEqual(testCase, get(fields, 'Enable'), {'off'; 'off'; 'off'});
    verifyEqual(testCase, get(h.tau_grid_info, 'String'), 'margin: fast -0.80, slow +0.80 dec');
    verifyWarningFree(testCase, @() callback(fig, 'regularization_button_Callback', fig));
    verifyEqual(testCase, guidata(fig).result.fit.tau_basis, sort(1./d.freq));

    set(h.tau_grid_mode, 'Value', 2);
    callback(fig, 'tau_grid_Callback', h.tau_grid_mode);
    verifyEqual(testCase, get(h.tau_grid_info, 'String'), 'margin: fast +0.00, slow +0.00 dec');

    set(h.tau_grid_mode, 'Value', 3);
    callback(fig, 'tau_grid_Callback', h.tau_grid_mode);
    % the suggestion is the legacy window [1/f_max, 1/f_min] rounded outward
    % to whole decades, with no further margin
    suggestion = @(f) [10^floor(log10(1/max(f)) + 1e-9); 10^ceil(log10(1/min(f)) - 1e-9); ...
        round((numel(f) - 1)/log10(max(f)/min(f)))];
    verifyEqual(testCase, str2double(get(fields, 'String')), suggestion(d.freq), 'RelTol', 1e-12);
    verifyEqual(testCase, get(fields, 'Enable'), {'on'; 'on'; 'on'});

    % the suggestion follows a newly imported file
    lib = fullfile(fileparts(fileparts(d.file)), 'text files', 'LIB_data.txt');
    [f_lib, ~] = read_eis_file(lib);
    callback(fig, 'import_file', fig, lib);
    verifyEqual(testCase, str2double(get(fields, 'String')), suggestion(f_lib), 'RelTol', 1e-12);
    callback(fig, 'import_file', fig, d.file);

    % a range equal to the measured window: no margin, and no warning either
    policy = struct('mode', 'custom_range', 'tau_min_s', 1.6e-5, 'tau_max_s', 1.6, 'points_per_decade', 8);
    set(fields, {'String'}, {'1.6e-5'; '1.6'; '8'});
    callback(fig, 'tau_grid_Callback', h.tau_grid_density);
    verifyWarningFree(testCase, @() callback(fig, 'regularization_button_Callback', fig));
    h = guidata(fig);
    verifyEqual(testCase, h.result.fit.tau_basis, make_tau_grid([], policy), 'RelTol', 1e-12);
    fit = fit_drt(d.freq, d.Z, struct('tau_grid', policy));
    verifyEqual(testCase, h.result.fit.x, fit.x, 'AbsTol', 1e-12*max(fit.x));
    verifyEqual(testCase, get(h.tau_grid_info, 'String'), 'margin: fast -0.00, slow +0.00 dec');
    % an edited range does not carry over to another file: importing resets
    % it to the suggestion for the new data
    callback(fig, 'import_file', fig, lib);
    verifyEqual(testCase, str2double(get(fields, 'String')), suggestion(f_lib), 'RelTol', 1e-12);
    policy_lib = guidata(fig).tau_grid_policy;
    verifyEqual(testCase, [policy_lib.tau_min_s; policy_lib.tau_max_s; ...
        policy_lib.points_per_decade], suggestion(f_lib), 'RelTol', 1e-12);
    verifyFalse(testCase, isfield(guidata(fig), 'tau_grid_custom'));
    callback(fig, 'import_file', fig, d.file);
    verifyEqual(testCase, str2double(get(fields, 'String')), suggestion(d.freq), 'RelTol', 1e-12);
    set(fields, {'String'}, {'1.6e-5'; '1.6'; '8'});
    callback(fig, 'tau_grid_Callback', h.tau_grid_density);
    callback(fig, 'regularization_button_Callback', fig);

    % an invalid range is refused and the previous one restored
    set(h.tau_grid_max, 'String', '1e-6');
    callback(fig, 'tau_grid_Callback', h.tau_grid_max);
    verify_dialog(testCase, 'Invalid Relaxation-Time Grid');
    verifyEqual(testCase, get(h.tau_grid_max, 'String'), '1.6');
    verifyEqual(testCase, guidata(fig).method_tag, 'simple');
end


function testImaginaryConventionReimport(testCase)
    % A file without a header that stores -Z'': Auto reads it as signed Z'',
    % with the wrong sign; choosing -Z'' imports the same file again, flips
    % the sign of Z'' and clears the earlier result
    d = testCase.TestData;
    fig = d.fig;
    file = fullfile(d.folder, 'no_header.txt');
    writelines(compose('%.17g\t%.17g\t%.17g', [d.freq, real(d.Z), -imag(d.Z)]), file);
    sentence = [' Most imaginary values are positive: if the file stores -Z'''', ' ...
        'choose "-Z'''' (positive Nyquist convention)" in Imaginary Column.'];
    callback(fig, 'import_file', fig, file);
    h = guidata(fig);
    verifyEqual(testCase, h.Z_0, conj(d.Z), 'AbsTol', 1e-12);
    verifyEqual(testCase, h.import_info.imaginary_convention, 'signed_Z_double_prime');
    % the import goes through, and the status line (in full in its tooltip)
    % says what to choose
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), ...
        ['Imported no_header.txt: 21 frequencies' sprintf(', %.3g Hz to %.3g Hz.', ...
        max(d.freq), min(d.freq)) sentence]);
    verifyTrue(testCase, h.import_info.mostly_positive_imaginary);
    callback(fig, 'regularization_button_Callback', fig);
    verifyEqual(testCase, guidata(fig).method_tag, 'simple');

    set(h.imaginary_convention, 'Value', 3);
    callback(fig, 'imaginary_convention_Callback', h.imaginary_convention);
    verifyEmpty(testCase, suite_figures(testCase, 'Name', 'Import Error'));
    h = guidata(fig);
    verifyEqual(testCase, h.Z_0, d.Z, 'AbsTol', 1e-12);
    verifyEqual(testCase, h.Z, d.Z, 'AbsTol', 1e-12);
    verifyEqual(testCase, h.import_info.imaginary_convention, 'negative_Z_double_prime');
    verifyEqual(testCase, h.method_tag, 'none');
    verifyEmpty(testCase, h.result);
    verify_enabled(testCase, h, true, false);
    verifySubstring(testCase, get(h.selection_status, 'String'), 'Imported no_header.txt: 21 frequencies');
    verifyFalse(testCase, contains(get(h.selection_status, 'Tooltip'), sentence));
    line = findobj(h.axes_panel_drt, 'Type', 'line');
    verifyEqual(testCase, line.YData(:), -imag(d.Z), 'AbsTol', 1e-12);

    % a fit of the re-imported data is the fit of the signed file, and the
    % export header names the convention used
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.result.fit.x, fit_drt(d.freq, d.Z).x, 'AbsTol', 1e-12*max(h.result.fit.x));
    export = fullfile(d.folder, 'reimported.csv');
    callback(fig, 'export_drt_file', fig, export, 'fine');
    verifySubstring(testCase, fileread(export), sprintf('# imaginary_convention: negative_Z_double_prime\n'));

    % the next import uses the menu as well
    callback(fig, 'import_file', fig, file);
    verifyEqual(testCase, guidata(fig).Z_0, d.Z, 'AbsTol', 1e-12);
end


function testImaginaryConventionConflict(testCase)
    % A header that says -Z'' with Z'' (signed) chosen: the import error
    % dialog, and the menu, the data and the result stay as they were
    d = testCase.TestData;
    fig = d.fig;
    file = fullfile(d.folder, 'negative_header.csv');
    writelines(["frequency_Hz, Z', -Z''"; compose('%.12g, %.12g, %.12g', ...
        [d.freq, real(d.Z), -imag(d.Z)])], file);
    callback(fig, 'import_file', fig, file);
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.import_info.imaginary_convention, 'negative_Z_double_prime');
    verifyEqual(testCase, h.Z_0, d.Z, 'AbsTol', 1e-9);
    before = h;

    set(h.imaginary_convention, 'Value', 2);
    callback(fig, 'imaginary_convention_Callback', h.imaginary_convention);
    verify_dialog(testCase, 'Import Error', ['The imaginary convention option ' ...
        '''signed_Z_double_prime'' conflicts with the file, which says ''negative_Z_double_prime''.']);
    h = guidata(fig);
    verifyEqual(testCase, get(h.imaginary_convention, 'Value'), 1);
    verifyEqual(testCase, h.imaginary_previous, 1);
    verifyEqual(testCase, {h.Z_0, h.freq_0, h.import_info, h.method_tag, h.result}, ...
        {before.Z_0, before.freq_0, before.import_info, 'simple', before.result});
    verify_enabled(testCase, h, true, true);

    % -Z'' agrees with the header: imported again, and the result is cleared
    set(h.imaginary_convention, 'Value', 3);
    callback(fig, 'imaginary_convention_Callback', h.imaginary_convention);
    verifyEmpty(testCase, suite_figures(testCase, 'Name', 'Import Error'));
    h = guidata(fig);
    verifyEqual(testCase, {h.import_info.imaginary_convention, h.method_tag}, ...
        {'negative_Z_double_prime', 'none'});
    verifyEqual(testCase, h.Z_0, before.Z_0);
end


function testImportOfDrtExportRefused(testCase)
    % The DRT export chosen in place of the data: the import error dialog,
    % and the data and the result stay as they were
    d = testCase.TestData;
    fig = d.fig;
    callback(fig, 'regularization_button_Callback', fig);
    export = fullfile(d.folder, 'drt.csv');
    callback(fig, 'export_drt_file', fig, export, 'fine');
    before = guidata(fig);
    callback(fig, 'import_file', fig, export);
    % errordlg also breaks the long path; compare without the line breaks
    dialog = suite_figures(testCase, 'Name', 'Import Error');
    verifyNumElements(testCase, dialog, 1);
    text = cellstr(get(findall(dialog, 'Tag', 'MessageBox'), 'String'));
    verifyEqual(testCase, strrep(strjoin(strtrim(text), ''), ' ', ''), ...
        strrep(sprintf(['"%s" is a DRTtools export of a DRT (columns tau_s, gamma_ohm), ' ...
        'not a spectrum; import the measured data, or a fitted-EIS export.'], export), ' ', ''));
    delete(dialog);
    h = guidata(fig);
    verifyEqual(testCase, {h.freq_0, h.Z_0, h.freq, h.Z, h.import_info, h.method_tag, h.result}, ...
        {before.freq_0, before.Z_0, before.freq, before.Z, before.import_info, 'simple', before.result});
    verify_enabled(testCase, h, true, true);
end


function testCancelBayesianRun(testCase)
    % progress_fn is called about 20 times, does not change the chain, and
    % true cancels; the GUI Cancel button stops a run and restores the GUI
    d = testCase.TestData;
    calls = 0;
    sample = @(varargin) HMC_exact(eye(3), zeros(3, 1), eye(3), ones(3, 1), false, 4000, ones(3, 1), varargin{:});
    rng(1);
    X = sample([], @(i, total) count(i, total, ''));
    rng(1);
    verifyEqual(testCase, X, sample());
    verifyEqual(testCase, calls, 20);
    cancel = struct('progress_fn', @(~, ~, ~) true);
    verifyError(testCase, @() sample_drt_posterior(fit_drt(d.freq, d.Z), setfield(cancel, 'total_draws', 4000)), ...
        'DRTtools:OperationCancelled');
    verifyError(testCase, @() fit_bht(d.freq, d.Z, cancel), 'DRTtools:OperationCancelled');
    verifyError(testCase, @() select_lambda_cv(d.freq, d.Z, [], cancel), 'DRTtools:OperationCancelled');

    fig = d.fig;
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    result = h.result;
    set(h.sample_number, 'String', '4000');
    % a timer clicks Cancel as soon as the run shows its busy row
    clicker = timer('ExecutionMode', 'fixedSpacing', 'Period', 0.01, ...
        'TimerFcn', @(t, ~) click_cancel(t, h));
    testCase.addTeardown(@() delete(clicker));
    start(clicker);
    callback(fig, 'bayesian_button_Callback', fig);
    stop(clicker);
    verifyEqual(testCase, clicker.UserData, {'off', 'on'});   % Start disabled, "Running..." shown
    verifyEmpty(testCase, suite_figures(testCase, 'Name', 'Bayesian Sampling Failed'));
    verifySubstring(testCase, get(h.operation_progress, 'String'), 'Bayesian posterior: transition ');
    h = guidata(fig);
    verifyEqual(testCase, h.result, result);
    verifySubstring(testCase, get(h.selection_status, 'String'), 'Run cancelled');
    verifyEqual(testCase, arrayfun(@(c) char(c.Visible), [h.operation_progress; h.running_signal; ...
        h.operation_cancel], 'UniformOutput', false), {'off'; 'off'; 'off'});
    verifyEqual(testCase, get([h.regularization_button; h.pushbutton27; h.value], 'Enable'), {'on'; 'on'; 'on'});
    verify_enabled(testCase, h, true, true);

    function stop_run = count(~, ~, ~)
        calls = calls + 1;
        stop_run = false;
    end
end


function testClosingWindowDuringRun(testCase)
    % closing the window while a run is busy stops the run quietly and the
    % window closes once the run has ended: no error and no dialog, whether
    % it is closed as the run starts or once the run reports progress
    fig = testCase.TestData.fig;
    close(fig);   % without a run the window closes at once
    verifyFalse(testCase, isgraphics(fig));
    for name = {'bayesian_button_Callback', 'BHT_button_Callback'}
        for when = {'start', 'progress'}
            label = [name{1} ', closed at ' when{1}];
            fig = DRTtools;
            callback(fig, 'import_file', fig, testCase.TestData.file);
            h = guidata(fig);
            set(h.sample_number, 'String', '4000');
            closer = timer('ExecutionMode', 'fixedSpacing', 'Period', 0.01, ...
                'TimerFcn', @(t, ~) close_when_busy(t, h, when{1}));
            testCase.addTeardown(@() delete(closer));
            start(closer);
            callback(fig, name{1}, fig);   % an error here fails the test
            stop(closer);
            verifyEqual(testCase, closer.UserData, true, label);   % the window was closed mid-run
            verifyFalse(testCase, isgraphics(fig), label);
            verifyEmpty(testCase, suite_figures(testCase), label);   % no dialog
        end
    end
end


% Close the GUI once its busy row is shown (WHEN 'start') or once the run
% has reported progress (WHEN 'progress', a "label: message" text).
function close_when_busy(t, h, when)
    if isempty(t.UserData) && isgraphics(h.operation_cancel) && h.operation_cancel.Visible && ...
            (strcmp(when, 'start') || contains(get(h.operation_progress, 'String'), ': '))
        t.UserData = true;
        close(h.figure1);
    end
end


function click_cancel(t, h)
    if h.operation_cancel.Visible && isempty(t.UserData)
        t.UserData = {get(h.pushbutton27, 'Enable'), char(h.running_signal.Visible)};
        feval(get(h.operation_cancel, 'Callback'), h.operation_cancel, []);
    end
end


function testSecondCallKeepsWindow(testCase)
    % DRTtools called again returns the open window and changes nothing in
    % it: no control is added or rebuilt, and the settings of every card,
    % the result, the plot and the window size stay; a run and the exports
    % work afterwards
    fig = testCase.TestData.fig;
    h = guidata(fig);
    kernels = drt_kernels();
    edits = {'dis_button', find(strcmp({kernels.name}, 'C2 Matern')), 'dis_button_Callback'; ...
        'derivative', 3, 'derivative_Callback'; 'value', '1e-2', 'value_Callback'; ...
        'sample_number', '5000', 'sample_number_Callback'; ...
        'shape', 2, 'shape_Callback'; 'coeff', '2', 'coeff_Callback'; ...
        'peak_num', '2', 'peak_num_Callback'; 'tau_grid_mode', 3, 'tau_grid_Callback'; ...
        'tau_grid_min', '1e-6', 'tau_grid_Callback'; 'tau_grid_max', '10', 'tau_grid_Callback'; ...
        'tau_grid_density', '8', 'tau_grid_Callback'};
    for k = 1:size(edits, 1)
        control = h.(edits{k, 1});
        if ischar(edits{k, 2})
            set(control, 'String', edits{k, 2});
        else
            set(control, 'Value', edits{k, 2});
        end
        callback(fig, edits{k, 3}, control);
    end
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'simple');
    verifyEqual(testCase, h.result.fit.tau_basis([1, end]), [1e-6; 10], 'RelTol', 1e-12);
    set(h.DRT_type, 'Value', 2);
    callback(fig, 'deconvolved_DRT_Callback', h.DRT_type);
    set(fig, 'Units', 'centimeters');
    before = window_state(fig);
    handles = guidata(fig);
    % every control has its own tag
    verifyEqual(testCase, before.tag_counts(~strcmp(before.tags, '')), ...
        ones(nnz(~strcmp(before.tags, '')), 1));

    for call = 1:2
        label = sprintf('call %d', call);
        verifyEqual(testCase, DRTtools, fig, label);
        drawnow;
        % MATLAB Online can briefly offset a full-width window on focus.
        % Wait for the host to finish placing it, then compare every field.
        started = tic;
        while ~isequal(get(fig, 'Position'), before.position) && toc(started) < 5
            pause(0.05);
        end
        after = window_state(fig);
        verifyNumElements(testCase, suite_figures(testCase), 1, label);
        verifyEqual(testCase, numel(after.controls), numel(before.controls), label);
        verifyEqual(testCase, after.tags, before.tags, label);
        verifyEqual(testCase, after.tag_counts, before.tag_counts, label);
        verifyEqual(testCase, after, before, label);
        verifyEqual(testCase, guidata(fig), handles, label);
    end
    verifyEqual(testCase, get(h.imaginary_convention, 'Value'), 1);
    verifyEqual(testCase, get([h.value; h.coeff; h.sample_number; h.peak_num], 'String'), ...
        {'1e-2'; '2'; '5000'; '2'});
    verifyEqual(testCase, cellfun(@popup, {h.dis_button, h.derivative, h.shape, h.tau_grid_mode}, ...
        'UniformOutput', false), {'C2 Matern', '2nd-order', 'Shape Factor', 'Custom range'});

    % the same settings give the same result, and it exports
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'simple');
    verifyEqual(testCase, h.result.fit.x, handles.result.fit.x, 'AbsTol', 1e-12*max(abs(handles.result.fit.x)));
    verifyEqual(testCase, numel(findall(fig, 'Type', 'uicontrol')), numel(before.controls));
    verify_exports(testCase, fig, h.result.fit, struct());
end


function testSecondCallDuringRun(testCase)
    % DRTtools called while a Bayesian run is busy returns the window and
    % leaves the run going on to its result; no control is added
    fig = testCase.TestData.fig;
    h = guidata(fig);
    set(h.sample_number, 'String', '4000');
    callback(fig, 'sample_number_Callback', h.sample_number);
    count = numel(findall(fig, 'Type', 'uicontrol'));
    caller = timer('ExecutionMode', 'fixedSpacing', 'Period', 0.01, ...
        'TimerFcn', @(t, ~) call_when_busy(t, h));
    testCase.addTeardown(@() delete(caller));
    start(caller);
    callback(fig, 'bayesian_button_Callback', fig);   % an error here fails the test
    stop(caller);
    verifyEqual(testCase, caller.UserData, {fig, 'on', count});   % called while busy; the busy row stayed
    verifyEmpty(testCase, suite_figures(testCase, 'Name', 'Bayesian Sampling Failed'));
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'credit');
    verifyEqual(testCase, h.result.posterior.total_draws, 4000);
    verifySubstring(testCase, get(h.selection_status, 'String'), '4000 draws');
    verifyEqual(testCase, arrayfun(@(c) char(c.Visible), [h.operation_progress; h.running_signal; ...
        h.operation_cancel], 'UniformOutput', false), {'off'; 'off'; 'off'});
    verifyEqual(testCase, numel(findall(fig, 'Type', 'uicontrol')), count);
end


% Call DRTtools once the busy row of a run is shown; record the returned
% window, whether the busy row is still shown and the control count.
function call_when_busy(t, h)
    if isempty(t.UserData) && h.operation_cancel.Visible
        fig = DRTtools;
        t.UserData = {fig, char(h.operation_cancel.Visible), ...
            numel(findall(h.figure1, 'Type', 'uicontrol'))};
    end
end


% The controls of FIG with their tags and settings, the tag counts, the
% lines and labels of the plot and the window position.
function state = window_state(fig)
    controls = findall(fig, 'Type', 'uicontrol');
    state.controls = controls;
    state.properties = get(controls, {'Tag', 'Style', 'String', 'Value', 'Enable', 'Visible', ...
        'Position', 'BackgroundColor', 'ForegroundColor', 'Tooltip'});
    [state.tags, ~, index] = unique({controls.Tag}');
    state.tag_counts = accumarray(index, 1);
    ax = guidata(fig).axes_panel_drt;
    lines = findall(ax, 'Type', 'line');
    state.lines = get(lines, {'XData', 'YData', 'Color', 'LineStyle', 'Marker'});
    state.labels = {ax.XLabel.String, ax.YLabel.String, ax.XLim, ax.YLim};
    state.position = get(fig, 'Position');
end


% Draw DRT-menu entry V and check the curve against DRT_DISPLAY of GAMMA,
% and the axis labels; returns the display x, y and the menu's type codes.
function [x, y, codes] = verify_drt_view(testCase, fig, v, tau, gamma)
    codes = [1, 2, 5, 3, 4, 6];   % menu order
    h = guidata(fig);
    set(h.DRT_type, 'Value', v);
    callback(fig, 'deconvolved_DRT_Callback', h.DRT_type);
    [x, y, labels] = drt_display(tau, gamma, codes(v));
    lines = findobj(h.axes_panel_drt, 'Type', 'line', 'Color', [0.12, 0.12, 0.12]);
    verifyEqual(testCase, [lines(1).XData(:), lines(1).YData(:)], [x, y]);
    verifyEqual(testCase, {h.axes_panel_drt.XLabel.String, h.axes_panel_drt.YLabel.String}, tex(labels));
    limits = xlim(h.axes_panel_drt);
    verifyEqual(testCase, log10(limits), round(log10(limits)), 'AbsTol', 1e-12);
end


% The GUI exports equal the public export functions on the same result.
function verify_exports(testCase, fig, source, opts)
    h = guidata(fig);
    folder = testCase.TestData.folder;
    codes = [1, 2, 5, 3, 4, 6];
    set(h.DRT_type, 'Value', 4);
    opts.drt_type = codes(4);
    opts.import_info = h.import_info;
    for mode = {'fine', 'measurement'}
        gui_file = fullfile(folder, ['gui_' mode{1} '.csv']);
        callback(fig, 'export_drt_file', fig, gui_file, mode{1});
        export_drt(fullfile(folder, 'api.csv'), source, mode{1}, opts);
        verifyEqual(testCase, fileread(gui_file), fileread(fullfile(folder, 'api.csv')));
    end
    callback(fig, 'export_fit_file', fig, fullfile(folder, 'gui_fit.txt'));
    export_fit_eis(fullfile(folder, 'api_fit.txt'), source, struct('import_info', h.import_info));
    verifyEqual(testCase, fileread(fullfile(folder, 'gui_fit.txt')), fileread(fullfile(folder, 'api_fit.txt')));
    for extension = {'.fig', '.png'}
        callback(fig, 'save_figure_file', fig, fullfile(folder, ['drt' extension{1}]));
        verifyTrue(testCase, isfile(fullfile(folder, ['drt' extension{1}])));
        if strcmp(extension{1}, '.png')
            verify_png(testCase, fullfile(folder, 'drt.png'));
        end
    end
    verifyEmpty(testCase, suite_figures(testCase, 'Name', 'Export Error'));
end


% The label macros as the characters drawn.
function text = tex(text)
    macros = {'\minus', char(8722); '\dprime', char(8243); '\prime', char(8242); '\degsign', char(176)};
    for k = 1:size(macros, 1)
        text = strrep(text, macros{k, 1}, macros{k, 2});
    end
end


function testAutomaticRunPressedTwiceGivesTheSameNotes(testCase)
    % The grid of the lambda search is checked at lambda = 1e-3, not at the
    % lambda field, which shows the previous selection after an automatic
    % run: pressing the same run twice gives the same notes and export
    % header.
    d = testCase.TestData;
    fig = d.fig;
    root = fileparts(mfilename('fullpath'));
    callback(fig, 'import_file', fig, fullfile(root, 'fixtures', 'boundary20', 'C10.csv'));
    h = guidata(fig);
    set(h.selection_mode, 'Value', 2);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    texts = cell(1, 2);
    headers = cell(1, 2);
    for k = 1:2
        callback(fig, 'regularization_button_Callback', fig);
        h = guidata(fig);
        texts{k} = get(h.selection_status, 'Tooltip');
        file = fullfile(d.folder, sprintf('run%d.csv', k));
        callback(fig, 'export_drt_file', fig, file, 'fine');
        headers{k} = regexprep(fileread(file), '(?m)^# created: .*?\n', '');
    end
    verifyNotEqual(testCase, guidata(fig).lambda, 1e-3);
    verifyEqual(testCase, texts{2}, texts{1});
    verifyEqual(testCase, headers{2}, headers{1});
end


function testBayesianAfterAutomaticExtendIsReselected(testCase)
    % C17 in automatic mode: the extend button reselects lambda on the new
    % grid; a Bayesian run there fits at that lambda and is labelled
    % "lambda reselected". After a manual change of lambda it is not.
    d = testCase.TestData;
    fig = d.fig;
    root = fileparts(mfilename('fullpath'));
    callback(fig, 'import_file', fig, fullfile(root, 'fixtures', 'boundary20', 'C17.csv'));
    h = guidata(fig);
    set(h.sample_number, 'String', '4000');
    callback(fig, 'sample_number_Callback', h.sample_number);
    set(h.selection_mode, 'Value', 2);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'on');
    callback(fig, 'extend_grid_Callback', h.extend_grid);
    h = guidata(fig);
    verifyTrue(testCase, h.result.fit.grid_extension.lambda_reselected);
    selected = h.lambda;
    callback(fig, 'bayesian_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'credit');
    verifyEqual(testCase, h.result.fit.lambda, selected);
    verifyTrue(testCase, h.result.fit.grid_extension.lambda_reselected);
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), ...
        ['extended ' char(964) ' grid, lambda reselected']);
    set(h.selection_mode, 'Value', 1);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    set(h.value, 'String', '1e-4');
    callback(fig, 'value_Callback', h.value);
    callback(fig, 'bayesian_button_Callback', fig);
    h = guidata(fig);
    verifyFalse(testCase, h.result.fit.grid_extension.lambda_reselected);
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), 'lambda not reselected');
end


function testBayesianExtendInAutomaticModeReselectsLambda(testCase)
    % C17 in automatic mode: simple run, a Bayesian result on the same grid,
    % then the extend button of that result. The rerun selects lambda and
    % the penalty order on the extended grid as the simple run does, then
    % samples. A Bayesian run started by its own button keeps the lambda in
    % use.
    d = testCase.TestData;
    fig = d.fig;
    [first, h] = bayesian_result_of_c17(testCase, fig);
    grid = h.result.fit.diagnostics.suggested_grid;
    verifyNotEmpty(testCase, grid);

    callback(fig, 'extend_grid_Callback', h.extend_grid);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'credit');
    verifyEqual(testCase, h.tau_grid_policy, grid);
    % the selection that the simple run makes on the extended grid
    base = first.fit_options;
    base.tau_grid = grid;
    base.lambda = 1e-3;   % SELECTION_CHECK_LAMBDA of the GUI
    kernel = drt_kernels(base.rbf_type);
    expected = select_lambda_cv(h.freq, h.Z, base, struct('rule', 'minimum_mean', ...
        'penalty_orders', intersect(kernel.orders, [1, 2])));
    fit = h.result.fit;
    verifyNotEqual(testCase, expected.lambda, first.lambda);
    verifyEqual(testCase, [fit.lambda, h.lambda], [expected.lambda, expected.lambda]);
    verifyEqual(testCase, fit.penalty_type, expected.fit_options.penalty_type);
    verifyEqual(testCase, popup(h.derivative), strtok(expected.fit_options.penalty_type));
    verifyEqual(testCase, h.result.selection.lambda, expected.lambda);
    verifyEqual(testCase, h.result.selection.fit_options.tau_grid, grid);
    verifyTrue(testCase, fit.grid_extended);
    verifyTrue(testCase, fit.grid_extension.lambda_reselected);
    verifyNotEmpty(testCase, h.result.posterior);
    text = get(h.selection_status, 'Tooltip');
    verifySubstring(testCase, text, 'Bayesian DRT. Automatic selected: ');
    verifySubstring(testCase, text, ['extended ' char(964) ' grid, lambda reselected']);
    verifySubstring(testCase, text, ' draws in ');
    % the export header records the selection and the reselection
    file = fullfile(d.folder, 'bayes.csv');
    callback(fig, 'export_drt_file', fig, file, 'fine');
    header = fileread(file);
    verifySubstring(testCase, header, sprintf('# selection_rule: minimum_mean\n'));
    verifySubstring(testCase, header, sprintf('# lambda_reselected: 1\n'));
    % the Bayesian button on that grid keeps the selected lambda and the
    % selection behind it
    selected = h.result.selection;
    callback(fig, 'bayesian_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'credit');
    verifyEqual(testCase, h.result.fit.lambda, expected.lambda);
    verifyEqual(testCase, h.result.selection, selected);
    verifyTrue(testCase, h.result.fit.grid_extension.lambda_reselected);
end


function testCancelBayesianExtendKeepsTheLambda(testCase)
    % A cancel of the Bayesian rerun of the extend button, in the selection
    % or in the sampling, publishes no result and leaves the lambda shown
    % and the record of the last selection as they were.
    fig = testCase.TestData.fig;
    for phase = {'Automatic selection: ', 'Bayesian posterior: transition '}
        [~, before] = bayesian_result_of_c17(testCase, fig);
        clicker = timer('ExecutionMode', 'fixedSpacing', 'Period', 0.01, ...
            'TimerFcn', @(t, ~) click_cancel_at(t, before, phase{1}));
        testCase.addTeardown(@() delete(clicker));
        start(clicker);
        callback(fig, 'extend_grid_Callback', before.extend_grid);
        stop(clicker);
        verifyTrue(testCase, isequal(clicker.UserData, true), phase{1});
        h = guidata(fig);
        verifySubstring(testCase, get(h.operation_progress, 'String'), phase{1});
        verifySubstring(testCase, get(h.selection_status, 'String'), 'Run cancelled', phase{1});
        verifyEmpty(testCase, suite_figures(testCase, 'Name', 'DRT Fit Failed'));
        verifyEmpty(testCase, suite_figures(testCase, 'Name', 'Bayesian Sampling Failed'));
        % the extend button switched the grid and cleared the result, as for
        % every analysis; the cancelled run changed nothing
        verifyEqual(testCase, h.method_tag, 'none', phase{1});
        verifyEqual(testCase, h.lambda, before.lambda, phase{1});
        verifyEqual(testCase, get(h.value, 'String'), get(before.value, 'String'), phase{1});
        verifyEqual(testCase, h.selected_with, before.selected_with, phase{1});
        verifyEqual(testCase, arrayfun(@(c) char(c.Visible), [h.operation_progress; ...
            h.running_signal; h.operation_cancel], 'UniformOutput', false), ...
            {'off'; 'off'; 'off'}, phase{1});
    end
end


function [first, h] = bayesian_result_of_c17(testCase, fig)
% C17 with 4000 draws: an automatic (minimum-mean CV) simple run, whose
% selection is FIRST, then a Bayesian result on the same grid with a
% flagged grid check, shown in automatic mode. The Bayesian run is made at
% lambda = 1e-3 in manual mode: at the selected lambda (2.1e-7) on this grid
% the sampler stops with DRTtools:HMCChainStuck. Switching the mode keeps
% the result.
    root = fileparts(mfilename('fullpath'));
    callback(fig, 'import_file', fig, fullfile(root, 'fixtures', 'boundary20', 'C17.csv'));
    h = guidata(fig);
    set(h.sample_number, 'String', '4000');
    callback(fig, 'sample_number_Callback', h.sample_number);
    set(h.selection_mode, 'Value', 2);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    first = h.result.selection;
    set(h.selection_mode, 'Value', 1);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    set(h.value, 'String', '1e-3');
    callback(fig, 'value_Callback', h.value);
    callback(fig, 'bayesian_button_Callback', fig);
    h = guidata(fig);
    set(h.selection_mode, 'Value', 2);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'credit');
    verifyEqual(testCase, h.result.fit.lambda, 1e-3);
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'on');
end


function click_cancel_at(t, h, phase)
% Click Cancel once the progress row shows PHASE.
    if isempty(t.UserData) && h.operation_cancel.Visible && ...
            contains(get(h.operation_progress, 'String'), phase)
        t.UserData = true;
        feval(get(h.operation_cancel, 'Callback'), h.operation_cancel, []);
    end
end


function testExtensionRecordBelongsToItsAnalysis(testCase)
    % After the extend button of a DRT fit, a BHT on the same grid is a run
    % on a custom grid: it does not carry the DRT fit's pinned peaks and
    % reason. The DRT runs on that grid do.
    d = testCase.TestData;
    fig = d.fig;
    root = fileparts(mfilename('fullpath'));
    callback(fig, 'import_file', fig, fullfile(root, 'fixtures', 'boundary20', 'C17.csv'));
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    callback(fig, 'extend_grid_Callback', h.extend_grid);
    h = guidata(fig);
    verifyTrue(testCase, h.result.fit.grid_extended);
    callback(fig, 'BHT_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'BHT');
    verifyFalse(testCase, h.result.bht.grid_extended);
    verifyFalse(testCase, contains(get(h.selection_status, 'Tooltip'), ['extended ' char(964)]));
    file = fullfile(d.folder, 'bht.csv');
    callback(fig, 'export_drt_file', fig, file, 'fine');
    verifySubstring(testCase, fileread(file), sprintf('# grid_extended: 0\n'));
    callback(fig, 'regularization_button_Callback', fig);
    verifyTrue(testCase, guidata(fig).result.fit.grid_extended);
end


function testSearchGridNoteNamesTheSideAndTheButton(testCase)
    % The base fit of the lambda search lacks support, but the fit at the
    % selected lambda shows no pinned peak and no flagged check: the note
    % names the side and the extend button, and the button offers the grid
    % suggested for the search.
    state = warning('off', 'DRTtools:GridSupport');
    testCase.addTeardown(@() warning(state));
    [freq, Z] = boundary20_case('C10');
    base = fit_drt(freq, Z);
    verifyTrue(testCase, base.diagnostics.grid_check.flagged);
    [freq, Z] = boundary20_case('C01');
    fit = fit_drt(freq, Z);
    sel = struct('grid_diagnostics', base.diagnostics, 'grid_extended', false);
    notes = DRTtools('grid_notes', fit, sel);
    verifyEqual(testCase, notes{1}, ['the grid of the lambda search lacks support on the ' ...
        'fast side (' char(964) ' grid: extend & refit)']);
    handles = struct('result', struct('fit', fit, 'selection', sel));
    verifyEqual(testCase, DRTtools('suggested_grid_of', handles), base.diagnostics.suggested_grid);
    % a search grid with support gives no note and no button
    sel.grid_diagnostics = fit.diagnostics;
    verifyFalse(testCase, any(contains(DRTtools('grid_notes', fit, sel), 'lambda search')));
    verifyEmpty(testCase, DRTtools('suggested_grid_of', struct('result', ...
        struct('fit', fit, 'selection', sel))));
end


function testFailedGridCheckIsNoted(testCase)
    % a grid check whose refit failed is stated in the status notes
    [freq, Z] = boundary20_case('C01');
    fit = fit_drt(freq, Z);
    fit.diagnostics.grid_check.failed = true;
    fit.diagnostics.grid_check.failure = 'The constrained least-squares solve failed.';
    verifyTrue(testCase, any(strcmp(DRTtools('grid_notes', fit, []), ...
        'grid check failed, grid not checked')));
    lastwarn('The grid-support check could not refit the data.', 'DRTtools:GridCheckFailed');
    verifyEmpty(testCase, DRTtools('warning_note'));
    lastwarn('');
end


function testBhtConvergenceNoteSurvivesTheGridCheck(testCase)
    % The BHT convergence and bound warnings are read from the result, so
    % the grid-check warning raised after them cannot hide them; warning_note
    % leaves them out, since the notes state them.
    bht = bht_with_flagged_check();
    bht.out_dict_imag.exitflag = 0;
    bht.out_dict_real.at_bound = [true; false; false];
    notes = DRTtools('bht_notes', bht);
    verifySubstring(testCase, notes{1}, 'grid lacks support on the fast side');
    verifyTrue(testCase, any(strcmp(notes, 'imaginary hyperparameter search not converged')));
    verifyTrue(testCase, any(strcmp(notes, 'real sigma_n at the search bound')));
    lastwarn('The BHT imaginary hyperparameter search did not converge.', 'DRTtools:BHTNotConverged');
    verifyEmpty(testCase, DRTtools('warning_note'));
    lastwarn('');
end


function bht = bht_with_flagged_check()
% A BHT of C10 with a flagged grid check, converged and inside the bounds.
    state = warning;
    restore = onCleanup(@() warning(state));
    for id = strcat('DRTtools:', {'GridSupport', 'GridEdgePeak', 'BHTNotConverged', ...
            'BHTHyperparameterBoundary'})
        warning('off', id{1});
    end
    [freq, Z] = boundary20_case('C10');
    bht = fit_bht(freq, Z, struct('max_attempts', 2, 'num_mc_samples', 100));
    for part = {'out_dict_real', 'out_dict_imag'}
        bht.(part{1}).exitflag = 1;
        bht.(part{1}).at_bound = false(3, 1);
    end
end


function testSamplingAndPeakNotesShowEveryWarning(testCase)
    % The status notes are read from the posterior and the peak report, so
    % LowEffectiveTailSupport does not hide HMCNotConverged and
    % HMCReflectionLimit, nor NoPositivePeakResidual PeakFitNotConverged.
    % Stand-ins of sample_drt_posterior and fit_gaussian_peaks (first on the
    % path) make every warning apply.
    fig = testCase.TestData.fig;
    stand_in(testCase, 'sample_drt_posterior', '[post, draws] = sample_drt_posterior(fit, opts)', ...
        {'[post, draws] = s.original(fit, opts);', ...
        'post.capped_transitions = 3; post.rhat_max = 1.2; post.ess_min = 100;', ...
        'warning(''DRTtools:HMCReflectionLimit'', ''capped'');', ...
        'warning(''DRTtools:HMCNotConverged'', ''not mixed'');', ...
        'warning(''DRTtools:LowEffectiveTailSupport'', ''low tail support'');'});
    stand_in(testCase, 'fit_gaussian_peaks', '[p, g, report] = fit_gaussian_peaks(tau, gamma, count, opts)', ...
        {'[p, g, report] = s.original(tau, gamma, count, opts);', ...
        'report.exitflags(1) = 0; report.peak_count = count + 1;', ...
        'warning(''DRTtools:PeakFitNotConverged'', ''not converged'');', ...
        'warning(''DRTtools:NoPositivePeakResidual'', ''no residual'');'});
    h = guidata(fig);
    set(h.sample_number, 'String', '4000');
    callback(fig, 'sample_number_Callback', h.sample_number);
    callback(fig, 'bayesian_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'credit');
    text = get(h.selection_status, 'Tooltip');
    verifySubstring(testCase, text, ['Check: 3 HMC trajectories capped at max_reflections; ' ...
        'chains not mixed (R-hat above 1.05); low tail support, 0.5 effective draws per 0.5% tail.']);
    verifyFalse(testCase, contains(text, 'Warning:'));

    callback(fig, 'peak_analysis_Callback', fig);   % after a Bayesian result: a message
    verifyEqual(testCase, guidata(fig).method_tag, 'credit');
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), ...
        'Peak Fit applies to a simple DRT fit, not to the Bayesian result shown');
    callback(fig, 'regularization_button_Callback', fig);
    set(h.peak_num, 'String', '2');
    callback(fig, 'peak_num_Callback', h.peak_num);
    callback(fig, 'peak_analysis_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'peak');
    text = get(h.selection_status, 'Tooltip');
    verifySubstring(testCase, text, 'peak fit 1 not converged; no positive residual after 2 of 3 peaks.');
    verifyFalse(testCase, contains(text, 'Warning:'));

    % the notes and the sampler text from the local functions
    post = struct('capped_transitions', 0, 'rhat_max', 1.001, 'ess_min', 1e4, ...
        'interval_probability', 0.99);
    verifyEmpty(testCase, DRTtools('posterior_notes', post));
    verifyEqual(testCase, DRTtools('sampler_text', struct('sampler', 'rejection', ...
        'proposal_acceptance_rate', 0.0047)), 'rejection sampler, acceptance 0.47%');
    verifyEqual(testCase, DRTtools('sampler_text', struct('sampler', 'hmc', ...
        'proposal_acceptance_rate', NaN)), 'HMC sampler');
    verifyEmpty(testCase, DRTtools('peak_notes', struct('peak_count', 2, 'exitflags', [1, 2])));
end


function stand_in(testCase, name, signature, body)
% Put a stand-in NAME first on the path for the test: BODY runs with the
% original function as s.original; removed in teardown.
    folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture).Folder;
    key = ['DRTtools_test_' name];
    setappdata(groot, key, struct('original', str2func(name)));
    testCase.addTeardown(@() rmappdata(groot, key));
    fid = fopen(fullfile(folder, [name '.m']), 'w');
    fprintf(fid, '%s\n', ['function ' signature], ...
        sprintf('s = getappdata(groot, ''%s'');', key), body{:}, 'end');
    fclose(fid);
    testCase.applyFixture(matlab.unittest.fixtures.PathFixture(folder));
end


function testBayesianStartAfterAutomaticRunExportsTheSelection(testCase)
    % A Bayesian Start at the lambda of the last automatic simple run, with
    % the same settings, exports that selection (selection_*, rho and folds
    % lines). After a manual lambda it exports none.
    d = testCase.TestData;
    fig = d.fig;
    h = guidata(fig);
    set(h.sample_number, 'String', '4000');
    callback(fig, 'sample_number_Callback', h.sample_number);
    set(h.selection_mode, 'Value', 2);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    callback(fig, 'regularization_button_Callback', fig);
    sel = guidata(fig).result.selection;
    callback(fig, 'bayesian_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'credit');
    verifyEqual(testCase, h.result.selection, sel);
    verifyEqual(testCase, h.result.fit.lambda, sel.lambda);
    file = fullfile(d.folder, 'bayes.csv');
    callback(fig, 'export_drt_file', fig, file, 'fine');
    text = fileread(file);
    for key = {'selection_rule: minimum_mean', 'selection_rule_applied: ', 'selection_fallback: ', ...
            'rho: ', 'fold_count: ', 'folds: '}
        verifySubstring(testCase, text, ['# ' key{1}]);
    end
    verifyEmpty(testCase, suite_figures(testCase, 'Name', 'Export Error'));

    set(h.selection_mode, 'Value', 1);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    set(h.value, 'String', '1e-3');
    callback(fig, 'value_Callback', h.value);
    callback(fig, 'bayesian_button_Callback', fig);
    h = guidata(fig);
    verifyEmpty(testCase, h.result.selection);
    callback(fig, 'export_drt_file', fig, file, 'fine');
    verifyFalse(testCase, contains(fileread(file), '# selection_rule'));
end


function testMixedUnitImportShowsTheConversion(testCase)
    % A file with mixed impedance units: the Import Error
    % dialog gives the factor and which column to multiply, and the data
    % stay as they were
    d = testCase.TestData;
    fig = d.fig;
    before = guidata(fig);
    root = fileparts(fileparts(mfilename('fullpath')));
    file = fullfile(root, 'tests', 'fixtures', 'B_RC_mOhm_Ohm.csv');
    callback(fig, 'import_file', fig, file);
    verify_dialog(testCase, 'Import Error', caught_message(@() read_eis_file(file)));
    h = guidata(fig);
    verifyEqual(testCase, {h.freq_0, h.Z_0, h.import_info}, ...
        {before.freq_0, before.Z_0, before.import_info});
end


function testAreaSpecificUnitInAxesMenuAndNotes(testCase)
    % C10 of the Boundary-20 fixtures with its columns named in Ohm cm^2:
    % the import notice, the DRT-type menu, the axis labels and the R_inf
    % notes of the status line name the unit; the values are those of the
    % file in ohm. Another area-specific file keeps the unit; a file in ohm
    % shows ohm again.
    d = testCase.TestData;
    fig = d.fig;
    root = fileparts(mfilename('fullpath'));
    ohm = char(937);
    area = [ohm ' cm' char(178)];
    lines = splitlines(strtrim(fileread(fullfile(root, 'fixtures', 'boundary20', 'C10.csv'))));
    verifyEqual(testCase, lines{1}, 'freq_Hz,Zreal_ohm,Zimag_ohm');
    lines{1} = 'freq_Hz,Zreal (Ohm cm^2),Zimag (Ohm cm^2)';
    file = fullfile(d.folder, 'C10_area.csv');
    writelines(lines, file);
    callback(fig, 'import_file', fig, file);
    h = guidata(fig);
    verifyEqual(testCase, h.import_info.impedance_unit, area);
    [f_ohm, Z_ohm] = read_eis_file(fullfile(root, 'fixtures', 'boundary20', 'C10.csv'));
    verifyEqual(testCase, {h.freq_0, h.Z_0}, {f_ohm, Z_ohm});
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), ...
        [' Impedance in ' area ' (export columns keep the names _ohm).']);
    verifyFalse(testCase, contains(get(h.selection_status, 'Tooltip'), 'axes say'));
    menu = get(h.DRT_type, 'String');
    verifyEqual(testCase, menu(4:6), {['g_' char(964) ' (' area '/s) vs ' char(964) ' (s)']; ...
        ['g_f (' area '/Hz) vs f_char (Hz)']; ...
        ['g_1/' char(964) ' (' area ' s) vs 1/' char(964) ' (1/s)']});
    ax = h.axes_panel_drt;
    verifyEqual(testCase, {ax.XLabel.String, ax.YLabel.String}, ...
        tex({'{\itZ}\prime / \Omega cm^{2}', '\minus{\itZ}\dprime / \Omega cm^{2}'}));

    % the simple run at the start-up settings flags the grid (as for C10 in ohm)
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    check = h.result.fit.diagnostics.grid_check;
    verifyTrue(testCase, check.flagged);
    tooltip = get(h.selection_status, 'Tooltip');
    verifySubstring(testCase, tooltip, sprintf('R_inf %.4g -> %.4g %s if extended', check.R_inf, area));
    verifyFalse(testCase, contains(tooltip, 'ohm'));
    for view = {'Re_data_Callback', '{\itZ}\prime / \Omega cm^{2}'; ...
            'Residual_Im_Callback', '({\itZ}\dprime_{model} \minus {\itZ}\dprime_{exp}) / \Omega cm^{2}'}'
        callback(fig, view{1}, fig);
        verifyEqual(testCase, ax.YLabel.String, tex(view{2}), view{1});
    end
    set(h.DRT_type, 'Value', 4);
    callback(fig, 'deconvolved_DRT_Callback', h.DRT_type);
    verifyEqual(testCase, ax.YLabel.String, tex('{\itg}_{\tau}(\tau) / (\Omega cm^{2} s^{\minus1})'));
    % the R_inf trade-off note, and the notes of a result in ohm
    fit = h.result.fit;
    fit.diagnostics.R_inf_tradeoff = true;
    notes = DRTtools('grid_notes', fit, [], area);
    verifyTrue(testCase, any(strcmp(notes, sprintf('R_inf traded against fast area (sum %.4g %s)', ...
        fit.R_inf + fit.diagnostics.extrapolated_area(1), area))));
    notes = DRTtools('grid_notes', fit, []);
    verifyTrue(testCase, any(strcmp(notes, sprintf('R_inf traded against fast area (sum %.4g ohm)', ...
        fit.R_inf + fit.diagnostics.extrapolated_area(1)))));

    % another file in ohm cm^2 keeps the unit
    callback(fig, 'import_file', fig, fullfile(root, 'fixtures', 'area_unit', 'mat_area.csv'));
    h = guidata(fig);
    verifyEqual(testCase, h.import_info.impedance_unit, area);
    verifyEqual(testCase, ax.XLabel.String, tex('{\itZ}\prime / \Omega cm^{2}'));
    % a file in ohm: ohm labels and menu entries, and no unit notice
    callback(fig, 'import_file', fig, d.file);
    h = guidata(fig);
    verifyEqual(testCase, get(h.DRT_type, 'String'), DRTtools('drt_type_menu').');
    verifyEqual(testCase, get(h.DRT_type, 'String'), [menu(1:3); ...
        strrep(menu(4:6), area, ohm)]);
    verifyFalse(testCase, contains(get(h.selection_status, 'Tooltip'), 'Impedance in'));
    verifyEqual(testCase, {ax.XLabel.String, ax.YLabel.String}, ...
        tex({'{\itZ}\prime / \Omega', '\minus{\itZ}\dprime / \Omega'}));
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    verifyFalse(testCase, contains(get(h.selection_status, 'Tooltip'), area));
end


function testWithoutOptimizationToolbox(testCase)
    % An installation licensed for the Optimization Toolbox but without
    % optimoptions, fminunc and fmincon. The window opens and says so in
    % the status line; the simple fit runs; the BHT and peak buttons show
    % the DRTtools:MissingToolbox message. The probe of
    % check_optimization_toolbox stands in for the installation.
    delete(testCase.TestData.fig);
    previous = check_optimization_toolbox('probe', struct('licensed', @() true, ...
        'installed', @(name) false));
    testCase.addTeardown(@() check_optimization_toolbox('probe', previous));
    fig = DRTtools;
    h = guidata(fig);
    setup_message = caught_message(@() setup_drttools());
    first = ['Optimization Toolbox unavailable: the BHT and peak fits cannot run; the ' ...
        'simple and Bayesian fits work.'];
    verifySubstring(testCase, get(h.selection_status, 'String'), first);
    verifyEqual(testCase, get(h.selection_status, 'Tooltip'), [first ' ' setup_message]);
    verifySubstring(testCase, setup_message, 'The toolbox is licensed, but it is not installed');
    callback(fig, 'import_file', fig, testCase.TestData.file);
    callback(fig, 'regularization_button_Callback', fig);
    verifyEqual(testCase, guidata(fig).method_tag, 'simple');
    result = guidata(fig).result;
    callback(fig, 'BHT_button_Callback', fig);
    verify_dialog(testCase, 'BHT Fit Failed', caught_message(@() fit_bht( ...
        testCase.TestData.freq, testCase.TestData.Z)));
    callback(fig, 'peak_analysis_Callback', fig);
    verify_dialog(testCase, 'Peak Fit Failed', caught_message(@() fit_gaussian_peaks( ...
        result.fit.tau_fine, result.fit.gamma_fine, 1)));
    h = guidata(fig);
    verifyEqual(testCase, {h.method_tag, h.result}, {'simple', result});
end


function message = caught_message(fn)
    message = '';
    try
        fn();
    catch err
        message = err.message;
    end
end


function verify_enabled(testCase, h, data_views, result_actions)
    state = {'off', 'on'};
    verifyEqual(testCase, get([h.EIS_data, h.pushbutton34, h.pushbutton35, h.pushbutton29, ...
        h.pushbutton30], 'Enable'), repmat(state(1 + data_views), 5, 1));
    verifyEqual(testCase, get([h.pushbutton32, h.pushbutton33, h.deconvolved_DRT, h.pushbutton36, ...
        h.DRT_type, h.pushbutton21, h.pushbutton28, h.Save_butt], 'Enable'), ...
        repmat(state(1 + result_actions), 8, 1));
end


function verify_dialog(testCase, title, message)
    dialogs = suite_figures(testCase, 'Name', title);
    verifyNumElements(testCase, dialogs, 1);
    if nargin > 2
        % errordlg wraps the message into lines
        text = cellstr(get(findall(dialogs, 'Tag', 'MessageBox'), 'String'));
        verifyEqual(testCase, strjoin(strtrim(text), ' '), message);
    end
    delete(dialogs);
end


% Call a GUI callback as GUIDE does, with OBJECT as the calling control.
function callback(fig, name, object, varargin)
    DRTtools(name, object, [], guidata(fig), varargin{:});
end


function choice = popup(control)
    entries = get(control, 'String');
    choice = entries{get(control, 'Value')};
end

function testExtendGridButtonRefitsOnTheSuggestedRange(testCase)
    % A simple fit with a peak pinned to the fast end of the legacy grid
    % shows "tau grid: extend & refit"; the button switches to the suggested
    % custom range and refits, after which the peak is free and the button
    % hidden. The same works after a BHT run.
    d = testCase.TestData;
    fig = d.fig;
    f = logspace(5, -1, 61).';
    w = 2*pi*f;
    Z = 2 + 10./(1 + (1i*w*1.5e-6).^0.9) + 20./(1 + 1i*w*1e-2);
    file = fullfile(d.folder, 'fast_arc.csv');
    writelines(["freq,Zreal,Zimag"; compose('%.12g,%.12g,%.12g', [f, real(Z), imag(Z)])], file);
    callback(fig, 'import_file', fig, file);
    h = guidata(fig);
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'off');
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    grid = h.result.fit.diagnostics.suggested_grid;
    verifyNotEmpty(testCase, grid);
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'on');
    verifySubstring(testCase, get(h.selection_status, 'String'), 'extend & refit');
    callback(fig, 'extend_grid_Callback', h.extend_grid);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'simple');
    verifyEqual(testCase, h.tau_grid_policy, grid);
    verifyEqual(testCase, get(h.tau_grid_mode, 'Value'), 3);
    verifyEqual(testCase, str2double(get(h.tau_grid_min, 'String')), grid.tau_min_s);
    verifyEqual(testCase, min(h.result.fit.tau_basis), grid.tau_min_s, 'RelTol', 1e-12);
    verifyFalse(testCase, any(h.result.fit.diagnostics.pinned));
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'off');

    % BHT on the legacy grid: pinned, then extended
    set(h.tau_grid_mode, 'Value', 1);
    callback(fig, 'tau_grid_Callback', h.tau_grid_mode);
    callback(fig, 'BHT_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'BHT');
    verifyNotEmpty(testCase, h.result.bht.diagnostics.suggested_grid);
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'on');
    verifySubstring(testCase, get(h.selection_status, 'String'), 'pinned to the grid edge');
    callback(fig, 'extend_grid_Callback', h.extend_grid);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'BHT');
    verifyEqual(testCase, h.tau_grid_policy.mode, 'custom_range');
    verifyGreaterThan(testCase, h.result.bht.out_scores.s_res_re(1), 0.9);
end


function testFastGapCaseShowsTheGridAndExtends(testCase)
    % C10 of the Boundary-20 fixtures, a weak 0.1 ohm process at 2.5 us in
    % the 0.8-decade gap of the legacy grid, with the start-up settings
    % (lambda 1e-3, tau = 1/f): no peak is pinned, but the grid check is
    % flagged, the status line says so and the extend button is shown. The
    % refit on the extended grid at the same lambda is still displaced, as
    % the ext15 row of native_fits.csv predicts; at lambda 1e-5 on that grid
    % the target is within 0.10 decade of 2.5 us.
    d = testCase.TestData;
    fig = d.fig;
    root = fileparts(mfilename('fullpath'));
    callback(fig, 'import_file', fig, fullfile(root, 'fixtures', 'boundary20', 'C10.csv'));
    [~, ~, cs] = boundary20_case('C10');
    verifyEqual(testCase, cs.tau(cs.target), 2.5e-6, 'RelTol', 1e-12);
    h = guidata(fig);
    % the negative fast margin is drawn in the alert colour, and the
    % tooltip says what it means
    verifyEqual(testCase, get(h.tau_grid_info, 'String'), 'margin: fast -0.80, slow +0.80 dec');
    verifyEqual(testCase, get(h.tau_grid_info, 'ForegroundColor'), [0.70, 0.10, 0.10]);
    verifySubstring(testCase, get(h.tau_grid_info, 'Tooltip'), ['Processes in that part ' ...
        'of the measured band cannot be located']);

    verifyWarningFree(testCase, @() callback(fig, 'regularization_button_Callback', fig));
    h = guidata(fig);
    fit = h.result.fit;
    check = fit.diagnostics.grid_check;
    verifyFalse(testCase, any(fit.diagnostics.pinned));
    verifyTrue(testCase, check.flagged);
    verifyEqual(testCase, check.sides, -1);
    status = get(h.selection_status, 'String');
    verifySubstring(testCase, status, 'Check: grid lacks support on the fast side');
    verifySubstring(testCase, status, 'extend & refit');
    tooltip = get(h.selection_status, 'Tooltip');
    verifySubstring(testCase, tooltip, sprintf('R_inf %.4g -> %.4g ohm if extended', check.R_inf));
    % the GridSupport warning is in the Check part, not repeated
    verifyFalse(testCase, contains(tooltip, 'Warning'));
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'on');
    grid = fit.diagnostics.suggested_grid;

    callback(fig, 'extend_grid_Callback', h.extend_grid);
    h = guidata(fig);
    fit = h.result.fit;
    verifyEqual(testCase, h.tau_grid_policy, grid);
    verifyEqual(testCase, min(fit.tau_basis), grid.tau_min_s, 'RelTol', 1e-12);
    verifyLessThan(testCase, min(fit.tau_basis), 1/(2*pi*max(d.freq)));
    verifyTrue(testCase, fit.grid_extended);
    e = fit.grid_extension;
    verifyEqual(testCase, {e.first_grid.policy, e.reason, e.lambda_reselected, size(e.first_peaks, 1)}, ...
        {'reciprocal_frequency', 'grid_check', false, 0});
    verifyEqual(testCase, e.grid, grid);
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), ...
        ['Check: extended ' char(964) ' grid, lambda not reselected']);
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'off');
    native = readtable(fullfile(root, 'fixtures', 'boundary20', 'native_fits.csv'), ...
        'TextType', 'char');
    row = native(strcmp(native.case_id, 'C10') & strcmp(native.flow, 'fixed1e-3') & ...
        strcmp(native.grid, 'ext15'), :);
    s = boundary20_score(fit, cs);
    verifyEqual(testCase, s.status, row.status{1});
    verifyEqual(testCase, s.status, 'displaced');
    verifyEqual(testCase, log10(s.time_ratio), log10(row.time_ratio), 'AbsTol', 0.02);
    % the export records the extension
    file = fullfile(d.folder, 'c10.csv');
    callback(fig, 'export_drt_file', fig, file, 'fine');
    text = fileread(file);
    verifySubstring(testCase, text, sprintf(['# grid_extended: 1\n# first_grid_policy: ' ...
        'reciprocal_frequency\n']));
    verifySubstring(testCase, text, sprintf(['# grid_extension_reason: grid_check\n' ...
        '# lambda_reselected: 0\n']));

    % lambda 1e-5 on the extended grid, which stays in use
    set(h.value, 'String', '1e-5');
    callback(fig, 'value_Callback', h.value);
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    fit = h.result.fit;
    verifyEqual(testCase, fit.lambda, 1e-5);
    verifyEqual(testCase, min(fit.tau_basis), grid.tau_min_s, 'RelTol', 1e-12);
    verifyTrue(testCase, fit.grid_extended);
    s = boundary20_score(fit, cs);
    verifyEqual(testCase, s.status, 'recovered');
    verifyLessThanOrEqual(testCase, abs(log10(s.time_ratio)), 0.10);
end


function testFastGapCaseBhtShowsTheGridCheckAndExtends(testCase)
    % C10 in the BHT: no DRT peak is pinned, but the grid check of fit_bht
    % is flagged; the status line says so (without the R_inf of the fit_drt
    % proxy), the extend button reruns the BHT on the suggested grid and the
    % result records why.
    d = testCase.TestData;
    fig = d.fig;
    root = fileparts(mfilename('fullpath'));
    callback(fig, 'import_file', fig, fullfile(root, 'fixtures', 'boundary20', 'C10.csv'));
    callback(fig, 'BHT_button_Callback', fig);
    h = guidata(fig);
    bht = h.result.bht;
    verifyEmpty(testCase, bht.diagnostics.pinned_side);
    verifyTrue(testCase, bht.diagnostics.grid_check.flagged);
    status = get(h.selection_status, 'Tooltip');
    verifySubstring(testCase, status, ['Check: grid lacks support on the fast side (' ...
        char(964) ' grid: extend & refit).']);
    verifyFalse(testCase, contains(status, 'pinned'));
    verifyFalse(testCase, contains(status, 'R_inf'));
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'on');
    grid = bht.diagnostics.suggested_grid;
    % first_peaks: the peaks pinned in either part, even
    % when no end is pinned in both
    first = bht.diagnostics;
    first_peaks = [first.peaks_re(first.pinned_re, :); first.peaks_im(first.pinned_im, :)];

    callback(fig, 'extend_grid_Callback', h.extend_grid);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'BHT');
    bht = h.result.bht;
    verifyEqual(testCase, h.tau_grid_policy, grid);
    verifyTrue(testCase, bht.grid_extended);
    e = bht.grid_extension;
    verifyEqual(testCase, fieldnames(e).', {'first_grid', 'first_peaks', 'grid', 'reason'});
    verifyEqual(testCase, {e.first_grid.policy, e.reason, e.first_peaks}, ...
        {'reciprocal_frequency', 'grid_check', first_peaks});
    verifyFalse(testCase, bht.diagnostics.grid_check.flagged);
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), ...
        ['Check: extended ' char(964) ' grid.']);
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'off');
end


function testFastGapCaseAutomaticModeReselectsLambda(testCase)
    % C10 with automatic minimum-mean CV on the legacy grid: the status line
    % names the grid and the button is shown; pressing it selects lambda
    % again on the extended grid, where the target is recovered.
    d = testCase.TestData;
    fig = d.fig;
    root = fileparts(mfilename('fullpath'));
    callback(fig, 'import_file', fig, fullfile(root, 'fixtures', 'boundary20', 'C10.csv'));
    [~, ~, cs] = boundary20_case('C10');
    h = guidata(fig);
    set(h.selection_mode, 'Value', 2);
    callback(fig, 'selection_mode_Callback', h.selection_mode);
    callback(fig, 'regularization_button_Callback', fig);
    h = guidata(fig);
    first = h.result.selection;
    verifyFalse(testCase, first.grid_extended);
    verifySubstring(testCase, get(h.selection_status, 'String'), 'Check: grid');
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), ...
        'grid lacks support on the fast side');
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'on');
    grid = h.result.fit.diagnostics.suggested_grid;

    callback(fig, 'extend_grid_Callback', h.extend_grid);
    h = guidata(fig);
    sel = h.result.selection;
    fit = h.result.fit;
    verifyEqual(testCase, h.tau_grid_policy, grid);
    verifyEqual(testCase, sel.fit_options.tau_grid, grid);
    % the search ran on the extended grid, which reaches past the window
    verifyGreaterThan(testCase, sel.grid_diagnostics.margins(1), 0);
    verifyNotEqual(testCase, sel.lambda, first.lambda);
    verifyEqual(testCase, [fit.lambda, h.lambda], [sel.lambda, sel.lambda]);
    verifyTrue(testCase, fit.grid_extended);
    verifyTrue(testCase, fit.grid_extension.lambda_reselected);
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), ...
        ['extended ' char(964) ' grid, lambda reselected']);
    s = boundary20_score(fit, cs);
    verifyEqual(testCase, s.status, 'recovered');
    verifyLessThanOrEqual(testCase, abs(log10(s.time_ratio)), 0.10);
end


function testFastGapCaseButtonInBayesianAndPeakRuns(testCase)
    % The extend button follows a flagged grid check in the Bayesian and the
    % peak-fit runs too, and their refits record the extended grid. The
    % Bayesian run uses C17, another case without a pinned peak: on the
    % extended grid of C10 the sampler needs minutes.
    d = testCase.TestData;
    fig = d.fig;
    root = fileparts(mfilename('fullpath'));
    callback(fig, 'import_file', fig, fullfile(root, 'fixtures', 'boundary20', 'C17.csv'));
    h = guidata(fig);
    set(h.sample_number, 'String', '4000');
    callback(fig, 'sample_number_Callback', h.sample_number);
    callback(fig, 'bayesian_button_Callback', fig);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'credit');
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), 'grid lacks support on the fast side');
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'on');
    callback(fig, 'extend_grid_Callback', h.extend_grid);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'credit');
    verifyTrue(testCase, h.result.fit.grid_extended);
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), ['extended ' char(964) ' grid']);
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'off');

    callback(fig, 'import_file', fig, fullfile(root, 'fixtures', 'boundary20', 'C10.csv'));
    h = guidata(fig);
    set(h.tau_grid_mode, 'Value', 1);
    callback(fig, 'tau_grid_Callback', h.tau_grid_mode);
    h = guidata(fig);
    set(h.peak_num, 'String', '1');
    callback(fig, 'peak_num_Callback', h.peak_num);
    callback(fig, 'peak_analysis_Callback', fig);   % runs the simple fit first
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'peak');
    verifyFalse(testCase, h.result.fit.grid_extended);
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), 'grid lacks support on the fast side');
    verifyEqual(testCase, char(get(h.extend_grid, 'Visible')), 'on');
    callback(fig, 'extend_grid_Callback', h.extend_grid);
    h = guidata(fig);
    verifyEqual(testCase, h.method_tag, 'peak');
    verifyTrue(testCase, h.result.fit.grid_extended);
    verifySubstring(testCase, get(h.selection_status, 'Tooltip'), ['extended ' char(964) ' grid']);
end
