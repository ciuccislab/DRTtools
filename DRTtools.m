%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% MIT License
%
% Copyright (c) 2020 ciuccislab
%
% Permission is hereby granted, free of charge, to any person obtaining a copy
% of this software and associated documentation files (the "Software"), to deal
% in the Software without restriction, including without limitation the rights
% to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
% copies of the Software, and to permit persons to whom the Software is
% furnished to do so, subject to the following conditions:
%
% The above copyright notice and this permission notice shall be included in all
% copies or substantial portions of the Software.
%
% THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
% IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
% FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
% AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
% LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
% OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
% SOFTWARE.
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% begin initialization code - DO NOT EDIT
function varargout = DRTtools(varargin)

    gui_Singleton = 1;
    gui_State = struct('gui_Name',       mfilename, ...
                       'gui_Singleton',  gui_Singleton, ...
                       'gui_OpeningFcn', @DRTtools_OpeningFcn, ...
                       'gui_OutputFcn',  @DRTtools_OutputFcn, ...
                       'gui_LayoutFcn',  [] , ...
                       'gui_Callback',   []);
    if nargin && ischar(varargin{1})
        gui_State.gui_Callback = str2func(varargin{1});
    end

    if nargout
        [varargout{1:nargout}] = gui_mainfcn(gui_State, varargin{:});
    else
        gui_mainfcn(gui_State, varargin{:});
    end
% end initialization code - DO NOT EDIT


% executes just before DRTtools is made visible
function DRTtools_OpeningFcn(hObject, ~, handles, varargin)

    % DRTtools called again finds the open window (gui_Singleton) and only
    % brings it to the front: the controls created below exist already, and
    % the data, result, settings, layout and a busy run stay as they are
    if isfield(handles, 'selection_mode')
        figure(hObject);
        return
    end

    % add src to the path and check for the Optimization Toolbox. Without
    % it the window opens all the same: the simple and Bayesian fits need
    % base MATLAB only, and the BHT and peak buttons show the message of
    % DRTtools:MissingToolbox, which fit_bht and fit_gaussian_peaks raise
    toolbox_message = '';
    try
        setup_drttools();
    catch err
        if ~strcmp(err.identifier, 'DRTtools:MissingToolbox')
            rethrow(err);
        end
        toolbox_message = err.message;
    end

    % set initial values
    handles.output = hObject;
    kernels = drt_kernels();
    set(handles.dis_button, 'String', {kernels.name}, 'Value', 1)
    set(handles.DRT_type, 'String', drt_type_menu(), 'Value', 1)
    set(handles.plot_pop, 'Value', 1)
    set(handles.derivative, 'Value', 1)
    set(handles.shape, 'Value', 1)
    show_number(handles.value, '1E-3', 1e-3)
    show_number(handles.coeff, '0.5', 0.5)
    % the .fig stores a stray character after the third entry
    set(handles.inductance, 'String', {'Fitting w/o Inductance', 'Fitting with Inductance', ...
        'Discard Inductive Data'}, 'Value', 1)
    handles.inductance_previous = 1;
    set(handles.panel_drt, 'Visible', 'on');
    set(handles.running_signal, 'Visible', 'off');
    update_derivative_choices(handles);

    % 20000 total draws, half of them burn-in (sample_drt_posterior)
    set(handles.sample_number, 'String', '20000')
    handles.sample_previous = '20000';
    handles.peak_previous = get(handles.peak_num, 'String');
    % the .fig has no callbacks for the two count fields
    set(handles.sample_number, 'Callback', @(source, event) ...
        DRTtools('sample_number_Callback', source, event, guidata(source)));
    set(handles.peak_num, 'Callback', @(source, event) ...
        DRTtools('peak_num_Callback', source, event, guidata(source)));

    % the title names the version, as the export header does
    set(hObject, 'Name', ['DRTtools ' strtrim(fileread(fullfile(fileparts( ...
        mfilename('fullpath')), 'VERSION')))]);

    % the plot frame ends at 0.83, below the control rows of the plot card
    % and shows no tick labels until the first view is drawn
    handles = create_panel_rows(handles);
    handles = create_settings_rows(handles);
    handles.imaginary_previous = 1;
    drttools_plot(struct(), handles.axes_panel_drt, 'empty');
    position = get(handles.axes_panel_drt, 'Position');
    set(handles.axes_panel_drt, 'Position', [position(1:3), 0.83 - position(2)], ...
        'XTickLabel', {}, 'YTickLabel', {});
    apply_panel_labels(handles);
    % the window can be resized down to its start-up size (figure_resized).
    % The settings column is at least 0.7 cm wider than in the .fig (9.9 cm)
    % and as wide as its longest menu entry needs in the fonts of this
    % machine (settings_column); the window grows by as much and the plot
    % card keeps its size. layout_reference.figure is the window size with
    % a 9.9 cm column.
    set(hObject, 'Units', 'centimeters');
    position = get(hObject, 'Position');
    apply_panel_layout(handles);
    column = settings_column(handles);
    % MATLAB Online can constrain the .fig to the browser before opening.
    % Leave room for the title bar on short screens. On a narrow screen
    % keep the available width instead of adding the sidebar increment.
    if position(4) < 20.5
        position([2, 4]) = [0, max(17.8, position(4) - 0.95)];
    end
    if position(3) < 31.9
        position([1, 3]) = [0, max(position(3), column.width + 1.05 + 10.6)];
    else
        position(3) = position(3) + 0.7 + column.extra;
    end
    set(hObject, 'Position', position);
    handles.layout_reference = struct('figure', position(3:4) - [column.extra, 0], ...
        'axes', get(handles.axes_panel_drt, 'Position'));
    place_layout(handles);
    set(hObject, 'Resize', 'on', 'SizeChangedFcn', @(source, event) ...
        DRTtools('figure_resized', source, event, guidata(source)));

    handles.lambda = 1e-3;
    handles.coeff_value = 0.5;
    handles.tau_grid_policy = struct('mode', 'reciprocal_frequency');

    % method_tag of handles.result:
    %   'none': no result
    %   'simple': simple DRT (result.fit)
    %   'credit': Bayesian credible bands (result.fit, result.posterior and
    %             result.selection: the selection of an extend & refit in an
    %             automatic mode, or the last automatic selection when lambda
    %             was selected with the settings in use, else [])
    %   'BHT': Bayesian Hilbert transform test (result.bht)
    %   'peak': Gaussian peaks of a simple DRT (result.fit and result.peaks)
    handles.data_exist = false;
    handles = clear_result(handles);
    refresh_tau_grid(handles);
    set(hObject, 'CloseRequestFcn', @close_request);
    if ~isempty(toolbox_message)
        % the status line shows the first sentence, its tooltip the message
        set_status(handles, ['Optimization Toolbox unavailable: the BHT and peak ' ...
            'fits cannot run; the simple and Bayesian fits work. ' toolbox_message]);
    end

guidata(hObject, handles);


% Controls of the plot card that the .fig lacks; apply_panel_layout places
% and styles them. Row 1: status line and selection mode. Row 2: tau grid.
% Row 3, shown only during a run: progress text, "Running..." and Cancel.
function handles = create_panel_rows(handles)

    panel = handles.panel_drt;
    callback = @(name) @(source, event) DRTtools(name, source, event, guidata(source));
    handles.selection_status = uicontrol(panel, 'Style', 'text', 'Tag', 'selection_status', ...
        'HorizontalAlignment', 'left', 'String', 'Selection mode: Manual');
    handles.selection_mode = uicontrol(panel, 'Style', 'popupmenu', 'Tag', 'selection_mode', ...
        'String', {'Manual', 'Automatic: min CV', 'Automatic: one-SE CV'}, ...
        'Callback', callback('selection_mode_Callback'), 'Tooltip', ...
        'Manual lambda, or lambda and penalty order by cross-validation (simple DRT)');
    handles.tau_grid_label = uicontrol(panel, 'Style', 'text', 'Tag', 'tau_grid_label', ...
        'String', [char(964) ' grid']);
    handles.tau_grid_mode = uicontrol(panel, 'Style', 'popupmenu', 'Tag', 'tau_grid_mode', ...
        'String', {[char(964) ' = 1/f (legacy)'], [char(964) ' = 1/(2' char(960) 'f)'], ...
        'Custom range'}, 'Callback', callback('tau_grid_Callback'), 'Tooltip', ...
        'Relaxation-time basis nodes. A peak cannot be located outside the first and last node.');
    fields = { ...
        'tau_grid_min', 'min / s', 'Smallest basis relaxation time in seconds'; ...
        'tau_grid_max', 'max / s', 'Largest basis relaxation time in seconds'; ...
        'tau_grid_density', 'pts / decade', 'Basis nodes per decade of relaxation time'};
    for k = 1:size(fields, 1)
        handles.([fields{k, 1} '_label']) = uicontrol(panel, 'Style', 'text', ...
            'Tag', [fields{k, 1} '_label'], 'String', fields{k, 2});
        handles.(fields{k, 1}) = uicontrol(panel, 'Style', 'edit', 'Tag', fields{k, 1}, ...
            'Callback', callback('tau_grid_Callback'), 'Tooltip', fields{k, 3});
    end
    handles.tau_grid_info = uicontrol(panel, 'Style', 'text', 'Tag', 'tau_grid_info', ...
        'HorizontalAlignment', 'left', 'Tooltip', ['Decades by which the basis grid ' ...
        'reaches past the measured characteristic-time window 1/(2 pi f_max) to ' ...
        '1/(2 pi f_min). A negative value means that part of the window lies outside the grid. ' ...
        'Processes in that part of the measured band cannot be located: their peaks are ' ...
        'drawn at the grid end or merge into a neighbour.']);
    handles.operation_progress = uicontrol(panel, 'Style', 'text', 'Tag', 'operation_progress', ...
        'HorizontalAlignment', 'left', 'Visible', 'off');
    handles.operation_cancel = uicontrol(panel, 'Style', 'pushbutton', 'Tag', 'operation_cancel', ...
        'String', 'Cancel', 'Visible', 'off', 'Callback', callback('operation_cancel_Callback'));
    % shown in the same place as Cancel, between runs, when the shown result
    % has a DRT peak pinned to the end of the tau grid or a flagged grid check
    handles.extend_grid = uicontrol(panel, 'Style', 'pushbutton', 'Tag', 'extend_grid', ...
        'String', [char(964) ' grid: extend & refit'], 'Visible', 'off', ...
        'Callback', callback('extend_grid_Callback'), 'Tooltip', ['A DRT peak lies at ' ...
        'the end of the tau grid and may be pinned to it, or the fit changes when the grid ' ...
        'is extended (grid check). Switch to a custom range one decade past the data on ' ...
        'that side (same node density) and run the analysis again; in the automatic ' ...
        'modes lambda is selected again on the new grid.']);


% Row of the Settings card that the .fig lacks, below Data File; place_layout
% places it with the other rows (layout_tags).
function handles = create_settings_rows(handles)

    panel = handles.uipanel1;
    handles.imaginary_convention_label = uicontrol(panel, 'Style', 'text', ...
        'Tag', 'imaginary_convention_label', 'String', 'Imaginary Column');
    handles.imaginary_convention = uicontrol(panel, 'Style', 'popupmenu', ...
        'Tag', 'imaginary_convention', 'String', {'Auto (from header)', 'Z'''' (signed)', ...
        '-Z'''' (positive Nyquist convention)'}, 'Value', 1, 'Callback', @(source, event) ...
        DRTtools('imaginary_convention_Callback', source, event, guidata(source)), 'Tooltip', ...
        ['Sign of the third column: Z'''' as measured (negative for capacitive data) ' ...
        'or -Z''''. Auto takes it from the header and otherwise assumes Z''''.']);


% read_eis_file conventions of the Imaginary Column entries.
function conventions = imaginary_conventions()

    conventions = {'auto', 'signed_Z_double_prime', 'negative_Z_double_prime'};


% outputs from this function are returned to the command line
function varargout = DRTtools_OutputFcn(~, ~, handles)

varargout{1} = handles.output;


% import data button
function import_button_Callback(hObject, eventdata, handles)

    [baseFileName, folder] = uigetfile({'*.mat;*.txt;*.csv', 'Data files (*.mat, *.txt, *.csv)'}, 'Select a file');
    if isequal(baseFileName, 0)
        % user clicked the cancel button.
        return;
    end
    import_file(hObject, eventdata, handles, fullfile(folder, baseFileName));


% Read a data file with the convention of the Imaginary Column menu (also
% callable as DRTtools('import_file', fig, [], handles, filename)). IMPORTED
% is false when the file could not be read; the previous data are then kept.
% A Peak Count above what the new data allow is lowered to their maximum.
function imported = import_file(hObject, eventdata, handles, fullFileName)

    % the file is only read; frequencies are sorted in descending order
    imported = false;
    conventions = imaginary_conventions();
    choice = get(handles.imaginary_convention, 'Value');
    % a mostly positive imaginary column is reported in the status line
    state = warning('off', 'DRTtools:PositiveImaginaryColumn');
    restore = onCleanup(@() warning(state));
    try
        [freq, Z, info] = read_eis_file(fullFileName, ...
            struct('imaginary_convention', conventions{choice}));
        clear restore
    catch err
        errordlg(err.message, 'Import Error');
        return
    end
    try
        [freq, Z] = validate_eis(freq, Z);
    catch err
        errordlg(err.message, 'Invalid EIS Data');
        return
    end
    imported = true;
    handles.imaginary_previous = choice;
    handles.import_info = info;
    handles.freq_0 = freq;
    handles.Z_0 = Z;
    handles.data_exist = true;
    [handles, discarded] = select_data(handles);
    [handles, lowered] = limit_peak_count(handles);
    handles = clear_result(handles);
    handles = follow_suggested_custom_grid(handles);
    if isfield(handles, 'extended_from')
        handles = rmfield(handles, 'extended_from');
    end
    refresh_tau_grid(handles);

    [~, name, extension] = fileparts(fullFileName);
    status = sprintf('Imported %s%s: %d frequencies, %.3g Hz to %.3g Hz.', name, ...
        extension, numel(freq), max(freq), min(freq));
    if ~isempty(info.removed_rows)
        status = [status sprintf(' Dropped %d row(s) with a non-positive or non-finite frequency.', ...
            numel(info.removed_rows))];
    end
    if discarded > 0
        status = [status sprintf(' Discarded %d inductive row(s).', discarded)];
    end
    status = [status lowered];
    % as pyDRTtools: a prefixed impedance unit was converted on import
    if ~isempty(info.impedance_unit_source) && ~strcmp(info.impedance_unit_source, info.impedance_unit)
        status = [status sprintf(' Impedance converted from %s to %s.', ...
            info.impedance_unit_source, info.impedance_unit)];
    end
    % plots, the DRT-type menu and the notes show an area-specific unit; the
    % export column names keep the suffix _ohm
    set(handles.DRT_type, 'String', drt_type_menu(info.impedance_unit));
    if ~strcmp(info.impedance_unit, char(937))
        status = [status sprintf(' Impedance in %s (export columns keep the names _ohm).', ...
            info.impedance_unit)];
    end
    if info.mostly_positive_imaginary
        status = [status ' Most imaginary values are positive: if the file stores ' ...
            '-Z'''', choose "-Z'''' (positive Nyquist convention)" in Imaginary Column.'];
    end
    set_status(handles, status);
    EIS_data_Callback(hObject, eventdata, handles)

guidata(hObject,handles)


% Imaginary Column menu: the loaded file is imported again with the chosen
% convention, which clears the result as a new import does. If that import
% fails, the dialog of import_file appears and the menu goes back to the
% convention of the loaded data.
function imaginary_convention_Callback(hObject, eventdata, handles)

    if ~handles.data_exist
        handles.imaginary_previous = get(hObject, 'Value');
        guidata(hObject, handles);
    elseif ~import_file(hObject, eventdata, handles, handles.import_info.source)
        set(hObject, 'Value', handles.imaginary_previous);
    end


% The data the fits use: all imported points, or, for the "discard" setting
% of the inductance popup, the points without the inductive high-frequency
% part (Z'' > 0). The filter always starts from the imported data. A discard
% that would leave too few points is REFUSED with a dialog, and the popup
% goes to "Fitting w/o Inductance".
function [handles, discarded, refused] = select_data(handles)

    handles.freq = handles.freq_0;
    handles.Z = handles.Z_0;
    discarded = 0;
    refused = false;
    if get(handles.inductance, 'Value') == 3
        try
            [handles.freq, handles.Z, discarded] = discard_inductive_rows(handles.freq_0, handles.Z_0);
        catch err
            errordlg(err.message, 'Cannot Discard EIS Data');
            set(handles.inductance, 'Value', 1);
            refused = true;
        end
    end
    handles.inductance_previous = get(handles.inductance, 'Value');
    % the export header records which data were fitted
    handles.import_info.discarded_inductive_rows = discarded;
    % a lambda selected on other data does not count as selected
    if isfield(handles, 'selected_with')
        handles = rmfield(handles, {'selected_with', 'last_selection'});
    end


% Options of the public fit functions from the GUI controls. The popup
% strings are the option values of fit_drt, except for the penalty order
% ('1st-order' is '1st-order L2') and the inductance popup (only "Fitting
% with Inductance" fits L).
function opts = fit_options(handles)

    opts = struct('data_used', popup_choice(handles.plot_pop), ...
        'inductance', get(handles.inductance, 'Value') == 2, ...
        'rbf_type', popup_choice(handles.dis_button), ...
        'penalty_type', [popup_choice(handles.derivative) ' L2'], ...
        'lambda', handles.lambda, 'coeff_value', handles.coeff_value, ...
        'shape_control', popup_choice(handles.shape), 'tau_grid', handles.tau_grid_policy);


% Selection mode: Manual, or lambda and the penalty order chosen by
% cross-validation (select_lambda_cv) in the simple-DRT run. The kernel and
% shape stay as chosen, and the shown result is kept.
function selection_mode_Callback(hObject, ~, handles)

    update_manual_control_state(handles);
    modes = {'Manual', 'Automatic (minimum-mean CV)', 'Automatic (one-standard-error CV)'};
    set_status(handles, ['Selection mode: ' modes{get(hObject, 'Value')}]);


% In the automatic modes lambda and the penalty order are selected, so
% their controls are locked and show the selected values after a run.
function update_manual_control_state(handles)

    set([handles.value, handles.derivative], 'Enable', on_off(get(handles.selection_mode, 'Value') == 1));


% Show the selected lambda and penalty order in their locked controls; they
% are also the manual values when the mode is switched back.
function handles = show_resolved(handles, sel)

    handles.lambda = sel.lambda;
    show_number(handles.value, sprintf('%.4G', sel.lambda), sel.lambda);
    set(handles.derivative, 'Value', find(strcmp(get(handles.derivative, 'String'), ...
        strtok(sel.penalty_type))));


% tau-grid policies of the popup entries (make_tau_grid).
function modes = tau_grid_modes()

    modes = {'reciprocal_frequency', 'characteristic_time', 'custom_range'};


% tau-grid popup and the Custom fields. Custom starts from the range the
% user last typed for this file, else from the legacy window rounded to whole
% decades at the density of the data; invalid fields restore the previous
% range. A field that still shows the text written for it keeps its exact
% value (field_numbers).
function tau_grid_Callback(hObject, ~, handles)

    previous = handles.tau_grid_policy;
    modes = tau_grid_modes();
    policy = struct('mode', modes{get(handles.tau_grid_mode, 'Value')});
    if strcmp(policy.mode, 'custom_range')
        if hObject ~= handles.tau_grid_mode
            values = field_numbers([handles.tau_grid_min, handles.tau_grid_max, ...
                handles.tau_grid_density]);
            policy = struct('mode', 'custom_range', 'tau_min_s', values(1), ...
                'tau_max_s', values(2), 'points_per_decade', values(3));
            try
                % a field that is not a number (NaN) fails the range check
                make_tau_grid([], policy);
                handles.tau_grid_custom = policy;
            catch err
                message = err.message;
                if any(isnan(values))
                    message = ['Each field must be a finite number written with a ' ...
                        'decimal point, e.g. 0.001 or 1e-3. ' message];
                end
                errordlg(message, 'Invalid Relaxation-Time Grid');
                policy = previous;
            end
        elseif isfield(handles, 'tau_grid_custom')
            policy = handles.tau_grid_custom;
        else
            policy = suggested_custom_grid(handles);
        end
    end
    handles.tau_grid_policy = policy;
    if isequal(policy, previous)
        refresh_tau_grid(handles);
    else
        handles = settings_changed(handles);
    end

guidata(hObject, handles)


% After an import, the custom range is reset to the suggestion for the new
% data: a range entered for the previous file (e.g. [1e-7, 100] s) must not
% silently carry over to a spectrum with another window.
function handles = follow_suggested_custom_grid(handles)

    if isfield(handles, 'tau_grid_custom')
        handles = rmfield(handles, 'tau_grid_custom');
    end
    if strcmp(handles.tau_grid_policy.mode, 'custom_range')
        handles.tau_grid_policy = suggested_custom_grid(handles);
    end


% The legacy window [1/max(f), 1/min(f)] rounded outward to whole decades
% (no further margin), at the density of the data, but at most the density
% that keeps the grid within the 2000 nodes make_tau_grid allows.
function policy = suggested_custom_grid(handles)

    limits = [1e-7, 1e3, 10];
    if handles.data_exist
        f = handles.freq;
        exponents = [floor(log10(1/max(f)) + 1e-9), ceil(log10(1/min(f)) - 1e-9)];
        limits = [10.^exponents, max(1, min(round((numel(f) - 1)/log10(max(f)/min(f))), ...
            floor(1999/diff(exponents))))];
    end
    limits = str2double(compose('%.4g', limits));
    policy = struct('mode', 'custom_range', 'tau_min_s', limits(1), ...
        'tau_max_s', limits(2), 'points_per_decade', limits(3));


% Show the grid of the current policy, data and basis: the Custom fields
% are editable, the other policies show their resolved grid; the info text
% gives the margins past the measured window.
function refresh_tau_grid(handles)

    policy = handles.tau_grid_policy;
    custom = strcmp(policy.mode, 'custom_range');
    fields = [handles.tau_grid_min; handles.tau_grid_max; handles.tau_grid_density];
    set(handles.tau_grid_mode, 'Value', find(strcmp(policy.mode, tau_grid_modes())));
    set(fields, 'String', '', 'Enable', on_off(custom));
    theme = panel_theme();
    set(handles.tau_grid_info, 'String', '', 'ForegroundColor', theme.muted);
    if ~handles.data_exist && ~custom
        return
    end
    freq = [];
    if handles.data_exist
        freq = handles.freq;
    end
    opts = fit_options(handles);
    for name = {'rbf_type', 'coeff_value', 'shape_control'}
        policy.(name{1}) = opts.(name{1});
    end
    [~, d] = make_tau_grid(freq, policy);
    if custom
        values = [policy.tau_min_s; policy.tau_max_s; policy.points_per_decade];
        texts = compose('%.10g', values);
    else
        values = [d.tau_min_s; d.tau_max_s; d.points_per_decade];
        texts = compose('%.4g', values);
    end
    for k = 1:3
        show_number(fields(k), texts{k}, values(k));
    end
    if isfinite(d.fast_margin_decades)
        % a narrow note (large system font) drops the words, not the values
        margins = [d.fast_margin_decades, d.slow_margin_decades];
        text = sprintf('margin: fast %+.2f, slow %+.2f dec', margins);
        if numel(textwrap(handles.tau_grid_info, {text})) > 2
            text = sprintf('%+.2f / %+.2f dec', margins);
        end
        set(handles.tau_grid_info, 'String', text);
        % a margin shown as negative is a limitation: part of the measured
        % band lies outside the grid (tooltip)
        if any(round(100*margins) < 0)
            set(handles.tau_grid_info, 'ForegroundColor', theme.alert);
        end
    end


% Text of the selected popup-menu entry.
function choice = popup_choice(control)

    entries = get(control, 'String');
    choice = entries{get(control, 'Value')};


% Penalty orders that the selected basis allows (drt_kernels); the current
% order is kept when allowed, otherwise the 1st order is selected.
function update_derivative_choices(handles)

    names = {'0th-order', '1st-order', '2nd-order'};
    kernel = drt_kernels(popup_choice(handles.dis_button));
    names = names(kernel.orders + 1);
    value = find(strcmp(names, popup_choice(handles.derivative)), 1);
    if isempty(value)
        value = find(strcmp(names, '1st-order'));
    end
    set(handles.derivative, 'String', names, 'Value', value)


% select the type of discretization
function dis_button_Callback(hObject, ~, handles)

    update_derivative_choices(handles);
    set(handles.RBF_option, 'Visible', on_off(~strcmp(popup_choice(handles.dis_button), 'Piecewise linear')));
    handles = settings_changed(handles);

guidata(hObject,handles)


% select if an inductor is included in the model. "Discard Inductive Data"
% changes the points in use: a Peak Count they do not allow is lowered, and
% the status line says how many points are in use. A discard that is refused
% changes nothing: the popup goes back, and data, result and status stay.
function inductance_Callback(hObject, eventdata, handles)

    if ~handles.data_exist
        handles.inductance_previous = get(hObject, 'Value');
        guidata(hObject, handles);
        return
    end
    [selected, discarded, refused] = select_data(handles);
    if refused
        set(hObject, 'Value', handles.inductance_previous);
        return
    end
    [handles, lowered] = limit_peak_count(selected);
    had_result = ~strcmp(handles.method_tag, 'none');
    handles = settings_changed(handles);
    total = numel(handles.freq_0);
    if discarded > 0
        status = sprintf(['Using %d of the %d imported frequencies, %.3g Hz to %.3g Hz. ' ...
            'Discarded %d inductive row(s).'], numel(handles.freq), total, ...
            max(handles.freq), min(handles.freq), discarded);
    else
        status = sprintf('Using all %d imported frequencies, %.3g Hz to %.3g Hz.', ...
            total, max(handles.freq), min(handles.freq));
    end
    status = [status lowered];
    if had_result
        status = [status ' Settings changed since the last fit; run the fit again.'];
    end
    set_status(handles, status);
    EIS_data_Callback(hObject, eventdata, handles)
    guidata(hObject,handles)
    if discarded > 0
        msgbox(sprintf('Discarded %d EIS data row(s).', discarded), 'EIS Data Filtered');
    end


% select the order of derivative for regularization
function derivative_Callback(hObject, ~, handles)

    handles = settings_changed(handles);

guidata(hObject,handles)


% value of the regularization parameter
function value_Callback(hObject, ~, handles)

    handles = number_field_changed(hObject, handles, 'lambda', 'Regularization parameter');

guidata(hObject,handles)


% type of data used for fitting (real, imaginary, or both)
function data_used_Callback(hObject, ~, handles)

    handles = settings_changed(handles);

guidata(hObject,handles)


% RBF shape control option (FWHM or shape coefficient)
function shape_Callback(hObject, ~, handles)

    handles = settings_changed(handles);

guidata(hObject,handles)


% coefficient for FWHM or shape
function coeff_Callback(hObject, ~, handles)

    handles = number_field_changed(hObject, handles, 'coeff_value', 'FWHM/shape coefficient');

guidata(hObject,handles)


% number of Bayesian draws: a new count makes a shown Bayesian result stale
function sample_number_Callback(hObject, ~, handles)

    if ~accept_sample_number(handles)
        return
    end
    if strcmp(handles.method_tag, 'credit') && ~strcmp(get(hObject, 'String'), handles.sample_previous)
        handles = settings_changed(handles);
    end
    handles.sample_previous = get(hObject, 'String');

guidata(hObject,handles)


% number of Gaussian peaks: a new count makes a shown peak result stale
function peak_num_Callback(hObject, ~, handles)

    if ~accept_peak_number(handles)
        return
    end
    if strcmp(handles.method_tag, 'peak') && ~strcmp(get(hObject, 'String'), handles.peak_previous)
        handles = settings_changed(handles);
    end
    handles.peak_previous = get(hObject, 'String');

guidata(hObject,handles)


% Total draws: 4000 to 40000, so that at least 2000 draws remain after the
% 50% burn-in. Otherwise the previous count is restored.
function accepted = accept_sample_number(handles)

    accepted = accept_count(handles.sample_number, handles.sample_previous, 4000, 40000, ...
        'Invalid Sample Number', ['Sample number must be an integer from 4000 through ' ...
        '40000 total draws (50% burn-in and at least 2000 retained draws), written ' ...
        'without a comma, e.g. 20000 or 2e4.']);


% Peak count: 1 to max_gaussian_peak_count (three parameters per peak).
function accepted = accept_peak_number(handles)

    maximum = 10;
    if handles.data_exist
        maximum = max_gaussian_peak_count(handles.freq);
    end
    accepted = accept_count(handles.peak_num, handles.peak_previous, 1, maximum, ...
        'Invalid Peak Number', sprintf(['Peak number must be an integer from 1 through ' ...
        '%d, written without a comma. The maximum allows three fitted parameters per peak from the measured ' ...
        'frequency samples and is capped at 10.'], maximum));


% A new spectrum, or the points left by "Discard Inductive Data", may allow
% fewer peaks than the Peak Count shows: the count is then lowered to the new maximum, and NOTE is the sentence for the status
% line (empty when the count is kept).
function [handles, note] = limit_peak_count(handles)

    note = '';
    maximum = max_gaussian_peak_count(handles.freq);
    if edit_number(get(handles.peak_num, 'String')) > maximum
        set(handles.peak_num, 'String', num2str(maximum));
        handles.peak_previous = get(handles.peak_num, 'String');
        note = sprintf(' Peak Count lowered to %d (at most N/3 peaks for %d frequencies).', ...
            maximum, numel(handles.freq));
    end


% Accept an integer from MINIMUM to MAXIMUM in CONTROL; otherwise restore
% the previous text, or, when that is itself outside the range, the nearest
% allowed value, and explain the range.
function accepted = accept_count(control, previous, minimum, maximum, title, message)

    count = edit_number(get(control, 'String'));
    accepted = count >= minimum && count <= maximum && count == fix(count);
    if ~accepted
        last = edit_number(previous);
        if ~(last >= minimum && last <= maximum && last == fix(last))
            previous = num2str(min(max(round(last), minimum), maximum));
        end
        set(control, 'String', previous);
        errordlg(message, title);
    end


% Positive number in the edit box CONTROL of setting FIELD (NAME in the
% dialog). The field stands for the value in use while it shows the text
% written with that value (show_number), even a rounded one: a callback
% with that text changes nothing. Text that is not a plain decimal number
% greater than zero, or a value that the settings refuse, restores the
% previous text with a dialog; no error reaches the Command Window.
function handles = number_field_changed(control, handles, field, name)

    shown = get(control, 'UserData');
    text = get(control, 'String');
    if strcmp(text, shown.text)
        return
    end
    value = edit_number(text);
    accepted = value > 0;
    if accepted
        try
            changed = store_setting(handles, field, value);
        catch
            accepted = false;
            refresh_tau_grid(handles);
        end
    end
    if accepted
        handles = changed;
        show_number(control, text, value);
    else
        set(control, 'String', shown.text);
        errordlg(sprintf(['%s must be a finite number greater than zero, written ' ...
            'with a decimal point, e.g. 0.001 or 1e-3.'], name), 'Invalid Numeric Input');
    end


% Show TEXT in the edit box CONTROL and remember that it stands for VALUE
% (field_numbers, number_field_changed).
function show_number(control, text, value)

    set(control, 'String', text, 'UserData', struct('text', text, 'value', value));


% Numbers in the edit boxes CONTROLS: the value remembered by show_number
% while a field still shows its text, otherwise edit_number of the text.
function values = field_numbers(controls)

    values = edit_number(get(controls, 'String'));
    for k = 1:numel(controls)
        shown = get(controls(k), 'UserData');
        if isstruct(shown) && strcmp(get(controls(k), 'String'), shown.text)
            values(k) = shown.value;
        end
    end


% Number(s) in edit-box TEXT (a string or a cell of strings); NaN for text
% that is not a plain decimal number: an optional sign, digits with an
% optional decimal point, an optional exponent. str2double also reads a
% comma as a thousands separator ('0,5' gives 5), complex text ('2+1i'),
% hexadecimal and binary text ('0x10' gives 16) and 'inf'; such text is
% refused, not converted.
function values = edit_number(text)

    values = str2double(text);
    plain = regexp(cellstr(text), '^\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\s*$', 'once');
    values(cellfun(@isempty, reshape(plain, size(values))) | ~isfinite(values)) = NaN;


% Store a numeric setting; a new value makes the shown result stale.
function handles = store_setting(handles, field, value)

    if handles.(field) ~= value
        handles.(field) = value;
        handles = settings_changed(handles);
    end


% A changed setting does not describe the shown result: the result is
% cleared, so it cannot be exported by mistake, and the status line says
% so (no dialog). The tau-grid row follows the data and the basis width.
function handles = settings_changed(handles)

    refresh_tau_grid(handles);
    if ~strcmp(handles.method_tag, 'none')
        handles = clear_result(handles);
        set_status(handles, 'Settings changed since the last fit; run the fit again.');
    end


function handles = clear_result(handles)

    handles.result = [];
    handles.method_tag = 'none';
    legend(handles.axes_panel_drt, 'off');
    cla(handles.axes_panel_drt);
    set_availability(handles);


% The data views work as soon as data exist (measured data only without a
% result); residuals, DRT, scores, DRT type and the exports need a result.
function set_availability(handles)

    data_views = [handles.EIS_data, handles.pushbutton34, handles.pushbutton35, ...
        handles.pushbutton29, handles.pushbutton30];
    result_actions = [handles.pushbutton32, handles.pushbutton33, handles.deconvolved_DRT, ...
        handles.pushbutton36, handles.DRT_type, handles.pushbutton21, handles.pushbutton28, ...
        handles.Save_butt];
    set(data_views, 'Enable', on_off(handles.data_exist));
    set(result_actions, 'Enable', on_off(~strcmp(handles.method_tag, 'none')));
    busy = isequal(getappdata(handles.figure1, 'busy'), true);
    set(handles.extend_grid, 'Visible', on_off(~busy && ~isempty(suggested_grid_of(handles))));


% The extended tau grid suggested for the shown result ([] when no DRT peak
% is pinned to the end of the grid and the grid check is not flagged):
% diagnostics.suggested_grid of FIT_DRT or FIT_BHT, or that of the base fit
% of the lambda search (search_grid_diagnostics).
function grid = suggested_grid_of(handles)

    grid = [];
    if ~isfield(handles, 'result') || ~isstruct(handles.result)
        return
    end
    r = handles.result;
    if isfield(r, 'bht') && ~isempty(r.bht)
        grid = r.bht.diagnostics.suggested_grid;
    elseif isfield(r, 'fit') && ~isempty(r.fit)
        grid = r.fit.diagnostics.suggested_grid;
        if isempty(grid) && isfield(r, 'selection')
            d = search_grid_diagnostics(r.fit, r.selection);
            if ~isempty(d)
                grid = d.suggested_grid;
            end
        end
    end


% The diagnostics of the base fit of the lambda search SEL when that grid
% lacks support (a pinned peak or a flagged grid check) and the fit FIT
% shows neither itself; else []. The fit at the selected lambda can lose
% the pinned peak or the flag that the base fit had: the search grid then
% still lacks support, and its suggested grid is the remedy.
function d = search_grid_diagnostics(fit, sel)

    d = [];
    f = fit.diagnostics;
    if isempty(sel) || ~isfield(sel, 'grid_diagnostics') || sel.grid_extended || ...
            any(f.pinned) || (~isempty(f.grid_check) && f.grid_check.flagged)
        return
    end
    if search_lacks_support(sel.grid_diagnostics)
        d = sel.grid_diagnostics;
    end


% 'fast', 'slow' or 'fast and slow': the sides of the pinned peaks and of a
% flagged grid check in the diagnostics D of a fit_drt fit.
function side = lacking_sides(d)

    sides = d.pinned_side(d.pinned);
    if ~isempty(d.grid_check) && d.grid_check.flagged
        sides = [sides(:); d.grid_check.sides(:)];
    end
    names = {'fast', '', 'slow'};
    side = strjoin(names(unique(sides(sides ~= 0)).' + 2), ' and ');
    if isempty(side)
        side = 'fast or slow';
    end


% Extend tau grid & refit: switch to the suggested custom range (one decade
% past the data on the pinned or flagged side, same node density; its fields
% stay editable) and run the analysis of the shown result again. In the
% automatic modes the simple, Bayesian and peak runs select lambda again, on
% the new grid. The grid, the pinned peaks and the reason of the shown
% result (or of the base fit of its lambda search, when that grid lacked
% support) are kept in handles.extended_from, with the kind of analysis: the
% runs of that kind on the new grid record them in the grid_extension of
% their result (mark_extension), as extend_on_edge_peak does.
function extend_grid_Callback(hObject, eventdata, handles)

    grid = suggested_grid_of(handles);
    if isempty(grid) || ~handles.data_exist
        return
    end
    tag = handles.method_tag;
    r = handles.result;
    reasons = {'pinned_peak', 'pinned_peak', 'grid_check', 'both'};
    if strcmp(tag, 'BHT')
        d = r.bht.diagnostics;
        checked = ~isempty(d.grid_check) && d.grid_check.flagged && ~isempty(d.grid_check.sides);
        handles.extended_from = struct('grid', grid, 'first_grid', r.bht.grid_description, ...
            'first_peaks', [d.peaks_re(d.pinned_re, :); d.peaks_im(d.pinned_im, :)], ...
            'reason', reasons{1 + ~isempty(d.pinned_side) + 2*checked}, 'kind', 'bht');
    else
        d = r.fit.diagnostics;
        if isempty(d.suggested_grid) && isfield(r, 'selection')
            d = search_grid_diagnostics(r.fit, r.selection);
        end
        checked = ~isempty(d.grid_check) && d.grid_check.flagged && ~isempty(d.grid_check.sides);
        handles.extended_from = struct('grid', grid, 'first_grid', r.fit.grid_description, ...
            'first_peaks', d.peaks(d.pinned, :), ...
            'reason', reasons{1 + any(d.pinned) + 2*checked}, 'kind', 'drt');
    end
    handles.tau_grid_policy = grid;
    handles.tau_grid_custom = grid;
    handles = settings_changed(handles);
    guidata(hObject, handles);
    switch tag
        case 'simple'
            regularization_button_Callback(hObject, eventdata, handles);
        case 'credit'
            bayesian_button_Callback(hObject, eventdata, handles, true);
        case 'BHT'
            BHT_button_Callback(hObject, eventdata, handles);
        case 'peak'
            peak_analysis_Callback(hObject, eventdata, handles);
    end


function state = on_off(flag)

    states = {'off', 'on'};
    state = states{1 + flag};


% The status line shows two lines; longer text ends in '...', and the
% tooltip holds the whole text.
function set_status(handles, text)

    control = handles.selection_status;
    shown = text;
    lines = textwrap(control, {text});
    if numel(lines) > 2
        words = strsplit(text, ' ');
        for count = numel(words)-1:-1:1
            shown = [strjoin(words(1:count), ' ') ' ...'];
            if numel(textwrap(control, {shown})) <= 2
                break
            end
        end
    end
    set(control, 'String', shown, 'Tooltip', text);


% Busy state of a run named LABEL: the controls that start or change work
% are disabled and the progress row ("Running...", Cancel) is shown until
% the returned object is cleared. The run's DRTtools warnings go to the
% status line (fit_summary, warning_note), not to the Command Window: they
% are turned off for the run, and lastwarn, which still records them, is
% reset.
function busy = begin_busy(handles, label)

    lastwarn('');
    warnings = warning;
    for id = run_warning_ids()
        warning('off', id{1});
    end
    controls = [handles.pushbutton19, handles.imaginary_convention, ...
        handles.regularization_button, handles.pushbutton27, handles.pushbutton31, ...
        handles.pushbutton37, handles.dis_button, handles.plot_pop, handles.inductance, ...
        handles.derivative, handles.value, handles.sample_number, ...
        handles.shape, handles.coeff, handles.peak_num, handles.selection_mode, ...
        handles.tau_grid_mode, handles.tau_grid_min, handles.tau_grid_max, ...
        handles.tau_grid_density, handles.DRT_type, handles.pushbutton21, ...
        handles.pushbutton28, handles.Save_butt];
    states = get(controls, 'Enable');
    set(controls, 'Enable', 'off');
    row = [handles.operation_progress, handles.running_signal, handles.operation_cancel];
    set(handles.extend_grid, 'Visible', 'off');   % Cancel takes its place
    set(handles.operation_progress, 'String', [label '...']);
    set(handles.operation_cancel, 'String', 'Cancel', 'Enable', 'on', 'UserData', false);
    set(row, 'Visible', 'on');
    setappdata(handles.figure1, 'busy', true);
    busy = onCleanup(@() end_busy(handles.figure1, controls, states, row, warnings));
    drawnow;


% Warnings that the solvers raise; a GUI run reports them in the status line.
function ids = run_warning_ids()

    ids = strcat('DRTtools:', {'BHTHyperparameterBoundary', 'BHTInductiveDataWithoutL', ...
        'BHTLimitUndetermined', 'BHTNotConverged', ...
        'FitNotIdentifiable', 'GridCheckFailed', 'GridEdgePeak', 'GridSupport', 'HMCNotConverged', 'HMCReflectionLimit', ...
        'LowEffectiveTailSupport', 'NoPositivePeakResidual', 'NoiseScaleUndefined', ...
        'OpenLowFrequencyTail', 'PeakFitNotConverged', 'RinfTradeOff', 'SelectionAtGridBoundary', ...
        'SelectionFallback', 'SelectionGridSupport'});


% Restore the controls and the warning state after a run; the result
% actions follow the result. A close requested during the run
% (close_request) is carried out here.
function end_busy(fig, controls, states, row, warnings)

    warning(warnings);
    if ~isgraphics(fig)
        return
    end
    setappdata(fig, 'busy', false);
    if isequal(getappdata(fig, 'close_requested'), true)
        delete(fig);
        return
    end
    set(controls, {'Enable'}, states);
    set(row, 'Visible', 'off');
    set_availability(guidata(fig));


% Close button of the window. During a run it only cancels the run and
% marks the window for closing, which end_busy completes once the run has
% unwound: deleting the figure in the middle of a callback can crash MATLAB.
function close_request(fig, ~)

    if isequal(getappdata(fig, 'busy'), true)
        setappdata(fig, 'close_requested', true);
        handles = guidata(fig);
        set(handles.operation_cancel, 'UserData', true, 'String', 'Closing...', 'Enable', 'off');
    else
        delete(fig);
    end


% progress_fn of select_lambda_cv, sample_drt_posterior and fit_bht: show
% the progress, let a Cancel click through (drawnow) and return its flag.
function fn = progress_function(handles, label)

    started = tic;
    fn = @(~, ~, message) show_progress(handles, sprintf('%s: %s, %.0f s elapsed', ...
        label, message, toc(started)));


function cancel = show_progress(handles, text)

    if window_closing(handles)
        cancel = true;
        return
    end
    set(handles.operation_progress, 'String', text);
    drawnow;
    cancel = window_closing(handles) || isequal(handles.operation_cancel.UserData, true);


% True once the window's close button was pressed during a run (or the
% window is gone); the run then ends quietly, without a dialog or a result.
function closing = window_closing(handles)

    closing = ~isgraphics(handles.figure1) || ...
        isequal(getappdata(handles.figure1, 'close_requested'), true);


% Cancel button of a run: the run stops at its next progress report.
function operation_cancel_Callback(hObject, ~, ~)

    set(hObject, 'UserData', true, 'String', 'Cancelling...', 'Enable', 'off');


% A cancelled run ends silently and keeps the previous result; any other
% failure is shown in a dialog titled TITLE. After the window has been
% closed, every failure is a consequence of that and is not reported.
function report_failure(handles, err, title)

    if window_closing(handles)
        return
    elseif strcmp(err.identifier, 'DRTtools:OperationCancelled')
        set_status(handles, 'Run cancelled; the previous result is kept.');
    else
        errordlg(err.message, title);
    end


% Store a completed RESULT of kind TAG, report it and draw its DRT.
function handles = publish_result(hObject, handles, tag, result, status)

    handles.result = result;
    handles.method_tag = tag;
    set_availability(handles);
    set_status(handles, status);
    deconvolved_DRT_Callback(hObject, [], handles);

guidata(hObject,handles)


% Summary of a fit, or of the automatic selection SEL behind it, with the
% notes of grid_notes for the selection NOTED (default SEL), with
% resistances in UNIT (default ohm).
function text = fit_summary(label, fit, sel, noted, unit)

    if nargin < 3
        sel = [];
    end
    if nargin < 4
        noted = sel;
    end
    if nargin < 5
        unit = 'ohm';
    end
    if isempty(sel)
        text = sprintf('%s: %s, %s, lambda %.4g, %d nodes.', label, fit.rbf_type, ...
            fit.penalty_type, fit.lambda, numel(fit.tau_basis));
    else
        rules = struct('minimum_mean', 'minimum-mean CV', 'one_standard_error', 'one-SE CV');
        rule = rules.(sel.rule);
        if sel.fallback
            rule = 'minimum-mean CV at the lower end of the search, one-SE choice used';
        end
        text = sprintf(['Automatic selected: %s, %s, shape %.4g; lambda %.4g (rho %.3g), ' ...
            '%s, %d folds.'], fit.rbf_type, fit.penalty_type, fit.coeff_value, sel.lambda, ...
            sel.rho, rule, max(sel.fold_index));
        if sel.boundary
            text = [text ' BOUNDARY: rho at the end of the search grid.'];
        end
    end
    text = [text check_text(grid_notes(fit, noted, unit))];


% ' Check: ...' of the cell of NOTES, or '' without notes.
function text = check_text(notes)

    text = '';
    if ~isempty(notes)
        text = [' Check: ' strjoin(notes, '; ') '.'];
    end


% Short notes on the diagnostics of a fit (fit_drt) and the selection SEL
% behind it: peaks pinned to the grid end; a flagged grid check with its
% side and R_inf change; a lambda search on a grid that lacks support; an
% extended grid (fit.grid_extension: the extend button or
% extend_on_edge_peak; or the selection) with its peaks at the new grid
% end and whether lambda was selected on it; an R_inf
% trade-off; peaks outside the measured window; an arc that does not close
% inside the data; a low-frequency tail with no finite DRT; an undefined
% noise scale. They state the warnings that warning_note leaves out.
function notes = grid_notes(fit, sel, unit)

    if nargin < 3
        unit = 'ohm';   % resistances in the notes
    end
    d = fit.diagnostics;
    check = d.grid_check;
    notes = {};
    if any(d.pinned)
        notes{end+1} = sprintf('%d peak(s) pinned to the grid edge', nnz(d.pinned));
    end
    if ~isempty(check) && check.flagged
        names = {'fast', '', 'slow'};
        side = strjoin(names(check.sides + 2), ' and ');
        if isempty(side)
            side = 'fast or slow';
        end
        notes{end+1} = sprintf('grid lacks support on the %s side', side);
        if isfinite(check.delta_R_inf)
            notes{end} = sprintf('%s, R_inf %.4g -> %.4g %s if extended', notes{end}, ...
                check.R_inf, unit);
        end
    elseif ~isempty(check) && check.failed
        notes{end+1} = 'grid check failed, grid not checked';
    end
    searched = search_grid_diagnostics(fit, sel);
    button = d.suggested_grid;
    if ~isempty(searched)
        notes{end+1} = sprintf('the grid of the lambda search lacks support on the %s side', ...
            lacking_sides(searched));
        button = searched.suggested_grid;
    end
    % the button is named once, after the first grid note, so that it stays
    % in the two lines of the status line
    if ~isempty(notes) && ~isempty(button)
        notes{1} = [notes{1} ' (' char(964) ' grid: extend & refit)'];
    end
    first_grid = [];
    reselected = false;
    if fit.grid_extended
        first_grid = fit.grid_extension.first_grid;
        reselected = fit.grid_extension.lambda_reselected;
    elseif ~isempty(sel) && isfield(sel, 'grid_extended') && sel.grid_extended
        first_grid = sel.grid_extension.first_grid;
        reselected = true;
    end
    if ~isempty(first_grid)
        how = {'lambda not reselected', 'lambda reselected'};
        notes{end+1} = sprintf('extended %s grid, %s', char(964), how{1 + reselected});
        count = new_end_peaks(fit, first_grid);
        if count > 0
            notes{end+1} = sprintf('%d peak(s) at the new grid end', count);
        end
    end
    if d.R_inf_tradeoff
        notes{end+1} = sprintf('R_inf traded against fast area (sum %.4g %s)', ...
            fit.R_inf + d.extrapolated_area(1), unit);
    end
    if any(d.extrapolated)
        notes{end+1} = sprintf('%d peak(s) outside the measured window', nnz(d.extrapolated));
    end
    if d.apex_at_edge
        notes{end+1} = 'the -Z'''' apex is at the edge of the data';
    end
    if d.open_tail
        notes{end+1} = 'open low-frequency tail';
    end
    if ~fit.uncertainty_available
        notes{end+1} = 'noise scale undefined';
    end


% A pinned peak or a flagged grid check in the grid_diagnostics of a
% selection: the condition of DRTtools:SelectionGridSupport.
function lacking = search_lacks_support(d)

    lacking = any(d.pinned) || (~isempty(d.grid_check) && d.grid_check.flagged);


% Peaks of FIT (diagnostics.peaks, not pinned) near a grid end that lies
% past FIRST_GRID: within min(2 FWHM, a quarter of the grid span) of the end
% node, the reach of a pinned peak, at any prominence of the peak list.
function count = new_end_peaks(fit, first_grid)

    d = fit.diagnostics;
    edge = log10([min(fit.tau_basis), max(fit.tau_basis)]);
    added = [edge(1) < log10(first_grid.tau_min_s) - 1e-9, ...
        edge(2) > log10(first_grid.tau_max_s) + 1e-9];
    [~, fwhm] = compute_epsilon(fit.tau_basis, fit.epsilon, fit.rbf_type, 'Shape Factor');
    reach = min(2*fwhm, diff(edge)/4);
    u = log10(d.peaks(:, 1));
    near = (added(1) & u - edge(1) <= reach) | (added(2) & edge(2) - u <= reach);
    count = nnz(near & ~d.pinned);


% A RESULT (fit_drt or fit_bht) of a run on the grid that the extend button
% set, while that grid is still in use, records the extension as
% extend_on_edge_peak does: grid_extended true and grid_extension with the
% first grid, its pinned peaks, the grid and the reason, for fit_drt also
% lambda_reselected (RESELECTED: lambda was selected on the new grid). Only
% a result of the kind that was extended records it (fit_drt for a simple,
% Bayesian or peak result, fit_bht for a BHT result): the pinned peaks and
% the reason belong to that analysis; another analysis on the same grid is
% a run on a custom grid.
function result = mark_extension(result, handles, reselected)

    kinds = {'drt', 'bht'};
    kind = kinds{1 + isfield(result, 'out_scores')};
    if ~isfield(handles, 'extended_from') || ~isequal(handles.tau_grid_policy, ...
            handles.extended_from.grid) || ~strcmp(handles.extended_from.kind, kind)
        return
    end
    e = handles.extended_from;
    result.grid_extended = true;
    result.grid_extension = struct('first_grid', e.first_grid, 'first_peaks', e.first_peaks, ...
        'grid', e.grid, 'reason', e.reason);
    if ~isfield(result, 'out_scores')
        result.grid_extension.lambda_reselected = reselected;
    end


% The last DRTtools warning of the run (begin_busy), as status text ('' if
% none). Warnings whose condition the status text already states
% (grid_notes, bht_notes, posterior_notes, peak_notes, the selection
% summary) are left out, so that nothing is reported twice; the notes are
% read from the result, so these conditions are not lost when a later
% warning is the last.
function text = warning_note()

    [message, id] = lastwarn;
    text = '';
    covered = strcat('DRTtools:', {'BHTHyperparameterBoundary', 'BHTLimitUndetermined', ...
        'BHTNotConverged', ...
        'GridCheckFailed', 'GridEdgePeak', 'GridSupport', 'HMCNotConverged', ...
        'HMCReflectionLimit', 'LowEffectiveTailSupport', 'NoPositivePeakResidual', ...
        'NoiseScaleUndefined', 'OpenLowFrequencyTail', 'PeakFitNotConverged', ...
        'RinfTradeOff', 'SelectionAtGridBoundary', 'SelectionFallback', ...
        'SelectionGridSupport'});
    if startsWith(id, 'DRTtools:') && ~any(strcmp(id, covered))
        text = [' Warning: ' regexprep(message, '\s+', ' ')];
    end


% simple regularization; in the automatic modes lambda and the penalty order
% (1st or 2nd, as the basis allows) are first selected by cross-validation
function handles = regularization_button_Callback(hObject, ~, handles)

    if ~handles.data_exist
        return
    end
    busy = begin_busy(handles, 'DRT fit'); %#ok<NASGU> onCleanup ends the busy state
    try
        [sel, opts] = automatic_selection(handles);
        fit = mark_extension(fit_drt(handles.freq, handles.Z, opts), handles, ~isempty(sel));
    catch err
        report_failure(handles, err, 'DRT Fit Failed');
        return
    end
    if window_closing(handles)
        return
    end
    if ~isempty(sel)
        handles = show_resolved(handles, sel);
        % the settings under which lambda was selected (lambda_selected_here)
        handles.selected_with = fit_options(handles);
        handles.last_selection = sel;
    end
    result = struct('fit', fit, 'posterior', [], 'bht', [], 'peaks', [], 'selection', sel);
    handles = publish_result(hObject, handles, 'simple', result, ...
        [fit_summary('DRT fit', fit, sel, sel, note_unit(handles)) warning_note()]);


% In an automatic mode, lambda and the penalty order (1st or 2nd, as the
% basis allows) selected by cross-validation with the settings in use: the
% selection SEL (select_lambda_cv) and the fit options OPTS at the selected
% values. In manual mode SEL is [] and OPTS are the settings.
function [sel, opts] = automatic_selection(handles)

    sel = [];
    opts = fit_options(handles);
    automatic = get(handles.selection_mode, 'Value') - 1;
    if ~automatic
        return
    end
    rules = {'minimum_mean', 'one_standard_error'};
    kernel = drt_kernels(opts.rbf_type);
    % the grid of the search is checked at a fixed lambda, not at the lambda
    % field, which shows the previous selection: the same run then gives the
    % same notes and warnings each time it is pressed. The selected lambda
    % does not depend on it.
    base = opts;
    base.lambda = SELECTION_CHECK_LAMBDA;
    sel = select_lambda_cv(handles.freq, handles.Z, base, struct('rule', rules{automatic}, ...
        'penalty_orders', intersect(kernel.orders, [1, 2]), ...
        'progress_fn', progress_function(handles, 'Automatic selection')));
    opts = sel.fit_options;


% lambda of the fit_drt behind the grid check of an automatic selection: the
% fit_drt default and GUI start-up value, at which the thresholds of
% check_tau_grid were calibrated (as the proxy fit of fit_bht).
function v = SELECTION_CHECK_LAMBDA
    v = 1e-3;


% True when lambda and the penalty order in use were selected by an
% automatic run with the settings, grid and data in use: the fit options
% of the last selection (handles.selected_with, cleared when the data
% change) equal the current ones.
function selected = lambda_selected_here(handles)

    selected = isfield(handles, 'selected_with') && ...
        isequal(handles.selected_with, fit_options(handles));


% Bayesian run: credible bands of the DRT, with L and R_inf fixed at the MAP.
% Started by its button it fits at the lambda and penalty order in use, in
% every mode (in an automatic mode those of the last automatic simple run;
% user guide 1.3). RESELECT true (extend_grid_Callback) selects them first
% in an automatic mode, on the grid in use, as the simple run does: the
% lambda selected on the grid before the extension is too large on the new
% one. Selection and sampling run in one busy state; a cancel at any point
% publishes nothing and keeps the result and the lambda shown when the run
% started.
function bayesian_button_Callback(hObject, ~, handles, reselect)

    if ~handles.data_exist || ~accept_sample_number(handles)
        return
    end
    if nargin < 4
        reselect = false;
    end
    draws = str2double(get(handles.sample_number, 'String'));
    busy = begin_busy(handles, 'Bayesian posterior'); %#ok<NASGU> onCleanup ends the busy state
    sel = [];
    try
        if reselect
            [sel, opts] = automatic_selection(handles);
        else
            opts = fit_options(handles);
        end
        fit = mark_extension(fit_drt(handles.freq, handles.Z, opts), ...
            handles, ~isempty(sel) || lambda_selected_here(handles));
    catch err
        report_failure(handles, err, 'DRT Fit Failed');
        return
    end
    try
        post = sample_drt_posterior(fit, struct('total_draws', draws, ...
            'progress_fn', progress_function(handles, 'Bayesian posterior')));
    catch err
        report_failure(handles, err, 'Bayesian Sampling Failed');
        return
    end
    if window_closing(handles)
        return
    end
    handles.sample_previous = get(handles.sample_number, 'String');
    if ~isempty(sel)
        handles = show_resolved(handles, sel);
        % the settings under which lambda was selected (lambda_selected_here)
        handles.selected_with = fit_options(handles);
        handles.last_selection = sel;
        summary = ['Bayesian DRT. ' fit_summary('', fit, sel, sel, note_unit(handles))];
    elseif lambda_selected_here(handles) && isfield(handles, 'last_selection')
        % lambda of the last automatic selection, made with these settings:
        % its lines go to the export header, its search grid to the notes
        sel = handles.last_selection;
        summary = fit_summary('Bayesian DRT', fit, [], sel, note_unit(handles));
    else
        summary = fit_summary('Bayesian DRT', fit, [], [], note_unit(handles));
    end
    % the selection, if any, goes to the export header as for a simple run
    result = struct('fit', fit, 'posterior', post, 'bht', [], 'peaks', [], 'selection', sel);
    status = [summary sprintf([' %d draws in %d chains, %s, ' ...
        'minimum ESS %.0f, max R-hat %.3f.'], post.total_draws, post.chains, ...
        sampler_text(post), post.ess_min, post.rhat_max) ...
        check_text(posterior_notes(post)) warning_note()];
    publish_result(hObject, handles, 'credit', result, status);


% The sampler of POST: 'HMC sampler', or 'rejection sampler, acceptance X%'
% with the accepted share of the proposals.
function text = sampler_text(post)

    if strcmp(post.sampler, 'rejection')
        text = sprintf('rejection sampler, acceptance %.3g%%', 100*post.proposal_acceptance_rate);
    else
        text = 'HMC sampler';
    end


% Short notes on the sampling POST, under the conditions in which
% sample_drt_posterior raises DRTtools:HMCReflectionLimit (capped
% trajectories), DRTtools:HMCNotConverged (R-hat above 1.05) and
% DRTtools:LowEffectiveTailSupport (fewer than 10 effective draws per
% tail), as the export header lists them. They are read from the result,
% so LowEffectiveTailSupport, raised last, cannot hide the others; they
% state the warnings that warning_note leaves out.
function notes = posterior_notes(post)

    notes = {};
    if post.capped_transitions > 0
        notes{end+1} = sprintf('%d HMC trajectories capped at max_reflections', ...
            post.capped_transitions);
    end
    if post.rhat_max > 1.05
        notes{end+1} = 'chains not mixed (R-hat above 1.05)';
    end
    tail = (1 - post.interval_probability)/2;
    if post.ess_min*tail < 10
        notes{end+1} = sprintf('low tail support, %.1f effective draws per %.3g%% tail', ...
            post.ess_min*tail, 100*tail);
    end


% Short notes on the peak fit REPORT (fit_gaussian_peaks), under the
% conditions of DRTtools:PeakFitNotConverged and
% DRTtools:NoPositivePeakResidual, as the export header lists them: read
% from the report, so the later warning cannot hide the earlier one.
function notes = peak_notes(report)

    notes = {};
    failed = find(report.exitflags <= 0);
    if ~isempty(failed)
        notes{end+1} = sprintf('peak fit %s not converged', strjoin(compose('%d', failed), ', '));
    end
    if numel(report.exitflags) < report.peak_count
        notes{end+1} = sprintf('no positive residual after %d of %d peaks', ...
            numel(report.exitflags), report.peak_count);
    end


% Bayesian Hilbert Transform (BHT); fit_bht computes the EIS scores (EIS_score).
% The BHT always fits L, as published: without it an inductive tail biases
% the Hilbert prediction of Z'. The inductance menu applies to the DRT fits;
% its "Discard Inductive Data" entry still selects the data.
function BHT_button_Callback(hObject, ~, handles)

    if ~handles.data_exist
        return
    end
    busy = begin_busy(handles, 'BHT analysis'); %#ok<NASGU> onCleanup ends the busy state
    try
        opts = rmfield(fit_options(handles), {'data_used', 'lambda'});
        opts.inductance = true;
        opts.progress_fn = progress_function(handles, 'BHT analysis');
        bht = mark_extension(fit_bht(handles.freq, handles.Z, opts), handles, false);
    catch err
        report_failure(handles, err, 'BHT Fit Failed');
        return
    end
    if window_closing(handles)
        return
    end
    s = bht.out_scores;
    fprintf('BHT scores (real, imaginary):\n');
    fprintf('  s_res (1, 2, 3 sigma) = %f %f %f, %f %f %f\n', s.s_res_re, s.s_res_im);
    fprintf('  s_mu = %f, %f\n  s_HD = %f, %f\n  s_JSD = %f, %f\n', s.s_mu_re, s.s_mu_im, ...
        s.s_HD_re, s.s_HD_im, s.s_JSD_re, s.s_JSD_im);
    result = struct('fit', [], 'posterior', [], 'bht', bht, 'peaks', []);
    status = sprintf('BHT: s_mu %.3f (re), %.3f (im); s_HD %.3f (re), %.3f (im).', ...
        s.s_mu_re, s.s_mu_im, s.s_HD_re, s.s_HD_im);
    status = [status check_text(bht_notes(bht)) warning_note()];
    publish_result(hObject, handles, 'BHT', result, status);


% Short notes on the diagnostics of a BHT result: an end pinned in both
% DRTs; a flagged grid check (fit_bht checks the grid with a fit_drt proxy,
% so its R_inf is not shown); the extend button when a grid is suggested;
% an extended grid; then, per part, an unconverged search, an undetermined
% sigma_lambda limit and hyperparameters at a bound. Read these from the
% result so that a later warning (the grid check comes last) cannot hide
% them. The notes state the warnings that warning_note leaves out.
function notes = bht_notes(bht)

    d = bht.diagnostics;
    notes = {};
    if ~isempty(d.pinned_side)
        notes{end+1} = 'a DRT peak is pinned to the grid edge';
    end
    if isfield(d, 'grid_check') && ~isempty(d.grid_check) && d.grid_check.flagged
        names = {'fast', '', 'slow'};
        side = strjoin(names(d.grid_check.sides + 2), ' and ');
        if isempty(side)
            side = 'fast or slow';
        end
        notes{end+1} = sprintf('grid lacks support on the %s side', side);
    elseif isfield(d, 'grid_check') && ~isempty(d.grid_check) && d.grid_check.failed
        notes{end+1} = 'grid check failed, grid not checked';
    end
    if ~isempty(notes) && ~isempty(d.suggested_grid)
        notes{1} = [notes{1} ' (' char(964) ' grid: extend & refit)'];
    end
    if bht.grid_extended
        notes{end+1} = ['extended ' char(964) ' grid'];
    end
    parts = {'real', bht.out_dict_real; 'imaginary', bht.out_dict_imag};
    for p = 1:2
        out = parts{p, 2};
        if out.exitflag <= 0
            notes{end+1} = sprintf('%s hyperparameter search not converged', parts{p, 1}); %#ok<AGROW> two parts
        end
        if isfield(out, 'sigma_lambda_limit_status') && ...
                strcmp(out.sigma_lambda_limit_status, 'undetermined')
            notes{end+1} = sprintf('%s sigma_lambda upper limit undetermined', parts{p, 1}); %#ok<AGROW> two parts
        end
        bounded = out.at_bound(:) & ~(out.sigma_lambda_at_limit & [false; false; true]);
        if any(bounded)
            names = {'sigma_n', 'sigma_beta', 'sigma_lambda'};
            notes{end+1} = sprintf('%s %s at the search bound', parts{p, 1}, ...
                strjoin(names(bounded), ', ')); %#ok<AGROW> two parts
        end
    end


% Gaussian peaks of the simple DRT; without a result the simple fit runs first
function peak_analysis_Callback(hObject, eventdata, handles)

    if handles.data_exist && any(strcmp(handles.method_tag, {'credit', 'BHT'}))
        names = struct('credit', 'Bayesian', 'BHT', 'BHT');
        set_status(handles, sprintf(['Peak Fit applies to a simple DRT fit, not to ' ...
            'the %s result shown; run the simple DRT first.'], names.(handles.method_tag)));
        return
    end
    if ~handles.data_exist || ~accept_peak_number(handles)
        return
    end
    count = str2double(get(handles.peak_num, 'String'));
    if strcmp(handles.method_tag, 'none')
        handles = regularization_button_Callback(hObject, eventdata, handles);
        if strcmp(handles.method_tag, 'none')
            return
        end
    end
    fit = handles.result.fit;
    busy = begin_busy(handles, 'Gaussian peak fit'); %#ok<NASGU> onCleanup ends the busy state
    try
        [p, ~, report] = fit_gaussian_peaks(fit.tau_fine, fit.gamma_fine, count, ...
            struct('freq', handles.freq));
    catch err
        report_failure(handles, err, 'Peak Fit Failed');
        return
    end
    if window_closing(handles)
        return
    end
    handles.peak_previous = get(handles.peak_num, 'String');
    % the report of the peak fit gives the export its warnings
    result = struct('fit', fit, 'posterior', [], 'bht', [], 'peaks', p, 'peak_report', report);
    if isfield(handles.result, 'selection')
        result.selection = handles.result.selection;   % lambda of the fit under the peaks
    end
    sel = [];
    if isfield(result, 'selection')
        sel = result.selection;
    end
    status = [sprintf('%d Gaussian peak(s) fitted to the DRT, at tau =%s s.', size(p, 2), ...
        sprintf(' %.3g', exp(p(2, :)))) check_text([grid_notes(fit, sel, note_unit(handles)), peak_notes(report)]) ...
        warning_note()];
    publish_result(hObject, handles, 'peak', result, status);


% Draw VIEW (see drttools_plot) of the data and the current result. The data
% views work as soon as data exist; residuals and the DRT need a result.
function show_view(handles, view)

    if ~handles.data_exist || (strcmp(handles.method_tag, 'none') && ...
            any(strcmp(view, {'residual_re', 'residual_im', 'drt'})))
        return
    end
    result = handles.result;
    if isempty(result)
        result = struct();
    end
    result.freq = handles.freq;
    result.Z = handles.Z;
    [~, codes] = drt_type_menu();
    drttools_plot(result, handles.axes_panel_drt, view, codes(get(handles.DRT_type, 'Value')), ...
        struct('impedance_unit', impedance_unit(handles)));


% The impedance unit of the imported data as READ_EIS_FILE gives it
% (U+03A9, or U+03A9 and an area); U+03A9 before an import.
function unit = impedance_unit(handles)

    unit = char(937);
    if isfield(handles, 'import_info') && isfield(handles.import_info, 'impedance_unit')
        unit = handles.import_info.impedance_unit;
    end


% The unit of resistances in the status notes: 'ohm', or the
% area-specific unit of the imported data (U+03A9 cm^2, ...).
function unit = note_unit(handles)

    unit = impedance_unit(handles);
    if strcmp(unit, char(937))
        unit = 'ohm';
    end


% Nyquist plot of the EIS
function EIS_data_Callback(~, ~, handles)

    show_view(handles, 'nyquist');


% plot magnitude vs frequency
function Magnitude_Callback(~, ~, handles)

    show_view(handles, 'magnitude');


% angle vs frequency plot
function Phase_Callback(~, ~, handles)

    show_view(handles, 'phase');


% plot of the real part of EIS
function Re_data_Callback(~, ~, handles)

    show_view(handles, 're');


% plot of the imaginary part of EIS
function Im_data_Callback(~, ~, handles)

    show_view(handles, 'im');


% residual plot (real part)
function Residual_Re_Callback(~, ~, handles)

    show_view(handles, 'residual_re');


% residual plot (imaginary part)
function Residual_Im_Callback(~, ~, handles)

    show_view(handles, 'residual_im');


% DRT plot in the display type selected in the DRT-type menu; also the
% callback of that menu
function deconvolved_DRT_Callback(~, ~, handles)

    show_view(handles, 'drt');


% DRT-type menu: entry labels in display order and the display-type code
% (1-6, see drt_display) behind each entry. Gamma views come first,
% densities g second; within each group the abscissa runs tau, f_char, 1/tau.
% The densities show UNIT (default U+03A9), the impedance unit of the data.
function [labels, codes] = drt_type_menu(unit)

    if nargin < 1
        unit = char(937);
    end
    gamma_symbol = char(947);
    tau_symbol = char(964);
    ohm_symbol = unit;
    gamma_text = [gamma_symbol '(ln ' tau_symbol ')'];
    labels = { ...
        [gamma_text ' vs ' tau_symbol ' (s)'], ...
        [gamma_text ' vs f_char (Hz)'], ...
        [gamma_text ' vs 1/' tau_symbol ' (1/s)'], ...
        ['g_' tau_symbol ' (' ohm_symbol '/s) vs ' tau_symbol ' (s)'], ...
        ['g_f (' ohm_symbol '/Hz) vs f_char (Hz)'], ...
        ['g_1/' tau_symbol ' (' ohm_symbol ' s) vs 1/' tau_symbol ' (1/s)']};
    codes = [1, 2, 5, 3, 4, 6];


% BHT score
function EIS_Scores_Callback(~, ~, handles)

    if ~strcmp(handles.method_tag, 'BHT')
        if ~strcmp(handles.method_tag, 'none')
            set_status(handles, 'EIS scores come from a Hilbert-transform (BHT) run.');
        end
        return
    end
    show_view(handles, 'scores');


% export DRT data (simple, Bayesian, BHT or peaks)
function Export_DRT_Data_Callback(hObject, eventdata, handles)

    if strcmp(handles.method_tag, 'none')
        return
    end
    [baseFileName, folder] = uiputfile({'*.csv', 'csv files (*.csv)'; '*.txt', 'txt files (*.txt)'}, 'Select a file');
    if isequal(baseFileName, 0)
        return
    end
    choice = questdlg('Export grid?', 'Export DRT Data', 'Fine (10x)', 'Measurement-grid f_char', 'Fine (10x)');
    if isempty(choice)
        return
    end
    modes = {'fine', 'measurement'};
    export_drt_file(hObject, eventdata, handles, fullfile(folder, baseFileName), ...
        modes{1 + strcmp(choice, 'Measurement-grid f_char')});


% Write the DRT of the current result in the selected display type on the
% fine ('fine') or the measured ('measurement') grid. Also callable as
% DRTtools('export_drt_file', fig, [], handles, filename, mode).
function export_drt_file(~, ~, handles, filename, mode)

    [~, codes] = drt_type_menu();
    opts = struct('drt_type', codes(get(handles.DRT_type, 'Value')), 'import_info', handles.import_info);
    r = handles.result;
    if isfield(r, 'selection')
        opts.selection = r.selection;
    end
    try
        if strcmp(handles.method_tag, 'BHT')
            export_drt(filename, r.bht, mode, opts);
        else
            opts.posterior = r.posterior;
            opts.peaks = r.peaks;
            if isfield(r, 'peak_report')
                opts.peak_report = r.peak_report;
            end
            export_drt(filename, r.fit, mode, opts);
        end
    catch err
        errordlg(sprintf('Could not export %s.\n\n%s', 'the DRT data', err.message), 'Export Error');
    end


% export the regressed EIS
function Export_Fit_Data_Callback(hObject, eventdata, handles)

    if strcmp(handles.method_tag, 'none')
        return
    end
    [baseFileName, folder] = uiputfile({'*.txt', 'txt files (*.txt)'; '*.csv', 'csv files (*.csv)'}, 'Select a file');
    if isequal(baseFileName, 0)
        return
    end
    export_fit_file(hObject, eventdata, handles, fullfile(folder, baseFileName));


% Also callable as DRTtools('export_fit_file', fig, [], handles, filename).
function export_fit_file(~, ~, handles, filename)

    source = handles.result.fit;
    if strcmp(handles.method_tag, 'BHT')
        source = handles.result.bht;
    end
    opts = struct('import_info', handles.import_info);
    if isfield(handles.result, 'selection')
        opts.selection = handles.result.selection;
    end
    try
        export_fit_eis(filename, source, opts);
    catch err
        errordlg(sprintf('Could not export %s.\n\n%s', 'the fitted EIS data', err.message), 'Export Error');
    end


% export figures
function Save_DRT_figure_Callback(hObject, eventdata, handles)

    [baseFileName, folder] = uiputfile(fullfile(pwd, '*.fig'), 'Name a file');
    if isequal(baseFileName, 0)
        return
    end
    save_figure_file(hObject, eventdata, handles, fullfile(folder, baseFileName));


% Copy the plot and its legend into a hidden figure of print size and save
% it in the format of the file extension. Also callable as
% DRTtools('save_figure_file', fig, [], handles, filename).
function save_figure_file(~, ~, handles, filename)

    ax = handles.axes_panel_drt;
    figure_copy = figure('Visible', 'off');
    closer = onCleanup(@() close(figure_copy));
    copyobj([ax, ax.Legend], figure_copy);
    set_print_size(figure_copy);
    % a saved .fig opens visible
    set(figure_copy, 'CreateFcn', 'set(gcbo, ''Visible'', ''on'')');
    try
        saveas(figure_copy, filename);
    catch err
        errordlg(sprintf('Could not export %s.\n\n%s', 'the DRT figure', err.message), 'Export Error');
    end
    clear closer


% Page of the saved DRT figure: 49.5 cm x 38.5 cm with no margins (larger
% than A3); on screen the figure is half that size, with the same aspect.
function set_print_size(fig)

    page = 1.1*[45, 35];
    set(fig, 'Units', 'centimeters', 'Position', [0, 0, page/2], ...
        'PaperUnits', 'centimeters', 'PaperSize', page, ...
        'PaperPosition', [0, 0, page], 'PaperOrientation', 'portrait');


% Short, noun-first names for the settings labels and cards. The .fig keeps
% its original strings; they are replaced here so the .fig need not be
% re-saved by a newer MATLAB release. apply_panel_layout places the labels.
function apply_panel_labels(handles)

    names = { ...
        'text5', 'Data File'; ...
        'text47', 'DRT Type'; ...
        'text2', 'Discretization'; ...
        'text9', 'Fitted Data'; ...
        'text37', 'Inductance'; ...
        'text23', 'Derivative Order'; ...
        'text30', ['Regularization (' char(955) ')']; ...
        'text43', 'Bayesian Samples'; ...
        'text32', 'Shape Control'; ...
        'text1', 'Shape Value'; ...
        'text40', 'Simple DRT'; ...
        'text42', 'Bayesian DRT'; ...
        'text45', 'Hilbert Transform'; ...
        'text48', 'Peak Count'; ...
        'text49', 'Peak Fit'; ...
        'text31', 'DRT Results'; ...
        'text46', 'EIS Fit'; ...
        'text8', 'Figure'};
    for k = 1:size(names, 1)
        set(handles.(names{k, 1}), 'String', names{k, 2});
    end
    titles = { ...
        'uipanel1', 'Settings'; ...
        'RBF_option', 'RBF Options'; ...
        'uipanel7', 'Run'; ...
        'uipanel13', 'Peak Analysis'; ...
        'uipanel4', 'Export'};
    for k = 1:size(titles, 1)
        set(handles.(titles{k, 1}), 'Title', titles{k, 2});
    end


% Colours and type for the control panels (not the plots). Cards are white
% on a light grey window; the accent is the plot palette's blue so the
% controls and the figures read as one tool.
function theme = panel_theme()

    theme.font_name = 'Helvetica';
    theme.window = [0.937, 0.945, 0.957];
    theme.card = [1, 1, 1];
    theme.border = [0.82, 0.84, 0.87];
    theme.text = [0.16, 0.18, 0.22];
    theme.muted = [0.42, 0.45, 0.50];
    theme.accent = [0.00, 0.42, 0.76];
    theme.accent_text = [1, 1, 1];
    theme.button = [0.96, 0.965, 0.975];
    theme.tab = [0.89, 0.905, 0.925];
    theme.alert = [0.70, 0.10, 0.10];
    theme.title_size = 12;
    theme.label_size = 10.5;
    theme.control_size = 10.5;
    theme.small_size = 10;


% Apply panel_theme to the .fig controls and lay them out (place_layout):
% a sidebar of cards (label column, control column), a strip of view tabs
% and the plot card.
function apply_panel_layout(handles)

    theme = panel_theme();
    set(handles.figure1, 'Color', theme.window);
    [sections, tabs] = layout_tags();
    primary_buttons = {'pushbutton19', 'regularization_button', ...
        'pushbutton27', 'pushbutton31', 'pushbutton37'};

    for section = 1:size(sections, 1)
        set(handles.(sections{section, 1}), ...
            'BackgroundColor', theme.card, 'BorderType', 'line', ...
            'HighlightColor', theme.border, 'BorderWidth', 1, ...
            'FontName', theme.font_name, 'FontSize', theme.title_size, ...
            'FontWeight', 'bold', 'ForegroundColor', theme.text, ...
            'TitlePosition', 'lefttop');
        rows = sections{section, 2};
        for row = 1:size(rows, 1)
            style_control(handles.(rows{row, 2}), theme, any(strcmp(rows{row, 2}, primary_buttons)));
            set(handles.(rows{row, 1}), 'HorizontalAlignment', 'left', ...
                'FontName', theme.font_name, 'FontSize', theme.label_size, ...
                'FontWeight', 'normal', 'ForegroundColor', theme.text, ...
                'BackgroundColor', theme.card);
        end
    end
    for k = 1:numel(tabs)
        set(handles.(tabs{k}), ...
            'FontName', theme.font_name, 'FontSize', theme.control_size, ...
            'FontWeight', 'normal', 'BackgroundColor', theme.tab, ...
            'ForegroundColor', theme.text);
    end

    % plot card holding the axes and the control rows above them
    panel = handles.panel_drt;
    set(panel, 'BackgroundColor', theme.card, 'BorderType', 'line', ...
        'HighlightColor', theme.border, 'BorderWidth', 1);
    children = findall(panel, 'Type', 'uicontrol');
    for k = 1:numel(children)
        style_control(children(k), theme, false);
    end

    set([handles.tau_grid_min_label, handles.tau_grid_max_label, ...
        handles.tau_grid_density_label, handles.tau_grid_label], ...
        'ForegroundColor', theme.muted, 'FontSize', theme.small_size);
    set(handles.tau_grid_info, 'ForegroundColor', theme.muted, 'FontSize', theme.small_size - 0.5);
    set([handles.tau_grid_mode, handles.tau_grid_min, handles.tau_grid_max, ...
        handles.tau_grid_density], 'FontSize', theme.small_size);
    set(handles.selection_status, 'FontWeight', 'bold', 'FontSize', theme.small_size);
    set(handles.running_signal, 'HorizontalAlignment', 'right', ...
        'FontWeight', 'bold', 'ForegroundColor', theme.accent);
    set(handles.operation_cancel, 'ForegroundColor', theme.alert);


% Sidebar cards with their rows of label and control, and the view tabs.
function [sections, tabs] = layout_tags()

    sections = { ...
        'uipanel1', { ...
            'text5', 'pushbutton19'; ...
            'imaginary_convention_label', 'imaginary_convention'; 'text47', 'DRT_type'; ...
            'text2', 'dis_button'; 'text9', 'plot_pop'; ...
            'text37', 'inductance'; 'text23', 'derivative'; ...
            'text30', 'value'; 'text43', 'sample_number'}; ...
        'RBF_option', {'text32', 'shape'; 'text1', 'coeff'}; ...
        'uipanel7', { ...
            'text40', 'regularization_button'; ...
            'text42', 'pushbutton27'; 'text45', 'pushbutton31'}; ...
        'uipanel13', {'text48', 'peak_num'; 'text49', 'pushbutton37'}; ...
        'uipanel4', { ...
            'text31', 'pushbutton21'; 'text46', 'pushbutton28'; ...
            'text8', 'Save_butt'}};
    tabs = {'EIS_data', 'pushbutton34', 'pushbutton35', 'pushbutton29', ...
        'pushbutton30', 'pushbutton32', 'pushbutton33', 'deconvolved_DRT', 'pushbutton36'};


% Widths in cm of the settings column: left edge and width of its controls,
% width of its cards, and EXTRA, by which the cards are wider than 9.9 cm.
% The controls are 5.9 cm wide, or as wide as the longest entry of the
% pop-up menus of the column needs (its text and 0.85 cm for the arrow
% button). Fonts are set in points, so the width of an entry in cm depends
% on the machine. The entries are measured with a hidden text control of
% the font of their menu; the result is kept with the entries and fonts it
% holds for, so that a resize creates no control.
function column = settings_column(handles)

    sections = layout_tags();
    rows = vertcat(sections{:, 2});
    menus = rows(cellfun(@(tag) strcmp(get(handles.(tag), 'Style'), 'popupmenu'), rows(:, 2)), 2);
    key = cell(numel(menus), 4);
    for k = 1:numel(menus)
        menu = handles.(menus{k});
        key(k, :) = {cellstr(get(menu, 'String')), get(menu, 'FontName'), ...
            get(menu, 'FontSize'), get(menu, 'FontWeight')};
    end
    measured = getappdata(handles.figure1, 'layout_menu_width');
    if isempty(measured) || ~isequal(measured.key, key)
        measured = struct('key', {key}, 'width', 0);
        for k = 1:numel(menus)
            probe = uicontrol(get(handles.(menus{k}), 'Parent'), 'Style', 'text', 'Visible', 'off', ...
                'Units', 'centimeters', 'FontName', key{k, 2}, 'FontSize', key{k, 3}, ...
                'FontWeight', key{k, 4});
            for entry = 1:numel(key{k, 1})
                set(probe, 'String', key{k, 1}{entry});
                extent = get(probe, 'Extent');
                measured.width = max(measured.width, extent(3));
            end
            delete(probe);
        end
        setappdata(handles.figure1, 'layout_menu_width', measured);
    end
    column.control_left = 3.6;
    column.control_width = max(5.9, measured.width + 0.85);
    column.extra = column.control_width - 5.9;
    column.width = 9.9 + column.extra;


% Place the controls in centimetres for the current window size. The
% sidebar keeps the card sizes of the start-up window and stays at the top
% left; the view tabs and the plot card take the rest of the window. At the
% start-up size (handles.layout_reference, wider by what the settings
% column is wider than 9.9 cm) nothing moves.
function place_layout(handles)

    set(handles.figure1, 'Units', 'centimeters');
    figure_size = get(handles.figure1, 'Position');
    figure_size = figure_size(3:4);
    column = settings_column(handles);
    reference = handles.layout_reference.figure + [column.extra, 0];

    margin = 0.4;
    gap = 0.25;
    sidebar_width = column.width;
    tab_height = 0.75;
    main_left = margin + sidebar_width + gap;
    main_width = figure_size(1) - main_left - margin;
    main_top = figure_size(2) - margin;

    % sidebar: one card per section, rows of label and control
    [sections, tabs] = layout_tags();
    title_height = 0.75;
    bottom_padding = 0.2;
    row_count = sum(cellfun(@(rows) size(rows, 1), sections(:, 2)));
    section_count = size(sections, 1);
    row_pitch = (reference(2) - 2*margin - (section_count - 1)*gap - ...
        section_count*(title_height + bottom_padding))/row_count;
    row_pitch = min(row_pitch, 0.9);
    control_height = min(0.66, row_pitch - 0.12);
    label_left = 0.35;
    control_left = column.control_left;
    control_width = column.control_width;

    top = main_top;
    for section = 1:section_count
        panel = handles.(sections{section, 1});
        rows = sections{section, 2};
        height = title_height + bottom_padding + size(rows, 1)*row_pitch;
        set(panel, 'Units', 'centimeters', ...
            'Position', [margin, top - height, sidebar_width, height]);
        % the card size never changes, but its InnerPosition does once the
        % card is drawn; the rows keep the start-up value
        inner_height = getappdata(panel, 'layout_inner_height');
        if isempty(inner_height)
            inner_height = panel_inner_height(panel, height - title_height);
            setappdata(panel, 'layout_inner_height', inner_height);
        end
        for row = 1:size(rows, 1)
            centre = inner_height - 0.1 - (row - 0.5)*row_pitch;
            set(handles.(rows{row, 2}), 'Units', 'centimeters', 'Position', ...
                [control_left, centre - control_height/2, control_width, control_height]);
            label = handles.(rows{row, 1});
            set(label, 'Units', 'centimeters');
            place_label(label, label_left, centre, control_left - label_left - 0.1);
        end
        top = top - height - gap;
    end

    % Wrap the view buttons before the residual labels would be clipped.
    tab_gap = 0.08;
    per_row = max(1, floor((main_width + tab_gap)/2.38));
    tab_rows = ceil(numel(tabs)/per_row);
    per_row = ceil(numel(tabs)/tab_rows);
    for k = 1:numel(tabs)
        line = floor((k - 1)/per_row);
        count = min(per_row, numel(tabs) - line*per_row);
        tab_width = (main_width - (count - 1)*tab_gap)/count;
        set(handles.(tabs{k}), 'Units', 'centimeters', 'Position', ...
            [main_left + mod(k - 1, per_row)*(tab_width + tab_gap), ...
            main_top - tab_height - line*(tab_height + tab_gap), tab_width, tab_height]);
    end

    tab_space = tab_height + (tab_rows - 1)*(tab_height + tab_gap);
    set(handles.panel_drt, 'Units', 'centimeters', 'Position', [main_left, margin, ...
        main_width, main_top - tab_space - gap - margin]);
    place_panel_rows(handles, [reference(1) - main_left - margin, ...
        reference(2) - 2*margin - tab_height - gap]);


% SizeChangedFcn of the window, also during a run: a window smaller than
% the start-up size (wider by what the settings column is wider than 9.9 cm,
% settings_column) is set back to it (keeping its top edge, unless that
% would move it below the screen), the controls follow the size and the
% status line is wrapped again to its new width. Nothing else changes: the
% run, its busy row and the plot are untouched.
function figure_resized(hObject, ~, handles)

    if ~isgraphics(hObject) || ~isfield(handles, 'layout_reference')
        return
    end
    set(hObject, 'Units', 'centimeters');
    column = settings_column(handles);
    minimum = handles.layout_reference.figure + [column.extra, 0];
    % a size change while the controls are placed (the window manager
    % animating a maximize) can interrupt this function, and the interrupted
    % pass then ends with the old size; place them again until the size holds
    for attempt = 1:5
        position = get(hObject, 'Position');
        % 0.05 cm: below one pixel, the rounding of a size in centimetres
        if strcmp(get(hObject, 'WindowState'), 'normal') && any(position(3:4) < minimum - 0.05)
            fitted = max(position(3:4), minimum);
            bottom = max(position(2) + position(4) - fitted(2), 0);
            set(hObject, 'Position', [position(1), bottom, fitted]);
            position = get(hObject, 'Position');
        end
        place_layout(handles);
        if isequal(get(hObject, 'Position'), position)
            break
        end
    end
    status = get(handles.selection_status, 'Tooltip');
    if ~isempty(status)
        set_status(handles, status);
    end


% Rows of the plot card above the axes, in normalized [left width] spans
% and row centres. The numbers are those of the start-up card, of size
% REFERENCE in cm; in a larger card the rows keep their distance from the
% top and side edges and their height, and the axes keep their margins.
function place_panel_rows(handles, reference)

    panel_size = get_size_cm(handles.panel_drt);
    panel_width = panel_size(1);
    if panel_width < 21.4
        compact_panel_rows(handles, panel_size);
        return
    end
    scale = reference./panel_size;
    from_top = @(y) 1 - (1 - y)*scale(2);
    edge = 0.015*scale(1);
    % row 1: status line (two lines of text) and selection mode, whose
    % entries need about 5 cm
    row = from_top(0.960);
    mode_width = 5.2/panel_width;
    mode_left = 1 - edge - mode_width;
    height = max(0.058*scale(2), two_line_height(handles.selection_status));
    set(handles.selection_status, 'Units', 'normalized', 'Position', [edge, ...
        min(row - height/2, from_top(0.99) - height), mode_left - 2*edge, height]);
    place_row_control(handles, 'selection_mode', [mode_left, mode_width], row, 0.04*scale(2));
    % row 2: tau grid, left to right. Labels take their text width, fields
    % a fixed width in centimetres; the margin note fills the rest. The
    % label texts do not change; their width is measured once, as the
    % normalized Extent shifts slightly once the card is drawn.
    row = from_top(0.900);
    items = { ...
        'tau_grid_label', 0; 'tau_grid_mode', 3.9; ...
        'tau_grid_min_label', 0; 'tau_grid_min', 2.3; ...
        'tau_grid_max_label', 0; 'tau_grid_max', 2.3; ...
        'tau_grid_density_label', 0; 'tau_grid_density', 1.1};
    left = edge;
    for k = 1:size(items, 1)
        control = handles.(items{k, 1});
        if items{k, 2} > 0
            width = items{k, 2}/panel_width;
            after = 0.4/panel_width;
        else
            width_cm = getappdata(control, 'layout_width_cm');
            if isempty(width_cm)
                set(control, 'Units', 'normalized');
                extent = get(control, 'Extent');
                width_cm = extent(3)*panel_width + 0.15;
                setappdata(control, 'layout_width_cm', width_cm);
            end
            width = width_cm/panel_width;
            after = 0.1/panel_width;
        end
        place_row_control(handles, items{k, 1}, [left, width], row, 0.04*scale(2));
        left = left + width + after;
    end
    left = left + 0.2/panel_width;
    height = max(0.054*scale(2), two_line_height(handles.tau_grid_info));
    set(handles.tau_grid_info, 'Units', 'normalized', 'Position', ...
        [left, row - height/2, 1 - edge - left, height]);
    % row 3, shown only during a run: progress, "Running...", Cancel
    row = from_top(0.854);
    place_row_control(handles, 'operation_progress', [edge, 0.63], row, 0.04*scale(2));
    place_row_control(handles, 'running_signal', [0.65, mode_left - 0.01*scale(1) - 0.65], row, ...
        0.04*scale(2));
    place_row_control(handles, 'operation_cancel', [mode_left, mode_width], row, 0.034*scale(2));
    place_row_control(handles, 'extend_grid', [mode_left, mode_width], row, 0.034*scale(2));
    % axes: the start-up frame ends at 0.83, below row 3
    frame = handles.layout_reference.axes;
    margins = [frame(1:2), 1 - frame(1:2) - frame(3:4)].*[scale, scale];
    set(handles.axes_panel_drt, 'Position', [margins(1:2), 1 - margins(1:2) - margins(3:4)]);


% Narrow plot card. Keep each grid label next to its field. The status
% and progress messages get the full width, with Cancel in the same slot
% as Extend between runs. Dimensions below are centimetres from the top.
function compact_panel_rows(handles, panel_size)

    w = panel_size(1);
    h = panel_size(2);
    inset = 0.18;
    gap = 0.16;
    half = (w - 2*inset - gap)/2;
    right = inset + half + gap;
    row = @(tag, x, y, width, height) place_row_control(handles, tag, ...
        [x, width]/w, 1 - y/h, height/h);
    for item = {'selection_status', 'tau_grid_info', 'operation_progress'}
        set(handles.(item{1}), 'Units', 'normalized');
    end
    status_h = max(1.05/h, two_line_height(handles.selection_status));
    set(handles.selection_status, 'Position', [inset/w, 1 - 0.12/h - status_h, ...
        1 - 2*inset/w, status_h]);
    y = status_h*h + 0.66;
    row('selection_mode', inset, y, half, 0.72);
    row('tau_grid_label', right, y, 1.12, 0.72);
    row('tau_grid_mode', right + 1.18, y, half - 1.18, 0.72);
    y = y + 0.87;
    row('tau_grid_min_label', inset, y, 1.48, 0.72);
    row('tau_grid_min', inset + 1.54, y, half - 1.54, 0.72);
    row('tau_grid_max_label', right, y, 1.48, 0.72);
    row('tau_grid_max', right + 1.54, y, half - 1.54, 0.72);
    note_h = max(1.02/h, two_line_height(handles.tau_grid_info));
    y = y + 0.49 + note_h*h/2;
    row('tau_grid_density_label', inset, y, 2.4, 0.72);
    row('tau_grid_density', inset + 2.46, y, half - 2.46, 0.72);
    set(handles.tau_grid_info, 'Position', [right/w, 1 - y/h - note_h/2, half/w, note_h]);
    y = y + note_h*h/2 + 0.45;
    row('running_signal', inset, y, half, 0.7);
    row('operation_cancel', right, y, half, 0.7);
    row('extend_grid', right, y, half, 0.7);
    set(handles.operation_progress, 'Position', [inset/w, 1 - (y + 1.39)/h, ...
        1 - 2*inset/w, 1/h]);
    % Leave space for tick labels and titles even on the narrowest plot.
    set(handles.axes_panel_drt, 'Position', [2.55/w, 2.08/h, ...
        1 - 3.55/w, 1 - (y + 4.17)/h]);


% Normalized height of two lines of text in a static text CONTROL with
% its current font, so that larger system fonts are not cut off.
function height = two_line_height(control)

    text = get(control, 'String');
    set(control, 'Units', 'normalized', 'String', {'Xg', 'Xg'});
    extent = get(control, 'Extent');
    set(control, 'String', text);
    height = extent(4);


% Width and height of a graphics object in centimetres.
function dimensions = get_size_cm(object)

    units = get(object, 'Units');
    set(object, 'Units', 'centimeters');
    position = get(object, 'Position');
    set(object, 'Units', units);
    dimensions = position(3:4);


% Usable height of a panel below its title, in centimetres.
function height = panel_inner_height(panel, fallback)

    inner = get(panel, 'InnerPosition');
    height = inner(4);
    if ~(isfinite(height) && height > 0 && height <= fallback + 0.5)
        height = fallback;
    end


% Font, colour and frame of one control; primary buttons take the accent.
function style_control(control, theme, primary)

    style = get(control, 'Style');
    set(control, 'FontName', theme.font_name, 'FontSize', theme.control_size, 'FontWeight', 'normal');
    switch style
        case 'pushbutton'
            if primary
                set(control, 'BackgroundColor', theme.accent, ...
                    'ForegroundColor', theme.accent_text, 'FontWeight', 'bold');
            else
                set(control, 'BackgroundColor', theme.button, 'ForegroundColor', theme.text);
            end
        case {'edit', 'popupmenu'}
            set(control, 'BackgroundColor', [1, 1, 1], 'ForegroundColor', theme.text);
            if strcmp(style, 'edit')
                set(control, 'HorizontalAlignment', 'center');
            end
        case 'text'
            set(control, 'BackgroundColor', theme.card, 'ForegroundColor', theme.text, ...
                'FontSize', theme.label_size);
    end


% Place a static label left of a control, vertically centred on CENTRE.
function place_label(label, left, centre, width)

    set(label, 'Position', [left, centre - 0.3, width, 0.6]);
    extent = get(label, 'Extent');
    height = 0.6;
    if extent(4) > 0
        height = extent(4);
    end
    % static text draws from the top of its box, a little above the centre
    % of a control of the same height; drop it to the baseline
    set(label, 'Position', [left, centre - height/2 - 0.06, width, height]);


% Place a plot-card control in a normalized row [left width] at CENTRE.
% HEIGHT applies to non-text controls; text is fitted to its own height.
function place_row_control(handles, tag, span, centre, height)

    control = handles.(tag);
    set(control, 'Units', 'normalized');
    if strcmp(get(control, 'Style'), 'text')
        set(control, 'Position', [span(1), centre - 0.02, span(2), 0.04]);
        extent = get(control, 'Extent');
        height = 0.03;
        if extent(4) > 0
            height = extent(4);
        end
        set(control, 'Position', [span(1), centre - height/2 + 0.002, span(2), height]);
    else
        set(control, 'Position', [span(1), centre - height/2, span(2), height]);
    end
