function drttools_plot(result, ax, view, drt_type, opts)
%DRTTOOLS_PLOT Draw one DRTtools view of the data and a result.
%   DRTTOOLS_PLOT(RESULT, AX, VIEW, DRT_TYPE) clears the axes AX and draws
%   VIEW in the DRTtools style. RESULT is a struct with the fields
%     freq, Z     measured data [Hz, ohm]
%     fit         FIT_DRT result, or []
%     posterior   SAMPLE_DRT_POSTERIOR result of fit, or []
%     peaks       FIT_GAUSSIAN_PEAKS parameters of fit, or []
%     bht         FIT_BHT result, or []
%     selection   SELECT_LAMBDA_CV result that chose fit's lambda, or []
%   Missing fields count as []. VIEW is one of
%     'nyquist', 'magnitude', 'phase', 're', 'im'   data, and the model if any
%     'residual_re', 'residual_im'   residuals of fit or bht
%     'drt'      the DRT in display type DRT_TYPE (DRT_DISPLAY code 1-6,
%                default 1)
%     'scores'   the EIS scores of bht
%     'empty'    styled axes without data
%   A Bayesian result shows its credible band, a peak result its Gaussian
%   peaks and a BHT result the Hilbert prediction with its +-3 sigma band.
%
%   The data may be in any order. The measured points are drawn as given;
%   the model, the band and the residuals are drawn at the frequencies of
%   the fit or BHT result (sorted by descending frequency), so that each
%   value sits at its own frequency. freq and Z must be vectors of one
%   length and, when a fit or BHT result is present, its frequencies must be
%   those of freq (relative tolerance 1e-12); otherwise
%   DRTtools:InvalidPlotData is raised. An invalid view or DRT type is
%   refused before the axes are changed, and the hold state of AX is the
%   same after the call as before it.
%
%   DRTTOOLS_PLOT(RESULT, AX, VIEW, DRT_TYPE, OPTS) and DRTTOOLS_PLOT(RESULT,
%   AX, VIEW, OPTS) take the option impedance_unit, the unit written in the
%   axis labels in place of ohm: the ohm or the ohm times an area, as
%   READ_EIS_FILE gives it in INFO.impedance_unit (for example U+03A9
%   cm^2). Without it (default []) the labels use the field
%   RESULT.import_info.impedance_unit when RESULT has it, else the ohm. The
%   values drawn do not change. Other units raise DRTtools:InvalidOptions.
%
%   See also DRT_DISPLAY, FIT_DRT, FIT_BHT.

    if nargin == 4 && isstruct(drt_type)
        opts = drt_type;
        drt_type = 1;
    elseif nargin < 5
        opts = [];
    end
    if nargin < 4
        drt_type = 1;
    end
    opts = check_options(opts, struct('impedance_unit', []), 'drttools_plot');
    unit = opts.impedance_unit;
    if isempty(unit) && isfield(result, 'import_info') && isstruct(result.import_info) && ...
            isscalar(result.import_info) && isfield(result.import_info, 'impedance_unit')
        unit = result.import_info.impedance_unit;
    end
    unit = tex_label('\Omega', unit);   % DRTtools:InvalidOptions for other units
    for name = {'freq', 'Z', 'fit', 'posterior', 'peaks', 'bht', 'selection'}
        if ~isfield(result, name{1})
            result.(name{1}) = [];
        end
    end
    views = {'empty', 'nyquist', 'magnitude', 'phase', 're', 'im', ...
        'residual_re', 'residual_im', 'drt', 'scores'};
    if ~any(strcmp(view, views))
        error('DRTtools:UnknownOption', 'Unknown view "%s"; use one of: %s.', ...
            view, strjoin(views, ', '));
    end
    if (startsWith(view, {'residual', 'drt'}) && isempty(result.fit) && isempty(result.bht)) || ...
            (strcmp(view, 'scores') && isempty(result.bht))
        error('DRTtools:NoResult', 'The "%s" view needs a fit result.', view);
    end
    if ~strcmp(view, 'empty')
        check_data(result, any(strcmp(view, {'nyquist', 'magnitude', 'phase', 're', 'im'})));
    end
    if strcmp(view, 'drt')
        drt_display(1, 1, drt_type);   % raises DRTtools:InvalidDRTType
    end
    style = plot_style();
    next_plot = get(ax, 'NextPlot');
    restore = onCleanup(@() restore_next_plot(ax, next_plot));
    reset_axes(ax);
    switch view
        case 'empty'
            apply_axes_style(ax);
        case 'nyquist'
            plot_nyquist(ax, result, style, unit);
        case {'magnitude', 'phase', 're', 'im'}
            plot_frequency(ax, result, view, style, unit);
        case {'residual_re', 'residual_im'}
            plot_residual(ax, result, view(end-1:end), style, unit);
        case 'drt'
            plot_drt(ax, result, drt_type, style, unit);
        case 'scores'
            plot_scores(ax, result.bht.out_scores, style);
    end
    delete(restore);
end


% freq and Z are vectors of one length (needed by the data views); a fit or
% BHT result was computed from them, so its frequencies are freq sorted by
% descending frequency.
function check_data(result, need_data)

    f = result.freq;
    Z = result.Z;
    if ~need_data && isempty(f) && isempty(Z)
        return
    end
    if ~isnumeric(f) || ~isreal(f) || ~isvector(f) || ~isnumeric(Z) || ...
            ~isvector(Z) || numel(f) ~= numel(Z)
        error('DRTtools:InvalidPlotData', ['freq and Z must be numeric vectors ' ...
            'of one length; got %d and %d values.'], numel(f), numel(Z));
    end
    expected = sort(double(f(:)), 'descend');
    for name = {'fit', 'bht'}
        r = result.(name{1});
        if isempty(r)
            continue
        end
        if numel(r.freq) ~= numel(expected) || ...
                any(abs(r.freq(:) - expected) > 1e-12*abs(expected))
            error('DRTtools:InvalidPlotData', ['The %s result has %d frequencies ' ...
                'that are not those of the %d data points; plot it with the data ' ...
                'it was computed from.'], name{1}, numel(r.freq), numel(expected));
        end
    end
end


function restore_next_plot(ax, next_plot)

    if isgraphics(ax)
        set(ax, 'NextPlot', next_plot);
    end
end


function reset_axes(ax)

    legend(ax, 'off');
    cla(ax);
    axis(ax, 'normal');
    axis(ax, 'auto');
    % FontUnits: the legacy .fig stores normalized axes fonts
    set(ax, 'XScale', 'linear', 'YScale', 'linear', 'XTickMode', 'auto', ...
        'XTickLabelMode', 'auto', 'YTickMode', 'auto', 'YTickLabelMode', 'auto', ...
        'XMinorTick', 'off', 'XTickLabelRotation', 0, 'FontUnits', 'points');
    title(ax, '');
    xlabel(ax, '');
    ylabel(ax, '');
    hold(ax, 'on');
end


% Model impedances at the frequencies F_MODEL of the result (sorted by
% descending frequency, unlike the data perhaps): the DRT model, or the
% regressed Z_mu and the Hilbert prediction Z_H of a BHT; with colours and
% legend entries.
function [series, f_model] = model_series(result, style)

    if ~isempty(result.bht)
        r = result.bht;
        f_model = r.freq;
        series = {r.mu_Z_re + 1i*r.mu_Z_im, style.model, '{\itZ}_{\mu} (regressed)'; ...
            r.mu_Z_H_re_agm + 1i*r.mu_Z_H_im_agm, style.hilbert, '{\itZ}_{H} (Hilbert transform)'};
    elseif ~isempty(result.fit)
        f_model = result.fit.freq;
        series = {result.fit.Z_fit, style.model, 'DRT model'};
    else
        f_model = [];
        series = cell(0, 3);
    end
end


% UNIT, here and below: the impedance unit in TeX, '\Omega' by default.
function plot_nyquist(ax, result, style, unit)

    series = model_series(result, style);
    items = plot_measured(ax, real(result.Z), -imag(result.Z), style);
    extent = result.Z(:);
    for k = 1:size(series, 1)
        items(end+1) = plot_curve(ax, real(series{k, 1}), -imag(series{k, 1}), series{k, 2}, style); %#ok<AGROW> a handful of series
        extent = [extent; series{k, 1}(:)]; %#ok<AGROW> a handful of series
    end
    if ~isempty(series)
        % 'best' ignores the square plot box of an equal-aspect axes
        style_legend(ax, items, ['Measured', series(:, 3)'], style, 'Location', 'northwest');
    end
    xlabel(ax, ['{\itZ}\prime / ' unit]);
    ylabel(ax, ['\minus{\itZ}\dprime / ' unit]);
    style_nyquist_axes(ax, real(extent), -imag(extent));
end


% |Z|, phase, Z' or -Z'' against the measured frequency. With a BHT result,
% Re and Im also show the +-3 sigma band of the Hilbert prediction.
function plot_frequency(ax, result, view, style, unit)

    parts = struct('magnitude', {{@abs, ['|{\itZ}| / ' unit], ''}}, ...
        'phase', {{@(z) rad2deg(angle(z)), 'arg {\itZ} / \degsign', ''}}, ...
        're', {{@real, ['{\itZ}\prime / ' unit], 'band_re_agm'}}, ...
        'im', {{@(z) -imag(z), ['\minus{\itZ}\dprime / ' unit], 'band_im_agm'}});
    [transform, y_label, band] = parts.(view){:};
    f = result.freq;
    [series, f_model] = model_series(result, style);
    show_band = ~isempty(result.bht) && ~isempty(band);
    if show_band
        centre = transform(series{2, 1});
        width = 3*result.bht.(band);
        band_patch = plot_band(ax, f_model, centre - width, centre + width, style.credible_band);
    end
    items = plot_measured(ax, f, transform(result.Z), style);
    for k = 1:size(series, 1)
        items(end+1) = plot_curve(ax, f_model, transform(series{k, 1}), series{k, 2}, style); %#ok<AGROW> a handful of series
    end
    names = ['Measured', series(:, 3)'];
    if show_band
        items(end+1) = band_patch;
        names{end+1} = '\pm3\sigma band';
    end
    if ~isempty(series)
        style_legend(ax, items, names, style);
    end
    xlabel(ax, '{\itf}_{obs} / Hz');
    ylabel(ax, y_label);
    style_log_axes(ax, [min(f), max(f)], []);
end


% Residuals of PART ('re' or 'im'), model minus data; for BHT the Hilbert
% prediction minus data inside its +-3 sigma band. They are drawn at the
% frequencies of the result. The y axis is symmetric.
function plot_residual(ax, result, part, style, unit)

    width = 0;
    if ~isempty(result.bht)
        f = result.bht.freq;
        residual = result.bht.(['res_H_' part]);
        width = 3*result.bht.(['band_' part '_agm']);
        plot_band(ax, f, -width, width, style.residual_band);
    elseif strcmp(part, 're')
        f = result.fit.freq;
        residual = real(result.fit.residual);
    else
        f = result.fit.freq;
        residual = imag(result.fit.residual);
    end
    plot_measured(ax, f, residual, style);
    yline(ax, 0, '-', 'Color', style.reference, 'LineWidth', 0.8);
    y_max = 1.1*max([abs(residual(:)); abs(width(:))]);
    xlabel(ax, '{\itf}_{obs} / Hz');
    ylabel(ax, residual_label(result, part, unit));
    style_log_axes(ax, [min(f), max(f)], [-y_max, y_max]);
end


% The BHT residual includes the nuisance term of the Hilbert prediction
% (R_inf, or omega*L_0 when L is fitted). A fit to the other part only
% predicts PART without identifying R_inf or L.
function label = residual_label(result, part, unit)

    if strcmp(part, 're')
        [mark, nuisance, other_data, not_identified] = deal('\prime', '{\itR}_{\infty} + ', 'Im Data', '{\itR}_{\infty}');
    else
        [mark, nuisance, other_data, not_identified] = deal('\dprime', '\omega{\itL}_{0} + ', 'Re Data', '{\itL}');
    end
    if ~isempty(result.bht)
        if strcmp(part, 'im') && ~result.bht.inductance
            nuisance = '';
        end
        label = sprintf('(%s{\\itZ}%s_{H} \\minus {\\itZ}%s_{exp}) / %s', nuisance, mark, mark, unit);
    elseif strcmp(result.fit.data_used, other_data)
        label = sprintf(['({\\itZ}%s_{cross} \\minus {\\itZ}%s_{exp}) / %s ' ...
            '(cross-prediction; %s not identified)'], mark, mark, unit, not_identified);
    else
        label = sprintf('({\\itZ}%s_{model} \\minus {\\itZ}%s_{exp}) / %s', mark, mark, unit);
    end
end


function plot_drt(ax, result, type, style, unit)

    if ~isempty(result.bht)
        r = result.bht;
        [x, y_re, labels] = drt_display(r.tau_fine, r.gamma_fine_re, type);
        [~, y_im] = drt_display(r.tau_fine, r.gamma_fine_im, type);
        items = [plot_curve(ax, x, y_re, style.real_part, style), ...
            plot_curve(ax, x, y_im, style.imaginary_part, style)];
        style_legend(ax, items, {'Mean, from {\itZ}\prime', 'Mean, from {\itZ}\dprime'}, style);
        y_limits = [min([y_re; y_im]), max([y_re; y_im])];
        y_limits = y_limits + 0.05*diff(y_limits)*[-1, 1];
    else
        tau = result.fit.tau_fine;
        [x, y, labels] = drt_display(tau, result.fit.gamma_fine, type);
        y_limits = [0, 1.1*max(y)];
        if ~isempty(result.posterior)
            p = result.posterior;
            [~, lower] = drt_display(tau, p.gamma_lower_fine, type);
            [~, upper] = drt_display(tau, p.gamma_upper_fine, type);
            [~, mean_y] = drt_display(tau, p.gamma_mean_fine, type);
            items = [plot_band(ax, x, lower, upper, style.credible_band), ...
                plot_curve(ax, x, mean_y, style.hilbert, style), ...
                plot_curve(ax, x, y, style.model, style, 'LineStyle', '--')];
            style_legend(ax, items, {sprintf('%g%% credible interval', ...
                100*p.interval_probability), 'Posterior mean', 'MAP'}, style);
            y_limits = [0, 1.1*max(upper)];
        elseif ~isempty(result.peaks)
            n = size(result.peaks, 2);
            items = gobjects(1, n);
            for k = 1:n
                q = result.peaks(:, k);
                [~, y_k] = drt_display(tau, q(1)*exp(-(log(tau) - q(2)).^2/(2*q(3)^2)), type);
                colour = style.peaks(mod(k - 1, size(style.peaks, 1)) + 1, :);
                % light fill under each peak, then its outline
                fill(ax, [x; flipud(x)], [y_k; zeros(size(y_k))], colour, ...
                    'FaceAlpha', 0.15, 'EdgeColor', 'none');
                items(k) = plot_curve(ax, x, y_k, colour, style);
                y_limits(2) = max(y_limits(2), 1.1*max(y_k));
            end
            style_legend(ax, [plot_curve(ax, x, y, style.model, style), items], ...
                ['DRT', compose('Peak %d', 1:n)], style);
        else
            plot_curve(ax, x, y, style.model, style);
        end
    end
    xlabel(ax, labels{1});
    ylabel(ax, strrep(labels{2}, '\Omega', unit));
    style_log_axes(ax, drt_x_limits(x), y_limits);
    sel = result.selection;
    if ~isempty(sel) && isempty(result.bht) && (sel.boundary || ...
            (isfield(sel, 'fallback') && sel.fallback))
        if isfield(sel, 'fallback') && sel.fallback
            text = '[automatic selection: CV minimum at the lower end of the search; one-SE choice used]';
        else
            text = '[automatic selection: lambda at search boundary]';
        end
        title(ax, text, 'Interpreter', 'none', ...
            'FontName', style.font_name, 'FontSize', style.title_font_size, ...
            'FontWeight', 'normal', 'Color', style.alert);
    end
end


% The DRT is drawn over its whole fine grid; style_log_axes widens the
% range to whole decades.
function limits = drt_x_limits(x)

    limits = [min(x), max(x)];
end


function plot_scores(ax, s, style)

    scores = [s.s_res_re(:)', s.s_mu_re, s.s_HD_re, s.s_JSD_re; ...
              s.s_res_im(:)', s.s_mu_im, s.s_HD_im, s.s_JSD_im]';
    bars = bar(ax, 1:6, 100*scores, 0.8, 'EdgeColor', 'none');
    set(bars(1), 'FaceColor', style.real_part);
    set(bars(2), 'FaceColor', style.imaginary_part);
    yline(ax, 100, '--', 'Color', style.reference, 'LineWidth', 1);
    style_legend(ax, bars, {'Real', 'Imaginary'}, style, 'Location', 'north', ...
        'Orientation', 'horizontal');
    ylabel(ax, 'Score / %');
    set(ax, 'XTick', 1:6, 'XTickLabel', {'{\its}_{1\sigma}', '{\its}_{2\sigma}', ...
        '{\its}_{3\sigma}', '{\its}_{\mu}', '{\its}_{HD}', '{\its}_{JSD}'}, ...
        'XLim', [0.5, 6.5], 'YLim', [0, 125], 'YTick', 0:25:100);
    apply_axes_style(ax);
    set(ax, 'XGrid', 'off', 'TickLength', [0, 0]);
end


function handle = style_legend(ax, items, names, style, varargin)

    handle = legend(ax, items, tex_label(names), 'Location', 'best', varargin{:});
    set(handle, 'Interpreter', 'tex', 'FontName', style.font_name, ...
        'FontSize', style.legend_font_size, 'Box', 'off', 'Color', 'none', ...
        'ItemTokenSize', [22, 12], 'AutoUpdate', 'off');
end


function handle = plot_measured(ax, x, y, style)

    handle = plot(ax, x, y, style.marker, 'MarkerSize', style.marker_size, ...
        'LineWidth', style.marker_line_width, 'MarkerEdgeColor', style.data_edge, ...
        'MarkerFaceColor', style.data_face);
end


function handle = plot_curve(ax, x, y, colour, style, varargin)

    handle = plot(ax, x, y, '-', 'Color', colour, 'LineWidth', style.line_width, varargin{:});
end


% Opaque band between LOWER and UPPER (replaces the legacy ciplot).
function handle = plot_band(ax, x, lower, upper, colour)

    handle = fill(ax, [x(:); flipud(x(:))], [lower(:); flipud(upper(:))], colour, ...
        'EdgeColor', 'none');
end


% Log x axis over whole decades, labelled 10^n at every decade, or at a
% stride that keeps about ten labels; optional y limits.
function style_log_axes(ax, x_limits, y_limits)

    first = floor(log10(x_limits(1)));
    last = max(ceil(log10(x_limits(2))), first + 1);
    stride = max(1, ceil((last - first)/10));
    last = first + stride*ceil((last - first)/stride);
    exponents = first:stride:last;
    labels = compose('10^{%d}', exponents);
    labels = strrep(labels, '-', char(8722));   % true minus sign
    set(ax, 'XScale', 'log', 'XLim', 10.^[first, last], 'XTick', 10.^exponents, ...
        'XTickLabel', labels, 'XMinorTick', 'on');
    if ~isempty(y_limits)
        set(ax, 'YLim', nondegenerate(y_limits));
    end
    apply_axes_style(ax);
end


% Equal limits get a small span around their value.
function limits = nondegenerate(limits)

    if ~(limits(2) > limits(1))
        span = max(sqrt(eps)*max(1, abs(limits(1))), abs(limits(2) - limits(1)));
        limits = mean(limits) + 0.5*span*[-1, 1];
    end
end


% Nyquist axes: a square plot box with one length scale on both axes
% (data aspect ratio 1), the same tick step, and limits on whole ticks. A
% span below 1e-9 of the largest |Z| (a constant spectrum and its model,
% equal up to round-off) counts as zero.
function style_nyquist_axes(ax, x, y)

    x_range = [min(x), max(x)];
    y_range = [min(y), max(y)];
    span = max(diff(x_range), diff(y_range));
    if ~(span > 1e-9*max(abs(x(:) + 1i*y(:))))
        span = max([0.2*max(abs([x_range, y_range])), 1]);
    end
    padding = 0.04*span;
    % step from {1, 2, 2.5, 5, 10}*10^k, for about 6 intervals
    raw = (span + 2*padding)/6;
    candidates = [1, 2, 2.5, 5, 10]*10^floor(log10(raw));
    step = candidates(find(candidates >= raw, 1));
    x_ticks = [floor((x_range(1) - padding)/step), ceil((x_range(2) + padding)/step)];
    y_ticks = [floor((y_range(1) - padding)/step), ceil((y_range(2) + padding)/step)];
    count = max(diff(x_ticks), diff(y_ticks));
    % centre the abscissa on the data; extend the ordinate upward so that
    % the real axis sits low in the square, as is conventional
    missing = count - diff(x_ticks);
    x_ticks = x_ticks + [-floor(missing/2), ceil(missing/2)];
    y_ticks(2) = y_ticks(1) + count;
    set(ax, 'XLim', x_ticks*step, 'YLim', y_ticks*step, ...
        'XTick', (x_ticks(1):x_ticks(2))*step, 'YTick', (y_ticks(1):y_ticks(2))*step, ...
        'DataAspectRatio', [1, 1, 1], 'PlotBoxAspectRatio', [1, 1, 1]);
    apply_axes_style(ax);
end
