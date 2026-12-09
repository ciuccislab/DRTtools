function export_drt(filename, result, mode, opts)
%EXPORT_DRT Write a DRT result to a comma-separated text file.
%   EXPORT_DRT(FILENAME, RESULT, MODE, OPTS) writes the DRT of RESULT, a
%   FIT_DRT or FIT_BHT result. MODE selects the rows:
%     'fine'         the display grid RESULT.tau_fine, as plotted (for a
%                    Bayesian export the grid of the bands, POST.tau_fine)
%     'measurement'  tau = 1/(2*pi*f) at the measured frequencies f, with
%                    gamma evaluated exactly from the basis coefficients
%
%   OPTS fields (all optional):
%     drt_type     display type 1-6, see DRT_DISPLAY (default 1)
%     posterior    SAMPLE_DRT_POSTERIOR output: adds posterior mean and band
%                  columns (FIT_DRT results only)
%     peaks        3 x n parameters from FIT_GAUSSIAN_PEAKS: adds a peak table
%                  (with tau_peak and f_peak) and one profile column per peak
%     peak_report  the third output of FIT_GAUSSIAN_PEAKS (fields peak_count
%                  and exitflags), with peaks: its warnings are listed in
%                  the warnings header line
%     selection    SELECT_LAMBDA_CV output that chose lambda (header only)
%     import_info  READ_EIS_FILE info: source, unit, convention, removed rows;
%                  an added field discarded_inductive_rows (the count from
%                  DISCARD_INDUCTIVE_ROWS) is written too
%
%   The file has '# key: value' header lines (data, model, tau grid and its
%   support: margins, tau_extension, grid_extended with the first grid,
%   pinned_peaks, extrapolated areas, the grid_check verdict, and last the
%   DRTtools warnings raised by the fit and the selection), then the lines
%   L_henry and R_inf_ohm (written as L_henry_not_fitted, 0 or R_inf_ohm_not_fitted, 0
%   when not fitted), then tables whose column names carry units. The
%   impedances are in the unit of the result, which the header line
%   impedance_unit records when import_info has that field (ohm, or ohm
%   times an area); the column names say ohm (gamma_ohm, ...) whatever it
%   is, so that they do not change with the unit. Numbers are written with
%   %.17g. The file is written next to FILENAME and then
%   moved over it, so a failed export leaves an existing file intact and no
%   temporary file behind.
%
%   FILENAME must be a nonempty character row or string scalar. A folder or
%   an existing write-protected file as FILENAME is refused with
%   DRTtools:ExportFailed before anything is written. posterior, selection
%   and import_info must have the fields the export reads (extra fields are
%   allowed), otherwise DRTtools:InvalidExportOptions names the struct and
%   the missing fields.
%
%   See also EXPORT_FIT_EIS, DRT_DISPLAY, FIT_DRT, FIT_BHT.

    if nargin < 4
        opts = [];
    end
    opts = check_options(opts, struct('drt_type', 1, 'posterior', [], 'peaks', [], ...
        'peak_report', [], 'selection', [], 'import_info', []), 'export_drt');
    is_bht = isstruct(result) && isfield(result, 'out_scores');
    if ~isstruct(result) || ~(is_bht || isfield(result, 'x')) || ...
            (is_bht && ~(isempty(opts.posterior) && isempty(opts.peaks)))
        error('DRTtools:InvalidExportResult', ['RESULT must come from fit_drt or ' ...
            'fit_bht; posterior and peaks apply to fit_drt results only.']);
    end
    if ~isempty(opts.peak_report) && isempty(opts.peaks)
        error('DRTtools:InvalidExportOptions', ['export_drt: peak_report describes ' ...
            'a peak fit and needs peaks.']);
    end
    if ~any(strcmp(mode, {'fine', 'measurement'}))
        error('DRTtools:InvalidExportMode', 'MODE must be ''fine'' or ''measurement''.');
    end
    t = opts.drt_type;
    if ~isnumeric(t) || ~isscalar(t) || ~any(t == 1:6)
        error('DRTtools:InvalidDRTType', 'The DRT display type must be 1 to 6.');
    end
    p = opts.peaks;
    if ~isempty(p) && (~isnumeric(p) || size(p, 1) ~= 3 || any(~isfinite(p(:))))
        error('DRTtools:InvalidExportResult', 'peaks must be a finite 3 x n matrix.');
    end
    check_export_structs(opts, mode, 'export_drt');
    post = opts.posterior;

    % Rows: tau [s] and f_char = 1/(2*pi*tau) [Hz], exactly f at measurement.
    if strcmp(mode, 'measurement')
        f_char = result.freq(:);
        tau = 1./(2*pi*f_char);
    else
        tau = result.tau_fine(:);
        if ~isempty(post)
            tau = post.tau_fine(:);
        end
        f_char = 1./(2*pi*tau);
    end
    x_names = {'tau_s', 'characteristic_frequency_hz', 'tau_s', ...
        'characteristic_frequency_hz', 'reciprocal_tau_per_s', 'reciprocal_tau_per_s'};
    y_names = {'gamma_ohm', 'gamma_ohm', 'g_tau_ohm_per_s', 'g_frequency_ohm_per_hz', ...
        'gamma_ohm', 'g_reciprocal_tau_ohm_s'};
    x_values = {tau, f_char, tau, f_char, 1./tau, 1./tau};
    x = x_values{t};
    y = y_names{t};
    gamma_at = @(c) map_array_to_gamma(tau, result.tau_basis, c, result.epsilon, ...
        result.rbf_type);
    write_table = @(fid, heads, G) write_columns(fid, [x_names(t), heads], ...
        [x, displayed(tau, G, t)]);

    if is_bht
        values = [0, result.mu_R_inf];
        if result.inductance
            values(1) = result.mu_L_0;
        end
        fitted = [result.inductance, true];
    else
        values = result.x(1:2).';
        fitted = result.active(1:2).';
    end
    labels = {'L_henry', 'R_inf_ohm'};
    labels(~fitted) = strcat(labels(~fitted), '_not_fitted');
    values(~fitted) = 0;

    function write_body(fid)
        export_header(fid, result, mode, opts);
        fprintf(fid, '%s, %.17g \n', labels{1}, values(1), labels{2}, values(2));
        if is_bht
            heads = strcat({'real_mean_', 'imaginary_mean_'}, y);
            if strcmp(y, 'gamma_ohm')
                heads = {'gamma_real_mean_ohm', 'gamma_imaginary_mean_ohm'};
            end
            write_table(fid, heads, [gamma_at(result.gamma_coefficients_re), ...
                gamma_at(result.gamma_coefficients_im)]);
        elseif ~isempty(post)
            if strcmp(mode, 'measurement')
                bands = [post.gamma_mean_measurement(:), post.gamma_upper_measurement(:), ...
                    post.gamma_lower_measurement(:)];
            else
                bands = [post.gamma_mean_fine(:), post.gamma_upper_fine(:), ...
                    post.gamma_lower_fine(:)];
            end
            write_table(fid, strcat({'map_', 'posterior_mean_', 'upper_', 'lower_'}, y), ...
                [gamma_at(result.x(3:end)), bands]);
        elseif isempty(p)
            write_table(fid, {y}, gamma_at(result.x(3:end)));
        end
        if ~isempty(p)
            % Peak k: h_k*exp(-(ln(tau/1 s) - mu_k)^2/(2*sigma_k^2)).
            n = size(p, 2);
            tau_peak = exp(p(2, :)).';
            fprintf(fid, ['function, peak_height_ohm*exp(-1/2*' ...
                '(ln(tau_s/1_s)-mu_ln_tau)^2/sigma_ln_tau^2)\n']);
            fprintf(fid, ['peak_number, peak_height_ohm, mu_ln_tau, sigma_ln_tau, ' ...
                'tau_peak_s, characteristic_frequency_peak_hz\n']);
            fprintf(fid, '%d, %.17g, %.17g, %.17g, %.17g, %.17g\n', ...
                [(1:n).', p.', tau_peak, 1./(2*pi*tau_peak)].');
            fprintf(fid, '# peak_profiles\n');
            profiles = p(1, :).*exp(-(log(tau) - p(2, :)).^2./(2*p(3, :).^2));
            write_table(fid, [{['map_' y]}, compose(['peak_' y '_%d'], 1:n)], ...
                [gamma_at(result.x(3:end)), profiles]);
        end
    end

    write_atomic(filename, @write_body);
end


function Y = displayed(tau, G, type)
% Display-type densities of the gamma columns G, with the DRT_DISPLAY Jacobians.
    [~, Y] = drt_display(tau, G, type);
end


function write_columns(fid, heads, data)
    fprintf(fid, '%s\n', strjoin(heads, ', '));
    fprintf(fid, [repmat('%.17g, ', 1, size(data, 2) - 1), '%.17g\n'], data.');
end
