function check_export_structs(opts, mode, context)
%CHECK_EXPORT_STRUCTS Check that the option structs of an export are complete.
%   CHECK_EXPORT_STRUCTS(OPTS, MODE, CONTEXT) raises
%   DRTtools:InvalidExportOptions, naming the struct and its missing fields,
%   when OPTS.import_info, OPTS.selection, OPTS.posterior or
%   OPTS.peak_report (EXPORT_DRT) is not empty and lacks a field that
%   EXPORT_HEADER or the body of the export reads. Extra
%   fields are allowed. MODE is the export grid ('' for a fitted-EIS file);
%   CONTEXT (e.g. 'export_drt') names the caller.

    require(opts.import_info, 'import_info', ...
        {'source', 'frequency_unit', 'imaginary_convention', 'removed_rows'}, context);
    sel = opts.selection;
    needed = {'rule', 'rho', 'scores', 'folds'};
    if isstruct(sel) && isfield(sel, 'rule_applied')
        needed{end+1} = 'fallback';
    end
    require(sel, 'selection', needed, context);
    needed = {'seed', 'total_draws', 'burn_in', 'interval_probability', 'ess_min'};
    if strcmp(mode, 'fine')
        needed = [needed, {'tau_fine', 'gamma_mean_fine', 'gamma_upper_fine', ...
            'gamma_lower_fine'}];
    elseif strcmp(mode, 'measurement')
        needed = [needed, {'gamma_mean_measurement', 'gamma_upper_measurement', ...
            'gamma_lower_measurement'}];
    end
    require(opts.posterior, 'posterior', needed, context);
    if isfield(opts, 'peak_report')
        require(opts.peak_report, 'peak_report', {'peak_count', 'exitflags'}, context);
    end
end


function require(value, name, fields, context)
% An empty VALUE is absent; otherwise a scalar struct with all FIELDS.
    if isempty(value)
        return
    end
    if ~isstruct(value) || ~isscalar(value)
        error('DRTtools:InvalidExportOptions', '%s: %s must be a scalar struct.', ...
            context, name);
    end
    missing = fields(~isfield(value, fields));
    if ~isempty(missing)
        error('DRTtools:InvalidExportOptions', '%s: %s lacks the field(s) %s.', ...
            context, name, strjoin(missing, ', '));
    end
end
