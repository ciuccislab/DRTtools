function export_fit_eis(filename, result, opts)
%EXPORT_FIT_EIS Write the fitted impedance of a DRT or BHT result to a text file.
%   EXPORT_FIT_EIS(FILENAME, RESULT, OPTS) writes the header of EXPORT_DRT,
%   then one comma-separated row per measured frequency (descending):
%
%     FIT_DRT result: observation_frequency_hz, mu_Z_re_ohm, mu_Z_im_ohm
%       (model impedance), Z_re_res_ohm, Z_im_res_ohm (Z_fit - Z)
%     FIT_BHT result: the scores (one 's_..., values' line each), then
%       observation_frequency_hz, mu_Z_re_ohm, mu_Z_im_ohm (each part's own
%       fit), Z_H_re_ohm, Z_H_im_ohm (each part predicted from the other,
%       with R_inf and i*2*pi*f*L), Z_H_re_band_ohm, Z_H_im_band_ohm (their
%       standard deviations, noise included), Z_H_re_res_ohm, Z_H_im_res_ohm
%       (Z_H - Z)
%
%   The impedance columns are in the unit of the header line
%   impedance_unit (from import_info; ohm without it), also when it is an
%   area-specific unit: the suffix _ohm of the column names stands for that
%   unit. READ_EIS_FILE reads the file back in it, taking the unit from that
%   line, not from the column names.
%
%   OPTS fields (optional): selection and import_info, as in EXPORT_DRT.
%   Numbers are written with %.17g; the file is replaced atomically. The
%   target and the structs are checked as in EXPORT_DRT
%   (DRTtools:ExportFailed, DRTtools:InvalidExportOptions).
%
%   See also EXPORT_DRT, FIT_DRT, FIT_BHT, EIS_SCORE.

    if nargin < 3
        opts = [];
    end
    opts = check_options(opts, struct('selection', [], 'import_info', []), ...
        'export_fit_eis');
    if ~isstruct(result) || ~(isfield(result, 'out_scores') || isfield(result, 'Z_fit'))
        error('DRTtools:InvalidExportResult', 'RESULT must come from fit_drt or fit_bht.');
    end
    opts.drt_type = [];
    opts.posterior = [];
    opts.peaks = [];
    opts.peak_report = [];
    check_export_structs(opts, '', 'export_fit_eis');
    write_atomic(filename, @(fid) write_body(fid, result, opts));
end


function write_body(fid, result, opts)
    export_header(fid, result, '', opts);
    f = result.freq(:);
    if isfield(result, 'out_scores')
        % The score lines of a BHT result, one 's_..., values' line each.
        for name = {'s_res_re', 's_res_im', 's_mu_re', 's_mu_im', 's_HD_re', ...
                's_HD_im', 's_JSD_re', 's_JSD_im'}
            s = result.out_scores.(name{1});
            fprintf(fid, '%s, %s\n', name{1}, strjoin(compose('%.17g', s(:).'), ', '));
        end
        heads = {'observation_frequency_hz', 'mu_Z_re_ohm', 'mu_Z_im_ohm', ...
            'Z_H_re_ohm', 'Z_H_im_ohm', 'Z_H_re_band_ohm', 'Z_H_im_band_ohm', ...
            'Z_H_re_res_ohm', 'Z_H_im_res_ohm'};
        data = [f, result.mu_Z_re(:), result.mu_Z_im(:), result.mu_Z_H_re_agm(:), ...
            result.mu_Z_H_im_agm(:), result.band_re_agm(:), result.band_im_agm(:), ...
            result.res_H_re(:), result.res_H_im(:)];
    else
        heads = {'observation_frequency_hz', 'mu_Z_re_ohm', 'mu_Z_im_ohm', ...
            'Z_re_res_ohm', 'Z_im_res_ohm'};
        data = [f, real(result.Z_fit(:)), imag(result.Z_fit(:)), ...
            real(result.residual(:)), imag(result.residual(:))];
    end
    fprintf(fid, '%s\n', strjoin(heads, ', '));
    fprintf(fid, [repmat('%.17g, ', 1, size(data, 2) - 1), '%.17g\n'], data.');
end
