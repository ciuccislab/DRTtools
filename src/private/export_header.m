function export_header(fid, result, mode, opts)
%EXPORT_HEADER Write the '# key: value' header of a DRTtools export.
%   EXPORT_HEADER(FID, RESULT, MODE, OPTS) describes the FIT_DRT or FIT_BHT
%   RESULT: software, data source, model, tau grid and, when present, the
%   lambda selection, the Bayesian sampling, the BHT limit status for each
%   part, the BHT scores and the peaks.
%   A FIT_DRT result adds sigma_noise and the weights after the lambda lines:
%   none, relative, scalar <value> or per-frequency (<N> values).
%   After the tau grid lines come the grid-support lines: the
%   margins past the characteristic window, tau_extension (when used),
%   whether the grid was extended (by EXTEND_ON_EDGE_PEAK of the fit or by
%   the selection, SEL.grid_extended) and, if so, the first grid, the reason
%   and whether lambda was reselected on the extended grid, the number of
%   pinned peaks, the extrapolated areas, and the grid-check verdict (not
%   run, failed when its refit failed numerically, not needed when the grid
%   already reaches past the data and nothing
%   was refitted, ok, or flagged with side, R_inf change and residual ratio;
%   lambda_reselected reads 'not applicable (BHT hyperparameters)' for a BHT).
%   The posterior lines end with the sampler, proposal_acceptance_rate (not
%   applicable for HMC), acceptance_rate and capped_transitions.
%   The last line, warnings, lists the DRTtools warnings that the selection,
%   the fit, the posterior and the peak fit (OPTS.peak_report) raised,
%   derived from what they record (export_warnings).
%   MODE is the export grid ('' for a fitted-EIS file); OPTS has the fields
%   of EXPORT_DRT. Every value is written on one line.

    is_bht = isfield(result, 'out_scores');
    put = @(key, value) fprintf(fid, '# %s: %s\n', key, one_line(value));
    put('software_version', result.software_version);
    put('created', result.created);
    info = opts.import_info;
    if ~isempty(info)
        put('source_file', info.source);
        put('frequency_unit', info.frequency_unit);
        put('imaginary_convention', info.imaginary_convention);
        put('removed_rows', info.removed_rows);
        if isfield(info, 'discarded_inductive_rows')
            put('discarded_inductive_rows', info.discarded_inductive_rows);
        end
        % the unit of the exported impedances (READ_EIS_FILE reads it back
        % from this line), and that of the source file
        if isfield(info, 'impedance_unit')
            put('impedance_unit', info.impedance_unit);
        end
        if isfield(info, 'impedance_unit_source') && ~isempty(info.impedance_unit_source)
            put('impedance_unit_source', info.impedance_unit_source);
        end
    end
    if is_bht
        put('data_used', 'Re Data and Im Data, fitted separately (BHT)');
    else
        put('data_used', result.data_used);
    end
    put('inductance', result.inductance);
    put('rbf_type', result.rbf_type);
    put('shape_control', result.shape_control);
    put('coeff_value', result.coeff_value);
    put('epsilon', result.epsilon);
    put('penalty_type', result.penalty_type);
    if is_bht
        put('lambda', 'not applicable (BHT hyperparameters)');
    else
        put('lambda', result.lambda);
    end
    sel = opts.selection;
    if ~isempty(sel)
        put('selection_rule', sel.rule);
        if isfield(sel, 'rule_applied')
            put('selection_rule_applied', sel.rule_applied);
            put('selection_fallback', sel.fallback);
        end
        put('rho', sel.rho);
        put('fold_count', size(sel.scores, 1));
        put('folds', sel.folds);
    end
    if ~is_bht
        put('sigma_noise', result.sigma_noise);
        put('weights', weights_text(result.weights));
    end
    put('tau_grid_policy', result.grid_description.policy);
    put('tau_min_s', min(result.tau_basis));
    put('tau_max_s', max(result.tau_basis));
    put('N_tau', numel(result.tau_basis));
    grid_support_lines(put, result, sel);
    if ~isempty(mode)
        put('export_grid', mode);
        put('drt_type', opts.drt_type);
    end
    post = opts.posterior;
    if ~isempty(post)
        put('seed', post.seed);
        put('total_draws', post.total_draws);
        put('burn_in', post.burn_in);
        put('interval_probability', post.interval_probability);
        put('ess_min', post.ess_min);
        if isfield(post, 'rhat_max')
            put('chains', post.chains);
            put('max_reflections', post.max_reflections);
            put('rhat_max', post.rhat_max);
        end
        sampler_lines(put, post);
    end
    if is_bht
        put('seed', result.seed);
        put('num_mc_samples', result.num_mc_samples);
        put('legacy_prior', result.legacy_prior);
        put('published_noise_assignment', result.published_noise_assignment);
        parts = {'re', result.out_dict_real; 'im', result.out_dict_imag};
        for p = 1:2
            out = parts{p, 2};
            if isfield(out, 'sigma_lambda_limit_status')
                put(['sigma_lambda_limit_status_' parts{p, 1}], out.sigma_lambda_limit_status);
            end
        end
        for name = fieldnames(result.out_scores).'
            put(name{1}, result.out_scores.(name{1}));
        end
    end
    if ~isempty(opts.peaks)
        put('peak_count', size(opts.peaks, 2));
    end
    put('warnings', strjoin(export_warnings(result, sel, opts), ', '));
end


function sampler_lines(put, post)
% The sampler of SAMPLE_DRT_POSTERIOR, after the other posterior keys,
% each when POST has it: proposal_acceptance_rate is NaN for HMC.
    if isfield(post, 'sampler')
        put('sampler', post.sampler);
    end
    if isfield(post, 'proposal_acceptance_rate')
        if isnan(post.proposal_acceptance_rate)
            put('proposal_acceptance_rate', 'not applicable (HMC)');
        else
            put('proposal_acceptance_rate', post.proposal_acceptance_rate);
        end
    end
    if isfield(post, 'acceptance_rate')
        put('acceptance_rate', post.acceptance_rate);
    end
    if isfield(post, 'capped_transitions')
        put('capped_transitions', post.capped_transitions);
    end
end


function grid_support_lines(put, result, sel)
% Margins, extension, pinned peaks, extrapolated areas and the grid check.
    d = result.diagnostics;
    put('fast_margin_decades', d.margins(1));
    put('slow_margin_decades', d.margins(2));
    g = result.grid_description;
    if isfield(g, 'tau_extension') && any(g.tau_extension > 0)
        put('tau_extension', g.tau_extension);
    end
    % the fit's own refit (extend_on_edge_peak), else the selection's grid
    extension = [];
    reselected = false;
    if isfield(result, 'grid_extended') && result.grid_extended
        extension = result.grid_extension;
        reselected = isfield(extension, 'lambda_reselected') && extension.lambda_reselected;
    elseif isstruct(sel) && isfield(sel, 'grid_extended') && sel.grid_extended
        extension = sel.grid_extension;
        reselected = true;
    end
    put('grid_extended', ~isempty(extension));
    if ~isempty(extension)
        first = extension.first_grid;
        put('first_grid_policy', first.policy);
        put('first_grid_tau_min_s', first.tau_min_s);
        put('first_grid_tau_max_s', first.tau_max_s);
        put('first_grid_N_tau', first.N_taus);
        % a grid_extension without a reason field extended on pinned peaks only
        reason = 'pinned_peak';
        if isfield(extension, 'reason')
            reason = extension.reason;
        end
        put('grid_extension_reason', reason);
        if isfield(result, 'out_scores')
            % the BHT has no lambda: its hyperparameters are optimized again
            put('lambda_reselected', 'not applicable (BHT hyperparameters)');
        else
            put('lambda_reselected', reselected);
        end
    end
    if isfield(d, 'pinned')
        put('pinned_peaks', nnz(d.pinned));
    else
        put('pinned_peaks', numel(d.pinned_side));   % FIT_BHT: both parts
    end
    if isfield(d, 'extrapolated_area')
        put('extrapolated_area_fast_ohm', d.extrapolated_area(1));
        put('extrapolated_area_slow_ohm', d.extrapolated_area(2));
    end
    check = [];
    if isfield(d, 'grid_check')
        check = d.grid_check;
    end
    if isempty(check)
        put('grid_check', 'not run');
        return
    end
    if isfield(check, 'failed') && check.failed
        % the refit failed numerically: the grid was not checked
        put('grid_check', 'failed');
    elseif ~check.needed
        % the grid already reaches past the data: no refit, nothing checked
        put('grid_check', 'not needed');
    elseif ~check.flagged
        put('grid_check', 'ok');
    else
        put('grid_check', 'flagged');
        names = {'fast', '', 'slow'};
        put('grid_check_side', strjoin(names(check.sides + 2), ' and '));
        if isfinite(check.delta_R_inf)
            put('grid_check_delta_R_inf_ohm', check.delta_R_inf);
        else
            put('grid_check_delta_R_inf_ohm', 'not fitted');
        end
        put('grid_check_rss_ratio', check.rss_ratio);
    end
    if check.needed && ~(isfield(check, 'failed') && check.failed)
        put('grid_check_peaks_at_new_end', nnz(check.peaks.at_new_end));
    end
end


function ids = export_warnings(result, sel, opts)
% DRTtools warnings raised by the selection SEL, the fit RESULT, the
% posterior OPTS.posterior and the peak fit OPTS.peak_report, from what they
% record: the conditions under which SELECT_LAMBDA_CV, FIT_DRT,
% DRT_DIAGNOSTICS, FIT_BHT, SAMPLE_DRT_POSTERIOR (with HMC_EXACT) and
% FIT_GAUSSIAN_PEAKS raise them, in the order in which they are raised.
% FitNotIdentifiable leaves no trace in the result and is not listed.
    ids = {};
    if isstruct(sel)
        if isfield(sel, 'grid_diagnostics') && ~(isfield(sel, 'grid_extended') && ...
                sel.grid_extended) && lacks_support(sel.grid_diagnostics)
            ids{end + 1} = 'SelectionGridSupport';
        end
        if isfield(sel, 'fallback') && sel.fallback
            ids{end + 1} = 'SelectionFallback';
        elseif isfield(sel, 'boundary') && sel.boundary
            ids{end + 1} = 'SelectionAtGridBoundary';
        end
    end
    d = result.diagnostics;
    if isfield(result, 'out_scores')
        ids = [ids, bht_warnings(result)];
        if ~isempty(d.pinned_side)
            ids{end + 1} = 'GridEdgePeak';
        end
        if isfield(d, 'grid_check') && ~isempty(d.grid_check) && d.grid_check.flagged
            ids{end + 1} = 'GridSupport';
        end
        if isfield(d, 'grid_check') && ~isempty(d.grid_check) && ...
                isfield(d.grid_check, 'failed') && d.grid_check.failed
            ids{end + 1} = 'GridCheckFailed';
        end
    else
        if any(d.pinned)
            ids{end + 1} = 'GridEdgePeak';
        end
        if isfield(d, 'open_tail') && d.open_tail
            ids{end + 1} = 'OpenLowFrequencyTail';
        end
        if isfield(result, 'uncertainty_available') && ~result.uncertainty_available
            ids{end + 1} = 'NoiseScaleUndefined';
        end
        if isfield(d, 'R_inf_tradeoff') && d.R_inf_tradeoff
            ids{end + 1} = 'RinfTradeOff';
        end
        if isfield(d, 'grid_check') && ~isempty(d.grid_check) && d.grid_check.flagged
            ids{end + 1} = 'GridSupport';
        end
        if isfield(d, 'grid_check') && ~isempty(d.grid_check) && ...
                isfield(d.grid_check, 'failed') && d.grid_check.failed
            ids{end + 1} = 'GridCheckFailed';
        end
    end
    post = opts.posterior;
    if ~isempty(post)
        if isfield(post, 'capped_transitions') && post.capped_transitions > 0
            ids{end + 1} = 'HMCReflectionLimit';
        end
        if isfield(post, 'rhat_max') && post.rhat_max > 1.05
            ids{end + 1} = 'HMCNotConverged';
        end
        if post.ess_min*(1 - post.interval_probability)/2 < 10
            ids{end + 1} = 'LowEffectiveTailSupport';
        end
    end
    report = opts.peak_report;
    if ~isempty(report)
        if any(report.exitflags <= 0)
            ids{end + 1} = 'PeakFitNotConverged';
        end
        if numel(report.exitflags) < report.peak_count
            ids{end + 1} = 'NoPositivePeakResidual';
        end
    end
    ids = strcat('DRTtools:', ids);
    if isempty(ids)
        ids = {'none'};
    end
end


function ids = bht_warnings(result)
% The warnings of the two part fits of a FIT_BHT result, as FIT_BHT raises
% them: BHTLimitUndetermined, BHTNotConverged (exitflag <= 0) and
% BHTHyperparameterBoundary (a hyperparameter at the bound of the search,
% sigma_lambda at the limit aside), per part; then BHTInductiveDataWithoutL
% for a fit without L whose highest-frequency points, at least two in a
% row, have Z'' > 0 and the largest above 3 sigma_n of the imaginary fit.
    ids = {};
    for part = {result.out_dict_real, result.out_dict_imag}
        out = part{1};
        if isfield(out, 'sigma_lambda_limit_status') && ...
                strcmp(out.sigma_lambda_limit_status, 'undetermined')
            ids{end + 1} = 'BHTLimitUndetermined'; %#ok<AGROW> two parts
        end
        if out.exitflag <= 0
            ids{end + 1} = 'BHTNotConverged'; %#ok<AGROW> two parts
        end
        if any(out.at_bound(:) & ~(out.sigma_lambda_at_limit & [false; false; true]))
            ids{end + 1} = 'BHTHyperparameterBoundary'; %#ok<AGROW> two parts
        end
    end
    if ~result.inductance
        [~, order] = sort(result.freq, 'descend');
        z = imag(result.Z(order));
        run = find(z <= 0, 1) - 1;
        if isempty(run)
            run = numel(z);
        end
        if run >= 2 && max(z(1:run)) > 3*result.out_dict_imag.theta(1)
            ids{end + 1} = 'BHTInductiveDataWithoutL';
        end
    end
    ids = unique(ids, 'stable');
end


function lacking = lacks_support(d)
% A pinned peak or a flagged grid check, as SELECT_LAMBDA_CV decides.
    lacking = any(d.pinned) || (isfield(d, 'grid_check') && ~isempty(d.grid_check) && ...
        d.grid_check.flagged);
end


function text = one_line(value)
% Numbers with full precision, comma-separated; text with line breaks removed.
    if isempty(value)
        text = 'none';
    elseif isnumeric(value) || islogical(value)
        text = strjoin(compose('%.17g', double(value(:)).'), ', ');
    else
        text = strtrim(regexprep(char(string(value)), '\s*[\r\n]+\s*', ' '));
    end
end


function text = weights_text(weights)
% The weights option of FIT_DRT in words.
    if isempty(weights)
        text = 'none';
    elseif ischar(weights)
        text = weights;
    elseif isscalar(weights)
        text = sprintf('scalar %.17g', weights);
    else
        text = sprintf('per-frequency (%d values)', numel(weights));
    end
end
