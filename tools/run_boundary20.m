function T = run_boundary20(out_file)
%RUN_BOUNDARY20 Run the Boundary-20 spectra through the reviewed workflows.
%   T = RUN_BOUNDARY20 fits the twenty Boundary-20 spectra
%   (tests/fixtures/boundary20, Yuhao's boundary study of DRTtools 2.1.3)
%   with the workflows of that study, scores the target component of each
%   fit with the study's rule (tests/helpers/boundary20_score.m), and writes
%   the table to tests/fixtures/boundary20/native_2.1.4.csv. The columns up
%   to 'penalty' are those of native_2.1.3.csv, computed in the same way
%   (reference script run_b20.m of the review), so the two files can be
%   compared row by row.
%
%   T = RUN_BOUNDARY20(OUT_FILE) writes to OUT_FILE instead; OUT_FILE = ''
%   writes nothing.
%
%   Workflows (column flow):
%     fixed1e-3, fixed1e-5  FIT_DRT at lambda = 1e-3 (the GUI start-up value)
%                           or 1e-5
%     cv_min, cv_1se        SELECT_LAMBDA_CV with rule 'minimum_mean' or
%                           'one_standard_error' and penalty_orders [1 2],
%                           as the GUI calls it, then FIT_DRT with
%                           sel.fit_options
%   Grids (column grid):
%     orig       the default, 'reciprocal_frequency' (tau = 1/f)
%     ext15      the nodes 1/f plus nodes at their mean log spacing, 1.5
%                decades on each side, as an explicit tau_grid
%     char       'characteristic_time' (tau = 1/(2*pi*f))
%     auto_ext   the default grid with extend_on_edge_peak = true in
%                FIT_DRT; under cv_* the lambda chosen on the default grid
%                is reused for the refit (the route of 2.1.3)
%     auto_resel cv_* only: extend_on_edge_peak = true in the fit_opts of
%                SELECT_LAMBDA_CV, so that the grid is extended before the
%                search and lambda is selected on the extended grid (2.1.4)
%
%   Columns added after those of native_2.1.3.csv:
%     grid_check         verdict of diagnostics.grid_check of the final
%                        fit: 'ok', 'flagged' or 'not run'
%     grid_check_side    'fast', 'slow', 'fast and slow' or '' (not flagged)
%     grid_check_ratio   rss_ratio of that check (NaN when not needed)
%     target_peak_label  label (check_tau_grid peak table of the final fit)
%                        of the peak nearest the true target time inside the
%                        target's catchment, '' when no row lies there
%     peaks_at_new_end   rows of that table with at_new_end
%     R_inf_tradeoff     diagnostics.R_inf_tradeoff (DRTtools:RinfTradeOff)
%     grid_reason        grid_extension.reason of the final fit, or of the
%                        selection for auto_resel, '' when not extended
%     lambda_reselected  1 when lambda was selected on the extended grid
%     selection_warning  1 when the selection of a cv_* row on the default
%                        grid would raise DRTtools:SelectionGridSupport
%
%   The scoring rule needs the true parameters of each spectrum; it is a
%   test oracle, not a toolbox feature. All warnings are off during the
%   run. Takes about 10 minutes (8.5 min on the reference machine).

    root = fileparts(fileparts(mfilename('fullpath')));
    folder = fullfile(root, 'tests', 'fixtures', 'boundary20');
    if nargin < 1
        out_file = fullfile(folder, 'native_2.1.4.csv');
    end
    addpath(fullfile(root, 'src'));
    addpath(fullfile(root, 'tests', 'helpers'));
    state = warning('off', 'all');
    restore = onCleanup(@() warning(state));

    ids = compose('C%02d', 1:20);
    flows = {'fixed1e-3', 'fixed1e-5', 'cv_min', 'cv_1se'};
    grids = {'orig', 'ext15', 'char', 'auto_ext', 'auto_resel'};
    rows = cell(0, 32);
    for c = 1:numel(ids)
        [freq, Z, cs] = boundary20_case(ids{c});
        ext15 = boundary20_extended_nodes(freq, 1.5);
        for w = 1:numel(flows)
            cv = startsWith(flows{w}, 'cv');
            for g = 1:numel(grids)
                if strcmp(grids{g}, 'auto_resel') && ~cv
                    continue
                end
                opts = struct();
                switch grids{g}
                    case 'ext15'
                        opts.tau_grid = ext15;
                    case 'char'
                        opts.tau_grid = 'characteristic_time';
                    otherwise
                        opts.tau_grid = 'reciprocal_frequency';
                end
                sel = [];
                if cv
                    rule = 'minimum_mean';
                    if strcmp(flows{w}, 'cv_1se')
                        rule = 'one_standard_error';
                    end
                    sel_fit = opts;
                    if strcmp(grids{g}, 'auto_resel')
                        sel_fit.extend_on_edge_peak = true;
                    end
                    sel = select_lambda_cv(freq, Z, sel_fit, ...
                        struct('rule', rule, 'penalty_orders', [1 2]));
                    opts = sel.fit_options;
                elseif strcmp(flows{w}, 'fixed1e-3')
                    opts.lambda = 1e-3;
                else
                    opts.lambda = 1e-5;
                end
                if strcmp(grids{g}, 'auto_ext')
                    opts.extend_on_edge_peak = true;
                end
                fit = fit_drt(freq, Z, opts);
                rows(end+1, :) = score_row(cs, flows{w}, grids{g}, fit, sel); %#ok<AGROW>
            end
        end
        fprintf('%s done\n', ids{c});
    end
    T = cell2table(rows, 'VariableNames', {'case_id', 'flow', 'grid', 'status', ...
        'time_ratio', 'target_area', 'target_R', 'R_inf', 'rel_residual', 'lambda', ...
        'rho', 'fallback', 'boundary', 'pinned', 'pinned_1pct', 'edge_height_rel', ...
        'edge_prom_rel', 'edge_area_ohm', 'sigma_noise', 'hf_open', 'n_target_maxima', ...
        'grid_extended', 'penalty', 'grid_check', 'grid_check_side', 'grid_check_ratio', ...
        'target_peak_label', 'peaks_at_new_end', 'R_inf_tradeoff', 'grid_reason', ...
        'lambda_reselected', 'selection_warning'});
    if ~isempty(out_file)
        writetable(T, out_file);
        fprintf('Wrote %s\n', out_file);
    end
end

function row = score_row(cs, flow, grid, fit, sel)
% One table row: the columns of native_2.1.3.csv, then the 2.1.4 columns.
    s = boundary20_score(fit, cs);
    d = fit.diagnostics;

    % Edge statistics as in the review's run_b20.m, on the fit's own grid.
    edge = log10([min(fit.tau_basis), max(fit.tau_basis)]);
    [~, fwhm] = compute_epsilon(fit.tau_basis, fit.coeff_value, fit.rbf_type, ...
        fit.shape_control);
    reach = min(2*fwhm, diff(edge)/4);
    pinned_1pct = any(abs(log10(d.peaks(:, 1)) - edge(1)) <= reach);
    gf = fit.gamma_fine(:);
    tf = fit.tau_fine(:);
    [m_any, p_any] = islocalmax(gf);
    near = m_any & abs(log10(tf) - edge(1)) <= reach;
    edge_height = 0;
    edge_prom = 0;
    if any(near)
        edge_height = max(gf(near))/max(gf);
        edge_prom = max(p_any(near))/max(gf);
    end
    fast_zone = log10(tf) <= edge(1) + reach;
    edge_area = trapz(log(tf(fast_zone)), gf(fast_zone));
    y = -imag(fit.Z);
    hf_open = y(1)/max(y);
    relres = norm(fit.Z_fit - fit.Z)/norm(fit.Z);
    rho = NaN;
    fb = false;
    bd = false;
    if ~isempty(sel)
        rho = sel.rho;
        fb = sel.fallback;
        bd = sel.boundary;
    end

    % 2.1.4 diagnostics.
    check = 'not run';
    side = '';
    ratio = NaN;
    label = '';
    at_end = 0;
    gc = d.grid_check;
    if ~isempty(gc)
        check = 'ok';
        ratio = gc.rss_ratio;
        if gc.flagged
            check = 'flagged';
            names = {'fast', 'slow'};
            side = strjoin(names(ismember([-1 1], gc.sides)), ' and ');
        end
        label = target_label(gc.peaks, cs);
        if ~isempty(gc.peaks)
            at_end = nnz(gc.peaks.at_new_end);
        end
    end
    reason = '';
    reselected = false;
    if fit.grid_extended
        reason = fit.grid_extension.reason;
        reselected = fit.grid_extension.lambda_reselected;
    elseif ~isempty(sel) && sel.grid_extended
        reason = sel.grid_extension.reason;
        reselected = true;
    end
    sel_warn = false;
    if ~isempty(sel) && ~sel.grid_extended
        gd = sel.grid_diagnostics;
        sel_warn = any(gd.pinned) || (~isempty(gd.grid_check) && gd.grid_check.flagged);
    end

    row = {cs.id, flow, grid, s.status, s.time_ratio, s.target_area, ...
        cs.R(cs.target), fit.R_inf, relres, fit.lambda, rho, fb, bd, any(d.pinned), ...
        double(pinned_1pct), edge_height, edge_prom, edge_area, fit.sigma_noise, ...
        hf_open, s.n_maxima, double(fit.grid_extended), fit.penalty_type, ...
        check, side, ratio, label, at_end, double(d.R_inf_tradeoff), reason, ...
        double(reselected), double(sel_warn)};
end

function label = target_label(peaks, cs)
% Label of the peak-table row nearest the true target time, inside the
% target's catchment (geometric midpoints to the neighbouring true times).
    label = '';
    if isempty(peaks) || height(peaks) == 0
        return
    end
    T = cs.tau(cs.target);
    others = cs.tau;
    others(cs.target) = [];
    lo = 0;
    hi = Inf;
    if any(others > T)
        hi = sqrt(T*min(others(others > T)));
    end
    if any(others < T)
        lo = sqrt(T*max(others(others < T)));
    end
    tau = peaks.tau_extended;
    tau(isnan(tau)) = peaks.tau_original(isnan(tau));
    in = find(tau > lo & tau < hi);
    if isempty(in)
        return
    end
    [~, k] = min(abs(log(tau(in)/T)));
    label = peaks.label{in(k)};
end
