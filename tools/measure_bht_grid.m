function rows = measure_bht_grid(cases, noise)
%MEASURE_BHT_GRID FIT_BHT on Boundary-20 spectra, default and extended grid.
%   ROWS = MEASURE_BHT_GRID fits the Boundary-20 cases C01, C03, C06, C09,
%   C10, C12, C17 and C18 (tests/fixtures/boundary20) with FIT_BHT at its
%   default options, on the default grid tau = 1/f and on the same nodes
%   extended as the grid check of FIT_DRT extends them (CHECK_TAU_GRID,
%   default tau_extension: 1.80 decades fast, 1.00 slow on tau = 1/f), with
%   the shape factor of the first fit. It prints and returns one row per case
%   and grid: diagnostics.pinned_side, the scores, R_inf of the real fit
%   (out_dict_real.mu_gamma(1)), R_inf of the Hilbert prediction of Z'
%   (mu_R_inf), L, the time of the fit, and whether the grid check of the
%   first fit (diagnostics.grid_check, 2.1.4) is flagged.
%
%   ROWS = MEASURE_BHT_GRID(CASES, NOISE) sets the case IDs (cellstr) and the
%   standard deviation in ohm of independent Gaussian noise added to Z' and
%   Z'' (default 0, the noise-free fixtures; seed 1000*case number).
%
%   Takes several seconds per BHT fit.

    if nargin < 1 || isempty(cases)
        cases = {'C01', 'C03', 'C06', 'C09', 'C10', 'C12', 'C17', 'C18'};
    end
    if nargin < 2 || isempty(noise)
        noise = 0;
    end
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root, 'src'));
    addpath(fullfile(root, 'tests', 'helpers'));
    state = warning('off', 'all');
    restore = onCleanup(@() warning(state));

    rows = cell(0, 20);
    for c = 1:numel(cases)
        [f, Z] = boundary20_case(cases{c});
        if noise > 0
            stream = RandStream('twister', 'Seed', 1000*str2double(cases{c}(2:end)));
            Z = Z + noise*complex(randn(stream, size(Z)), randn(stream, size(Z)));
        end
        lastwarn('');
        tic;
        first = fit_bht(f, Z);
        t1 = toc;
        [~, id1] = lastwarn;
        check = first.diagnostics.grid_check;
        opts = struct('tau_grid', check.tau_basis, 'shape_control', 'Shape Factor', ...
            'coeff_value', first.epsilon);
        lastwarn('');
        tic;
        second = fit_bht(f, Z, opts);
        t2 = toc;
        [~, id2] = lastwarn;
        fits = {first, 'default', t1, id1; second, 'extended', t2, id2};
        for g = 1:2
            [b, grid, t, id] = fits{g, :};
            s = b.out_scores;
            rows(end+1, :) = {cases{c}, grid, numel(b.tau_basis), ...
                mat2str(b.diagnostics.pinned_side.'), s.s_res_re(1), s.s_res_im(1), ...
                s.s_mu_re, s.s_mu_im, s.s_HD_re, s.s_HD_im, s.s_JSD_re, s.s_JSD_im, ...
                b.out_dict_real.mu_gamma(1), b.mu_R_inf, b.mu_L_0, b.sigma_n_re, ...
                b.sigma_n_im, t, check.flagged, id}; %#ok<AGROW>
        end
    end
    rows = cell2table(rows, 'VariableNames', {'case_id', 'grid', 'N_tau', ...
        'pinned_side', 's_res1_re', 's_res1_im', 's_mu_re', 's_mu_im', 's_HD_re', ...
        's_HD_im', 's_JSD_re', 's_JSD_im', 'R_inf_re', 'R_inf_H', 'L', 'sigma_n_re', ...
        'sigma_n_im', 'seconds', 'check_flagged', 'last_warning'});
    disp(rows);
end
