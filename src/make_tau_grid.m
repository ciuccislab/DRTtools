function [tau_grid, description] = make_tau_grid(freq, policy)
%MAKE_TAU_GRID Relaxation-time basis grid from a named policy.
%   [TAU_GRID, DESCRIPTION] = MAKE_TAU_GRID(FREQ, POLICY) returns strictly
%   increasing basis nodes (s) for the measured frequencies FREQ (Hz).
%   TAU_GRID can be passed as the tau_grid option of FIT_DRT.
%
%   POLICY is a mode name (text) or a struct with a text field mode:
%     'reciprocal_frequency'  (default of FIT_DRT and the GUI) tau = 1/f,
%                             the legacy DRTtools grid.
%     'characteristic_time'   tau = 1/(2*pi*f): the -Z'' apex of a Debye
%                             element with time tau lies at f.
%     'custom_range'          log-uniform from tau_min_s to tau_max_s with
%                             about points_per_decade nodes per decade. FREQ
%                             may then be empty. The three fields are real
%                             finite positive scalars, else
%                             DRTtools:InvalidTauGridPolicy names the field.
%                             They may be of any numeric class and are
%                             used as double. points_per_decade must be at
%                             least 1 and the grid may have at most 2000
%                             nodes, else DRTtools:InvalidTauGridPolicy.
%                             An explicit tau_grid vector of FIT_DRT is
%                             not limited.
%   The pyDRTtools names '1/f' (reciprocal_frequency) and '1/(2pi f)' (also
%   with the letter pi; characteristic_time) are accepted too;
%   DESCRIPTION.policy holds the DRTtools name.
%   Optional struct fields:
%     tau_extension       decades by which a 'reciprocal_frequency' or
%                         'characteristic_time' grid is extended, a real
%                         finite scalar (both sides) or [fast, slow], each
%                         >= 0 and at most 5 (default 0, no extension). The
%                         nodes of the grid stay exactly where they are;
%                         round(d*ln(10)/step) nodes are appended at the mean
%                         log spacing step of the grid on each side, so the
%                         mean spacing, and with it the shape factor epsilon
%                         and the basis width, do not change: only the
%                         support does (the tau_extension of pyDRTtools).
%                         Generated grids including any extension may have
%                         at most 2000 nodes. For a densely measured band,
%                         a custom_range can keep all the data while
%                         limiting the size of the basis.
%                         With 'custom_range' a nonzero value is
%                         refused, the range being explicit. Invalid values
%                         raise DRTtools:InvalidTauGridPolicy.
%     rbf_type, coeff_value, shape_control   the basis whose FWHM is
%                         reported (default 'Gaussian', 0.5,
%                         'FWHM Coefficient').
%
%   A basis with nonnegative weights cannot put a peak outside its first and
%   last node, so a relaxation faster than the first node is drawn at it. A
%   custom range wider than the measured window avoids that. DESCRIPTION
%   reports the grid against the characteristic-time window
%   [1/(2*pi*f_max), 1/(2*pi*f_min)]:
%     fast_margin_decades = log10(1/(2*pi*f_max)) - log10(tau_grid(1))
%     slow_margin_decades = log10(tau_grid(end)) - log10(1/(2*pi*f_min))
%   and fwhm_decades, the basis FWHM (COMPUTE_EPSILON). The legacy 1/f grid
%   has margins of -/+log10(2*pi) = -/+0.80 decade, the 1/(2*pi*f) grid 0.
%   The margins, tau_min_s, tau_max_s, N_taus and points_per_decade describe
%   the grid as returned, the extension included. DESCRIPTION also holds
%   tau_extension, [fast, slow] in decades as requested, and
%   extension_nodes, [fast, slow] the number of nodes added ([0, 0] without
%   an extension).

    % Largest tau_extension per side [decades], shared with CHECK_TAU_GRID.
    MAX_TAU_EXTENSION_DECADES = tau_extension_limit();

    if ischar(policy) || isstring(policy)
        policy = struct('mode', char(policy));
    end
    defaults = struct('mode', 'reciprocal_frequency', ...
        'tau_min_s', [], 'tau_max_s', [], 'points_per_decade', [], 'tau_extension', 0, ...
        'rbf_type', 'Gaussian', 'coeff_value', 0.5, 'shape_control', 'FWHM Coefficient');
    policy = check_options(policy, defaults, 'make_tau_grid');
    freq = double(freq(:));
    if ~strcmp(policy.mode, 'custom_range') && ...
            (numel(freq) < 2 || ~isreal(freq) || any(~isfinite(freq) | freq <= 0))
        error('DRTtools:InvalidTauGridPolicy', ...
            'Frequencies must be at least two finite positive values in Hz.');
    end
    [policy.mode, note] = canonical_option('tau_grid', policy.mode);
    if ~(ischar(policy.mode) || (isstring(policy.mode) && isscalar(policy.mode)))
        error('DRTtools:InvalidTauGridPolicy', ['The tau grid policy mode must be ' ...
            'text; got %s.'], value_text(policy.mode));
    end
    policy.mode = char(policy.mode);
    extension = check_number(policy.tau_extension, 'tau_extension', ...
        'DRTtools:InvalidTauGridPolicy', sprintf(['a real finite scalar or ' ...
        '[fast, slow] in decades, each from 0 to %g'], MAX_TAU_EXTENSION_DECADES), ...
        @(v) any(numel(v) == [1, 2]) && all(isfinite(v)) && all(v >= 0) && ...
        all(v <= MAX_TAU_EXTENSION_DECADES));
    extension = reshape(extension, 1, []).*[1, 1];
    if strcmp(policy.mode, 'custom_range') && any(extension > 0)
        error('DRTtools:InvalidTauGridPolicy', ['tau_extension does not apply to ' ...
            'custom_range, whose range is explicit; set tau_min_s and tau_max_s ' ...
            'instead (got tau_extension %s).'], mat2str(extension));
    end

    limit = tau_node_limit();
    if any(strcmp(policy.mode, {'reciprocal_frequency', 'characteristic_time'})) && ...
            numel(freq) > limit
        error('DRTtools:InvalidTauGridPolicy', ['%s would have %d nodes before ' ...
            'extension. At most %d are allowed. Use custom_range to fit all ' ...
            'the data on fewer basis nodes.'], policy.mode, numel(freq), limit);
    end
    switch policy.mode
        case 'reciprocal_frequency'
            tau_grid = sort(1./freq, 'ascend');
        case 'characteristic_time'
            tau_grid = sort(1./((2*pi).*freq), 'ascend');
        case 'custom_range'
            for name = {'tau_min_s', 'tau_max_s', 'points_per_decade'}
                value = policy.(name{1});
                if ~(isnumeric(value) && isreal(value) && isscalar(value) && ...
                        isfinite(value) && value > 0)
                    if isnumeric(value)
                        got = mat2str(value);
                    else
                        got = ['a ' class(value)];
                    end
                    error('DRTtools:InvalidTauGridPolicy', ['custom_range needs ' ...
                        '%s to be a real finite positive scalar; got %s.'], name{1}, got);
                end
                policy.(name{1}) = double(value);
            end
            if policy.points_per_decade < 1
                error('DRTtools:InvalidTauGridPolicy', ['custom_range needs at least ' ...
                    '1 point per decade; got %g.'], policy.points_per_decade);
            end
            if ~(policy.tau_max_s > policy.tau_min_s)
                error('DRTtools:InvalidTauGridPolicy', ['custom_range needs ' ...
                    'tau_min_s < tau_max_s; got %g and %g.'], policy.tau_min_s, policy.tau_max_s);
            end
            decades = log10(policy.tau_max_s) - log10(policy.tau_min_s);
            n_taus = max(2, round(decades*policy.points_per_decade)+1);
            if n_taus > limit
                % checked before logspace allocates the grid
                error('DRTtools:InvalidTauGridPolicy', ['custom_range would have %d ' ...
                    'nodes; at most %d are allowed. Narrow the range or lower the ' ...
                    'points per decade.'], n_taus, limit);
            end
            tau_grid = logspace(log10(policy.tau_min_s), log10(policy.tau_max_s), n_taus).';
            tau_grid([1, end]) = [policy.tau_min_s, policy.tau_max_s];
        otherwise
            error('DRTtools:InvalidTauGridPolicy', ['Unknown tau grid policy "%s". Use ' ...
                'reciprocal_frequency, characteristic_time or custom_range. %s'], ...
                policy.mode, note);
    end

    extension_nodes = [0, 0];
    if any(extension > 0)
        [tau_grid, extension_nodes] = extend_tau_nodes(tau_grid, extension);
    end

    window = [1/((2*pi)*max(freq)), 1/((2*pi)*min(freq))];
    if isempty(freq)
        window = [NaN, NaN];
    end
    [~, fwhm_decades] = compute_epsilon(tau_grid, policy.coeff_value, ...
        policy.rbf_type, policy.shape_control);
    description = struct('policy', policy.mode, 'tau_min_s', tau_grid(1), ...
        'tau_max_s', tau_grid(end), 'N_taus', numel(tau_grid), ...
        'points_per_decade', (numel(tau_grid)-1)/log10(tau_grid(end)/tau_grid(1)), ...
        'measurement_tau_min_s', window(1), 'measurement_tau_max_s', window(2), ...
        'fast_margin_decades', log10(window(1)) - log10(tau_grid(1)), ...
        'slow_margin_decades', log10(tau_grid(end)) - log10(window(2)), ...
        'fwhm_decades', fwhm_decades, 'tau_extension', extension, ...
        'extension_nodes', extension_nodes);
end
