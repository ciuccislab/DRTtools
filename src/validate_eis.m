function [freq, Z, perm] = validate_eis(freq, Z)
%VALIDATE_EIS Check EIS data and sort them by descending frequency.
%   [FREQ, Z, PERM] = VALIDATE_EIS(FREQ, Z) returns FREQ and Z as double column
%   vectors sorted by descending frequency, with FREQ = FREQ_IN(PERM) and
%   Z = Z_IN(PERM). It raises
%     DRTtools:InvalidEISData      for non-numeric or mismatched inputs, NaN or
%                                  Inf values, or frequencies <= 0;
%     DRTtools:DuplicateFrequency  if two points share a frequency, or have
%                                  frequencies within 1e-12 relative. The
%                                  message names the frequency and its rows
%                                  (at most 10: beyond that the first nine,
%                                  the last and the count), or, when all
%                                  points share it, says that the column
%                                  does not hold the frequencies of a
%                                  spectrum;
%     DRTtools:TooFewPoints        if there are fewer than 10 points.
%
%   See also READ_EIS_FILE, DISCARD_INDUCTIVE_ROWS.

    if ~isnumeric(freq) || ~isreal(freq) || ~isvector(freq) || ...
            ~isnumeric(Z) || ~isvector(Z) || numel(freq) ~= numel(Z)
        error('DRTtools:InvalidEISData', ['Frequency and impedance must be ' ...
            'numeric vectors of the same length, with real frequencies.']);
    end
    % double() first: diff of unsigned integers saturates at zero.
    freq = double(freq(:));
    Z = double(Z(:));

    bad = find(~isfinite(freq) | ~isfinite(Z));
    if ~isempty(bad)
        error('DRTtools:InvalidEISData', 'NaN or Inf values at row(s) %s.', ...
            mat2str(bad.'));
    end
    bad = find(freq <= 0);
    if ~isempty(bad)
        error('DRTtools:InvalidEISData', ...
            'Frequencies must be greater than zero; row(s) %s are not.', mat2str(bad.'));
    end

    % A stable sort, so PERM is unique once duplicates are excluded.
    % Frequencies within 1e-12 relative are duplicates too, although doubles
    % tell them apart: COMPUTE_EPSILON needs basis nodes 1/f strictly
    % monotone in ln(tau), and a log spacing that small is round-off of one
    % frequency, not two.
    [freq, perm] = sort(freq, 'descend');
    Z = Z(perm);
    rtol = 1e-12;
    dup = find(-diff(freq) <= rtol*freq(1:end-1), 1);
    if ~isempty(dup)
        rows = sort(perm(abs(freq - freq(dup)) <= rtol*freq(dup))).';
        if numel(rows) == numel(freq)
            error('DRTtools:DuplicateFrequency', ['All %d points have the frequency ' ...
                '%.15g Hz: the frequency column does not hold the frequencies of a ' ...
                'spectrum. Check that the data are a spectrum and that the column read ' ...
                'as the frequency is the frequency.'], numel(rows), freq(dup));
        end
        listed = mat2str(rows);
        if numel(rows) > MAX_LISTED_ROWS
            listed = sprintf('[%s ... %d] (%d rows)', strjoin(compose('%d', ...
                rows(1:MAX_LISTED_ROWS - 1)), ' '), rows(end), numel(rows));
        end
        error('DRTtools:DuplicateFrequency', ...
            'Duplicate frequency %.15g Hz at rows %s.', freq(dup), listed);
    end
    if numel(freq) < 10
        error('DRTtools:TooFewPoints', ...
            'At least 10 EIS points are required; found %d.', numel(freq));
    end
end


function n = MAX_LISTED_ROWS
% Rows named in a DuplicateFrequency message: up to this many are listed in
% full; beyond it the first n - 1, the last and the count (a DRT table read
% as a spectrum can share one frequency over 415 rows).
    n = 10;
end
