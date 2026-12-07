function [freq, Z, n_removed] = discard_inductive_rows(freq, Z)
%DISCARD_INDUCTIVE_ROWS Remove the inductive high-frequency end of a spectrum.
%   [FREQ, Z, N_REMOVED] = DISCARD_INDUCTIVE_ROWS(FREQ, Z) sorts the data by
%   descending frequency (VALIDATE_EIS) and removes the N_REMOVED points of the
%   contiguous run, starting at the highest frequency, where Z'' > 0. The run
%   ends at the first point with Z'' <= 0; inductive loops or noisy Z'' > 0
%   points at lower frequencies are kept. Raises DRTtools:TooFewPoints if fewer
%   than 10 points would remain.
%
%   See also VALIDATE_EIS, READ_EIS_FILE.

    [freq, Z] = validate_eis(freq, Z);
    n_removed = find(imag(Z) <= 0, 1) - 1;
    if isempty(n_removed)
        n_removed = numel(Z);
    end
    if numel(Z) - n_removed < 10
        error('DRTtools:TooFewPoints', ['Discarding the %d inductive ' ...
            'high-frequency points would leave %d; at least 10 are required.'], ...
            n_removed, numel(Z) - n_removed);
    end
    freq = freq(n_removed+1:end);
    Z = Z(n_removed+1:end);
end
