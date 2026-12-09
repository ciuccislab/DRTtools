function n = max_gaussian_peak_count(freq)
%MAX_GAUSSIAN_PEAK_COUNT Largest number of Gaussian peaks the data support.
%   N = MAX_GAUSSIAN_PEAK_COUNT(FREQ) is min(10, floor(numel(FREQ)/3)): each
%   peak has three parameters, so at least three measured frequencies are
%   needed per peak.

    n = min(10, floor(numel(freq)/3));
end
