function [sd, scale] = observation_std(weights, Z, perm)
%OBSERVATION_STD Per-frequency standard deviation of Z' and Z'' in sorted order.
%   [SD, SCALE] = OBSERVATION_STD(WEIGHTS, Z, PERM) interprets the WEIGHTS
%   option of FIT_DRT for Z sorted by descending frequency, Z = Z_in(PERM):
%   [] gives unit std, 'relative' gives |Z|, and a scalar or one std per
%   frequency (in the input order) is used as given. The weights are
%   relative: SD is the given std times SCALE = sqrt(mean(1./std.^2)), so
%   that the weights 1./SD have unit mean square and a constant factor or
%   the unit of Z does not change the fit. SCALE is 1 without weights.
%   Raises DRTtools:InvalidWeights.

    if isempty(weights)
        sd = ones(size(Z));
    elseif (ischar(weights) || isstring(weights)) && strcmp(weights, 'relative')
        sd = abs(Z);
    elseif isnumeric(weights) && isreal(weights) && any(numel(weights) == [1, numel(Z)])
        sd = double(weights(:)).*ones(size(Z));
        sd = sd(perm);
    else
        sd = [];
    end
    if isempty(sd) || any(~isfinite(sd) | sd <= 0)
        error('DRTtools:InvalidWeights', ['weights must be [], ''relative'' or ' ...
            'positive standard deviations, one per frequency.']);
    end
    if all(sd == sd(1))
        % A constant std: exactly the unweighted rows.
        scale = 1/sd(1);
        sd = ones(size(Z));
    else
        scale = sqrt(mean(1./sd.^2));
        sd = sd*scale;
    end
end
