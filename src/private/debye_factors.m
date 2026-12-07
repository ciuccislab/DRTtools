function [re, im] = debye_factors(t)
%DEBYE_FACTORS Real and imaginary parts of a Debye element, without overflow.
%   With t = ln(omega*tau), 1/(1 + i*exp(t)) = RE - i*IM, where
%   RE = 1/(1 + exp(2t)) and IM = exp(t)/(1 + exp(2t)) = 1/(2 cosh t).
%   Both are written in s = exp(-|t|) <= 1, so they stay finite for any t.

    s = exp(-abs(t));
    s2 = s.^2;
    re = 1./(1 + s2);
    positive = t > 0;
    re(positive) = s2(positive).*re(positive);
    im = s./(1 + s2);
end
