function kernels = drt_kernels(name)
%DRT_KERNELS Table of the basis functions used to discretize the DRT.
%   KERNELS = DRT_KERNELS() returns a struct array with one entry per
%   supported basis, in GUI order. K = DRT_KERNELS(NAME) returns one entry;
%   NAME may also be the pyDRTtools spelling 'PWL' (Piecewise linear) or
%   'Inverse Quadratic' (Inverse quadratic), and K.name is the DRTtools name.
%   NAME is text; anything else raises DRTtools:UnexpectedRBF.
%   ASSEMBLE_A, ASSEMBLE_PENALTY, COMPUTE_EPSILON and MAP_ARRAY_TO_GAMMA
%   accept the same names for RBF_TYPE.
%
%   Fields of each entry:
%     name        basis name, as used by the rbf_type option
%     phi         handle phi(x) with phi(0) = 1. The basis function centred
%                 at node m is phi(epsilon*(log(tau) - log(tau_m))).
%     fwhm        full width at half maximum of phi at epsilon = 1, so the
%                 width in ln(tau) is fwhm/epsilon (FWHM rule of COMPUTE_EPSILON)
%     tail_bound  |x| beyond which phi is negligible in the forward
%                 quadrature. Inf means an algebraic tail, integrated on the
%                 whole line through x = tan(theta).
%     orders      allowed derivative orders of the L2 penalty
%     ip0, ip1, ip2
%                 closed-form L2 inner products of two copies of phi (ip0)
%                 and of their 1st and 2nd derivatives at epsilon = 1, as
%                 functions of their centre separation b >= 0:
%                 ipk(b) = int phi^(k)(z) phi^(k)(z - b) dz. At epsilon the
%                 inner product in ln(tau) is epsilon^(2k-1)*ipk(epsilon*|du|).
%                 Integrating by parts, ip1 = -ip0'' and ip2 = -ip1'' (for
%                 b > 0 on the cusped C0 Matern).
%                 Empty where the order is undefined, and for PWL.
%
%   The legacy Inverse quadric (1/sqrt(1+x^2)) and Cauchy (1/(1+|x|)) bases
%   are not offered. They decay as 1/|x|, while the real-part Debye factor
%   tends to 1 as log(tau) -> -Inf, so the real-part integral diverges.
%   The cusped C0 Matern basis has no square-integrable 2nd derivative, so
%   it allows orders 0 and 1 only.
%
%   The C4 and C6 Matern inner products carry the 1/9 and 1/225 of their
%   normalized phi (phi(0) = 1). The legacy formulas omitted them, so their
%   penalties were 9 and 225 times too large and lambda was not comparable
%   across kernels.

    persistent table
    if isempty(table)
        table = [ ...
            entry('Gaussian', @(x) exp(-x.^2), 8, 0:2, ...
                @(b) sqrt(pi/2)*exp(-b.^2/2), ...
                @(b) sqrt(pi/2)*(1-b.^2).*exp(-b.^2/2), ...
                @(b) sqrt(pi/2)*(3-6*b.^2+b.^4).*exp(-b.^2/2))
            entry('C0 Matern', @(x) exp(-abs(x)), 45, 0:1, ...
                @(b) (1+b).*exp(-b), ...
                @(b) (1-b).*exp(-b), [])
            entry('C2 Matern', @(x) exp(-abs(x)).*(1+abs(x)), 50, 0:2, ...
                @(b) (15+15*b+6*b.^2+b.^3).*exp(-b)/6, ...
                @(b) (3+3*b-b.^3).*exp(-b)/6, ...
                @(b) (3+3*b-6*b.^2+b.^3).*exp(-b)/6)
            entry('C4 Matern', @(x) (1/3)*exp(-abs(x)).*(3+3*abs(x)+abs(x).^2), 55, 0:2, ...
                @(b) (945+945*b+420*b.^2+105*b.^3+15*b.^4+b.^5).*exp(-b)/270, ...
                @(b) (105+105*b+30*b.^2-5*b.^3-5*b.^4-b.^5).*exp(-b)/270, ...
                @(b) (45+45*b-15*b.^3-5*b.^4+b.^5).*exp(-b)/270)
            entry('C6 Matern', @(x) (1/15)*exp(-abs(x)).*(15+15*abs(x)+6*abs(x).^2+abs(x).^3), 60, 0:2, ...
                @(b) (135135+135135*b+62370*b.^2+17325*b.^3+3150*b.^4+378*b.^5+28*b.^6+b.^7).*exp(-b)/31500, ...
                @(b) (10395+10395*b+3780*b.^2+315*b.^3-210*b.^4-84*b.^5-14*b.^6-b.^7).*exp(-b)/31500, ...
                @(b) (2835+2835*b+630*b.^2-315*b.^3-210*b.^4-42*b.^5+b.^7).*exp(-b)/31500)
            entry('Inverse quadratic', @(x) 1./(1+x.^2), Inf, 0:2, ...
                @(b) 2*pi./(4+b.^2), ...
                @(b) 4*pi*(4-3*b.^2)./(4+b.^2).^3, ...
                @(b) 48*pi*(16-40*b.^2+5*b.^4)./(4+b.^2).^5)
            entry('Piecewise linear', @(x) max(1-abs(x), 0), 1, 0:2, [], [], [])];
        table(2).fwhm = 2*log(2);   % closed form, as in 2.0.10
    end
    kernels = table;
    if nargin == 0
        return
    end
    if ~(ischar(name) || (isstring(name) && isscalar(name)))
        error('DRTtools:UnexpectedRBF', 'rbf_type must be text, a basis name; got %s.', ...
            value_text(name));
    end
    [name, note] = canonical_option('rbf_type', name);
    index = find(strcmp({table.name}, name), 1);
    if isempty(index)
        error('DRTtools:UnexpectedRBF', 'Unknown rbf_type "%s". Supported: %s. %s', ...
            name, strjoin({table.name}, ', '), note);
    end
    kernels = table(index);
end


function k = entry(name, phi, tail_bound, orders, ip0, ip1, ip2)
    k = struct('name', name, 'phi', phi, 'fwhm', 2*fzero(@(x) phi(x)-1/2, 1), ...
        'tail_bound', tail_bound, 'orders', orders, 'ip0', ip0, 'ip1', ip1, 'ip2', ip2);
end
