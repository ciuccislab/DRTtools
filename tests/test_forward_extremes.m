function tests = test_forward_extremes
%TEST_FORWARD_EXTREMES Resolve the Debye transition over disparate widths.
    tests = functiontests(localfunctions);
end

function testBroadGaussianAtUnitProduct(tc)
    % At omega*tau = 1 the real part is half the mass by symmetry.
    % The imaginary part converges to -pi/2 as epsilon -> 0.
    for e = 10.^(-2:-1:-6)
        [r, i] = assemble_A(1/(2*pi), 1, e, 'Gaussian');
        ref = -integral(@(x) exp(-(e*x).^2)./cosh(x), 0, 60, ...
            'AbsTol', 1e-13, 'RelTol', 1e-12);
        tc.verifyEqual(r(3), sqrt(pi)/(2*e), 'RelTol', 1e-12);
        tc.verifyEqual(i(3), ref, 'AbsTol', 1e-11);
    end
end

function testInverseQuadraticFarFromCentre(tc)
    % With y = ln(omega*tau), the imaginary response has negligible
    % tails outside [-80,80]. Integrate near y=0 in y, independently
    % of the panels in the basis coordinate used by assemble_A.
    s = [100; 500];
    for e = [0.5 5 50 500]
        [r, i] = assemble_A(exp(s)/(2*pi), 1, e, 'Inverse quadratic');
        for j = 1:numel(s)
            a = s(j);
            phi = @(y) 1./(1 + (e*(y-a)).^2);
            im = -integral(@(y) phi(y)./(2*cosh(y)), -80, 80, ...
                'AbsTol', 1e-20, 'RelTol', 1e-10);
            % The real part is a unit step and a localized odd correction.
            re = atan(1/(e*a))/e + integral(@(y) ...
                (phi(y)-phi(-y))./(1+exp(2*y)), 0, 80, ...
                'AbsTol', 1e-19, 'RelTol', 1e-10);
            tc.verifyEqual(r(j,3), re, 'RelTol', 1e-8);
            tc.verifyEqual(i(j,3), im, 'RelTol', 1e-8);
        end
    end
end

function testSubpanelReuseAndReciprocalScaling(tc)
    for name = {'Gaussian', 'C0 Matern', 'Inverse quadratic'}
        f = exp([-11; 0; 4; 40])/(2*pi);
        t = exp([-3; 2; 8]);
        [r, i] = assemble_A(f, t, 0.001, name{1});
        [a, b] = assemble_A(f, flipud(t), 0.001, name{1});
        tc.verifyEqual(a(:,3:end), fliplr(r(:,3:end)));
        tc.verifyEqual(b(:,3:end), fliplr(i(:,3:end)));
        [a, b] = assemble_A(f*1e3, t/1e3, 0.001, name{1});
        tc.verifyEqual(a, r, 'AbsTol', 1e-10);
        tc.verifyEqual(b, i, 'AbsTol', 1e-11);
    end
end
