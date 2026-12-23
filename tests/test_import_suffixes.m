function tests = test_import_suffixes
%TEST_IMPORT_SUFFIXES SI scales, column order and signs in UTF-8 headings.
    tests = functiontests(localfunctions);
end


function setupOnce(testCase)
    fixture = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
    testCase.TestData.dir = fixture.Folder;
end


function testOhmSuffixKeepsScaleAndColumnOrder(testCase)
    prefixes = {'y', 'z', 'a', 'f', 'p', 'n', 'u', 'm', 'c', '', 'k', 'M', 'G', 'T'};
    factors = [1e-24 1e-21 1e-18 1e-15 1e-12 1e-9 1e-6 1e-3 1e-2 1 1e3 1e6 1e9 1e12];
    orders = [1 2 3; 1 3 2; 3 1 2];
    f = [1000; 100; 10];
    Z = complex([1; 2; 3], [-0.1; -0.2; -0.3]);
    for k = 1:numel(prefixes)
        p = prefixes{k};
        labels = {'freq', ['Zreal_' p 'Ohm'], ['Zimag_' p 'ohms']};
        data = [f, real(Z)/factors(k), imag(Z)/factors(k)];
        for j = 1:size(orders, 1)
            order = orders(j, :);
            header = strjoin(labels(order), ',');
            file = writeSample(testCase, header, data(:, order));
            [fr, Zr, info] = read_eis_file(file);
            verifyEqual(testCase, fr, f, header);
            verifyEqual(testCase, Zr, Z, 'RelTol', 1e-14, header);
            verifyEqual(testCase, info.impedance_unit, char(937), header);
            verifyEqual(testCase, info.impedance_unit_source, ...
                [strrep(p, 'u', char(181)) char(937)], header);
        end
    end
end


function testSymbolAndAreaSuffix(testCase)
    unit = [char(937) ' cm' char(178)];
    header = ['freq,Zreal_n' unit ',Zimag_nOhm*cm^2'];
    file = writeSample(testCase, header, [1 1e9 -2e9]);
    [~, Z, info] = read_eis_file(file);
    verifyEqual(testCase, Z, 1-2i, 'RelTol', 1e-14);
    verifyEqual(testCase, info.impedance_unit, unit);
    verifyEqual(testCase, info.impedance_unit_source, ['n' unit]);
end


function testMicroSignsAndUtf8Bom(testCase)
    header = [char(65279) 'Zimag_' char(181) 'Ohm,freq,Zreal_' char(956) 'Ohm'];
    file = writeSample(testCase, header, [-2e6 1 1e6]);
    [~, Z, info] = read_eis_file(file);
    verifyEqual(testCase, Z, 1-2i, 'RelTol', 1e-14);
    verifyEqual(testCase, info.impedance_unit_source, char([181 937]));
end


function testInvalidAndMismatchedSuffixes(testCase)
    file = writeSample(testCase, 'freq,Zreal_nOhm,Zimag (mOhm)', [1 5 -1]);
    verifyError(testCase, @() read_eis_file(file), 'DRTtools:ImpedanceUnitMismatch');
    file = writeSample(testCase, 'freq,Zreal_xOhm,Zimag_xOhm', [1 5 -1]);
    verifyError(testCase, @() read_eis_file(file), 'DRTtools:UnsupportedImpedanceUnit');
end


function testNegativeTwoPrimeAndDoublePrime(testCase)
    prime = char(8242);
    data = [1 100 10; -2 10 20; 3 1 30];
    for mark = {char(8243), [prime prime]}
        for sign = {'-', char(8722)}
            header = [sign{1} 'Z' mark{1} ',freq,Z' prime];
            file = writeSample(testCase, header, data);
            [f, Z, info] = read_eis_file(file);
            verifyEqual(testCase, f, data(:, 2), header);
            verifyEqual(testCase, Z, complex(data(:, 3), -data(:, 1)), header);
            verifyEqual(testCase, info.imaginary_convention, 'negative_Z_double_prime', header);
            verifyFalse(testCase, info.mostly_positive_imaginary, header);
            opts = struct('imaginary_convention', 'signed_Z_double_prime');
            verifyError(testCase, @() read_eis_file(file, opts), ...
                'DRTtools:ImportConventionConflict', header);
        end
    end
end


function testSignedTwoPrimeRejectsConflictingOption(testCase)
    header = ['freq,Zreal,Z' char(8242) char(8242)];
    file = writeSample(testCase, header, [1 5 -1]);
    opts = struct('imaginary_convention', 'negative_Z_double_prime');
    verifyError(testCase, @() read_eis_file(file, opts), 'DRTtools:ImportConventionConflict');
end


function file = writeSample(testCase, header, data)
    file = [tempname(testCase.TestData.dir) '.csv'];
    fid = fopen(file, 'w');
    cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
    raw = [header newline sprintf('%.17g,%.17g,%.17g\n', data.')];
    fwrite(fid, unicode2native(raw, 'UTF-8'), 'uint8');
end
