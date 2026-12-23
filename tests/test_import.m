function tests = test_import
%TEST_IMPORT Tests for read_eis_file, validate_eis and discard_inductive_rows.
    tests = functiontests(localfunctions);
end


function setupOnce(testCase)
    testCase.TestData.root = fileparts(fileparts(mfilename('fullpath')));
    fixture = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
    testCase.TestData.dir = fixture.Folder;
end


%% Text formats

function testDecimalCommas(testCase)
    raw = sprintf('frequency real imaginary\n1000,0 10,5 -0,25\n100,0 11,75 -1,5\n10,0 12,0 -2,25\n');
    verifyThreeRows(testCase, '.txt', raw);
end


function testDecimalCommasWithSemicolonDelimiter(testCase)
    raw = sprintf('frequency;real;imaginary\n1,0e3;1,05e1;-2,5e-1\n1,0e2;1,175e1;-1,5e0\n1,0e1;1,2e1;-2,25e0\n');
    verifyThreeRows(testCase, '.CSV', raw, 1e-12);
end


function testDecimalCommasWithTabDelimiter(testCase)
    raw = sprintf('metadata: decimal comma and tab separated\n1000,0\t10,5\t-0,25\n100,0\t11,75\t-1,5\n10,0\t12,0\t-2,25\n');
    verifyThreeRows(testCase, '.txt', raw);
end


function testCommaSpaceDelimitedTextFile(testCase)
    raw = sprintf('1000.0, 10.5, -0.25\n100.0, 11.75, -1.5\n10.0, 12.0, -2.25\n');
    verifyThreeRows(testCase, '.txt', raw);
end


function testUnicodeMinusInNumericRows(testCase)
    minus = char(8722);
    raw = sprintf('1000,10,%s2\n100,11,-3\n10,12,-4e%s1\n', minus, minus);
    expected = complex([10; 11; 12], [-2; -3; -0.4]);
    [f, Z] = read_eis_file(writeUtf8(testCase, raw));
    verifyEqual(testCase, f, [1000; 100; 10]);
    verifyEqual(testCase, Z, expected);

    % The first row must not replace the column header and lose its scale.
    header = 'freq,Zreal (mOhm),Zimag (mOhm)';
    [f, Z, info] = read_eis_file(writeUtf8(testCase, [header newline raw]));
    verifyEqual(testCase, f, [1000; 100; 10]);
    verifyEqual(testCase, Z, expected*1e-3, 'AbsTol', 1e-16);
    verifyEqual(testCase, info.impedance_unit_source, ['m' char(937)]);

    raw = sprintf('%s1;1;0\n100,0;%s2,5;-3,5\n10,0;4,5;%s5,5\n', minus, minus, minus);
    [f, Z, info] = read_eis_file(writeUtf8(testCase, raw));
    verifyEqual(testCase, f, [100; 10]);
    verifyEqual(testCase, Z, complex([-2.5; 4.5], [-3.5; -5.5]));
    verifyEqual(testCase, info.removed_rows, 1);
end


function testArbitraryHeadersCommentsAndBlankLines(testCase)
    raw = sprintf(['Frequency (Hz)    Z real    Z imaginary\n' ...
        'instrument metadata that is not numeric\n\n100 1.5 -0.5\n%% note\n\n' ...
        '; note\n10 2.5 -1.5\n// note\n1 3.5 -2.5\n# trailing note\n']);
    [freq, Z, info] = readText(testCase, '.txt', raw);
    verifyEqual(testCase, freq, [100; 10; 1]);
    verifyEqual(testCase, Z, complex([1.5; 2.5; 3.5], [-0.5; -1.5; -2.5]));
    verifyEqual(testCase, info.frequency_unit, 'Hz');
    verifyEmpty(testCase, info.removed_rows);
end


function testRejectsGarbageLineInsideData(testCase)
    raw = sprintf('metadata before data\n100 1.5 -0.5\nthis garbage line appears inside the data\n10 2.5 -1.5\n');
    filename = writeFile(testCase, '.txt', raw);
    verifyError(testCase, @() read_eis_file(filename), 'DRTtools:MalformedTextInput');
    try
        read_eis_file(filename);
    catch err
        verifySubstring(testCase, err.message, 'Line 3');
    end
end


function testRejectsMixedFormatsAndTruncatedRow(testCase)
    mixed = writeFile(testCase, '.txt', sprintf('100 1.5 -0.5\n10 2,5 -1,5\n'));
    truncated = writeFile(testCase, '.txt', sprintf('100,1,-1\n10,2,-2\n1\n'));
    verifyError(testCase, @() read_eis_file(mixed), 'DRTtools:MalformedTextInput');
    verifyError(testCase, @() read_eis_file(truncated), 'DRTtools:MalformedTextInput');
end


function testTrailingDelimiterIsAccepted(testCase)
    rows = sampleRows(testCase);
    verifyReadsSample(testCase, rows + ",", [], 'trailing comma');
    verifyReadsSample(testCase, replace(rows, ",", ";") + ";", [], 'trailing semicolon');
end


function testRowsOfDelimitersAreSkipped(testCase)
    rows = sampleRows(testCase);
    verifyReadsSample(testCase, [rows; ",,"; ",,"], [], 'empty rows after the data');
    verifyReadsSample(testCase, [rows(1:10); ", ,"; rows(11:end)], [], 'empty row inside the data');
end


function testHeaderLinesMayStartWithDigits(testCase)
    rows = sampleRows(testCase);
    verifyReadsSample(testCase, ["2026-11-19 10:23 EIS run 3"; "freq/Hz, Zre, Zim"; rows], ...
        [], 'date line before the header');
    verifyReadsSample(testCase, ["10 mV amplitude"; rows], [], 'title');
    verifyReadsSample(testCase, ["19.11.2026"; rows], [], 'date');
    verifyReadsSample(testCase, ["3-electrode cell, 25 C"; "freq,Zre,Zim"; rows], [], 'cell');
end


function testPlaceholderRowsAreDropped(testCase)
    rows = sampleRows(testCase);
    verifyReadsSample(testCase, ["NaN,NaN,NaN"; rows], 1, 'row NaN,NaN,NaN first');
    verifyReadsSample(testCase, [rows; "0,NaN,NaN"], 22, 'row 0,NaN,NaN last');
end


function testNaNImpedanceAtFiniteFrequencyIsRejected(testCase)
    rows = sampleRows(testCase);
    filename = writeFile(testCase, '.csv', char(strjoin([rows(1:5); "1,NaN,-1"; rows(6:end)], newline)));
    verifyError(testCase, @() read_eis_file(filename), 'DRTtools:InvalidImpedanceColumns');
end


function testUnequalColumnCountsAreRejected(testCase)
    % decimal commas with ", " between the columns: split at the commas, the
    % rows have different numbers of columns
    rows = sampleRows(testCase);
    filename = writeFile(testCase, '.csv', char(strjoin( ...
        replace(replace(replace(rows, ",", "#"), ".", ","), "#", ", "), newline)));
    verifyError(testCase, @() read_eis_file(filename), 'DRTtools:MalformedTextInput');
    filename = writeFile(testCase, '.csv', sprintf('100,1,-1\n10,2,-2,7\n1,3,-3\n'));
    try
        read_eis_file(filename);
        verifyFail(testCase, 'unequal column counts were read');
    catch err
        verifyEqual(testCase, err.identifier, 'DRTtools:MalformedTextInput');
        verifySubstring(testCase, err.message, 'Line 2 has 4 columns');
        verifySubstring(testCase, err.message, 'has 3');
    end
end


function testNegativeFrequencyIsDroppedWithProvenance(testCase)
    [freq, Z, info] = readText(testCase, '.csv', sprintf('100,1,-1\n10,2,-2\n-1,3,-3\n1,4,-4\n0,5,-5\n'));
    verifyEqual(testCase, freq, [100; 10; 1]);
    verifyEqual(testCase, Z, complex([1; 2; 4], -[1; 2; 4]));
    verifyEqual(testCase, info.removed_rows, [3; 5]);
end


function testAscendingFrequencyFileImportsThenReorders(testCase)
    raw = sprintf('%d %d %d\n', [1:10; 11:20; -(1:10)]);
    [freq, Z] = readText(testCase, '.txt', raw);
    [sortedFreq, sortedZ, perm] = validate_eis(freq, Z);
    verifyEqual(testCase, sortedFreq, (10:-1:1).');
    verifyEqual(testCase, sortedZ, flipud(Z));
    verifyEqual(testCase, perm, (10:-1:1).');
end


%% Units and sign convention

function testHertzAndRadiansPerSecondProduceSameCanonicalSpectrum(testCase)
    f = [1000; 100; 10];
    w = 2*pi*f;
    hz = sprintf('frequency_hz, Z_real, signed_Z_double_prime\n1000, 5, -1\n100, 6, -2\n10, 7, 0.5\n');
    rad = sprintf('angular_frequency_rad/s, Z_real, signed_Z_double_prime\n%.17g, 5, -1\n%.17g, 6, -2\n%.17g, 7, 0.5\n', w);
    [fHz, ZHz, infoHz] = readText(testCase, '.csv', hz);
    [fRad, ZRad, infoRad] = readText(testCase, '.csv', rad);
    verifyEqual(testCase, fHz, f);
    verifyEqual(testCase, fRad, f, 'RelTol', 8*eps);
    verifyEqual(testCase, ZHz, complex([5; 6; 7], [-1; -2; 0.5]));
    verifyEqual(testCase, ZRad, ZHz);
    verifyEqual(testCase, {infoHz.frequency_unit, infoRad.frequency_unit}, {'Hz', 'rad/s'});

    % a headerless file follows the explicit option
    bare = writeFile(testCase, '.txt', sprintf('%.17g 5 -1\n%.17g 6 -2\n%.17g 7 0.5\n', w));
    fOpt = read_eis_file(bare, struct('input_frequency_unit', 'rad/s'));
    verifyEqual(testCase, fOpt, f, 'RelTol', 8*eps);
end


function testBothImaginaryColumnConventionsProduceSignedZDoublePrime(testCase)
    [fS, ZS, infoS] = readText(testCase, '.txt', sprintf('frequency (Hz) Z_real signed_Z_double_prime\n100 5 -1\n10 6 2\n1 7 -3\n'));
    [fN, ZN, infoN] = readText(testCase, '.txt', sprintf('frequency (Hz) Z_real -Z''''\n100 5 1\n10 6 -2\n1 7 3\n'));
    verifyEqual(testCase, fN, fS);
    verifyEqual(testCase, ZS, complex([5; 6; 7], [-1; 2; -3]));
    verifyEqual(testCase, ZN, ZS);
    verifyEqual(testCase, infoS.imaginary_convention, 'signed_Z_double_prime');
    verifyEqual(testCase, infoN.imaginary_convention, 'negative_Z_double_prime');

    bare = writeFile(testCase, '.txt', sprintf('100 5 1\n10 6 -2\n1 7 3\n'));
    [~, ZOpt] = read_eis_file(bare, struct('imaginary_convention', 'negative_Z_double_prime'));
    verifyEqual(testCase, ZOpt, ZS);
end


function testMostlyPositiveImaginaryColumnWarns(testCase)
    % a file without a header that stores -Z'' is read as Z'' of the wrong
    % sign: the import goes through, with a warning and the info field
    folder = fullfile(testCase.TestData.root, 'import file samples');
    [f, Z] = read_eis_file(fullfile(folder, 'csv files', 'quickstart_two_rc.csv'));
    file = fullfile(testCase.TestData.dir, 'negative_no_header.csv');
    writematrix([f, real(Z), -imag(Z)], file);
    [~, Z_read, info] = verifyWarning(testCase, @() read_eis_file(file), ...
        'DRTtools:PositiveImaginaryColumn');
    verifyEqual(testCase, Z_read, conj(Z), 'AbsTol', 1e-12);
    verifyTrue(testCase, info.mostly_positive_imaginary);
    lastwarn('');
    evalc('read_eis_file(file);');
    verifyEqual(testCase, lastwarn, ['Most imaginary values are positive; DRTtools ' ...
        'expects Z'''' with capacitive arcs negative. If the file stores -Z'''', read it ' ...
        'with imaginary_convention = ''negative_Z_double_prime''.']);

    [~, Z_read, info] = verifyWarningFree(testCase, @() read_eis_file(file, ...
        struct('imaginary_convention', 'negative_Z_double_prime')));
    verifyEqual(testCase, Z_read, Z, 'AbsTol', 1e-12);
    verifyFalse(testCase, info.mostly_positive_imaginary);

    % half positive is not most; zeros do not count
    half = writeFile(testCase, '.txt', sprintf('100 5 1\n10 6 -2\n1 7 0\n'));
    [~, ~, info] = verifyWarningFree(testCase, @() read_eis_file(half));
    verifyFalse(testCase, info.mostly_positive_imaginary);
end


function testNoBundledSampleHasAMostlyPositiveImaginaryColumn(testCase)
    folder = fullfile(testCase.TestData.root, 'import file samples');
    samples = [dir(fullfile(folder, '**', '*.txt')); dir(fullfile(folder, '**', '*.csv')); ...
        dir(fullfile(folder, '**', '*.mat'))];
    verifyNotEmpty(testCase, samples);
    for k = 1:numel(samples)
        file = fullfile(samples(k).folder, samples(k).name);
        [~, ~, info] = verifyWarningFree(testCase, @() read_eis_file(file), samples(k).name);
        verifyFalse(testCase, info.mostly_positive_imaginary, samples(k).name);
    end
end


function testConflictingConventionsAreRejected(testCase)
    both = writeFile(testCase, '.txt', sprintf('frequency_hz signed_Z_double_prime negative_Z_double_prime\n100 5 -1\n10 6 -2\n1 7 -3\n'));
    verifyError(testCase, @() read_eis_file(both), 'DRTtools:ImportConventionConflict');
    hz = writeFile(testCase, '.txt', sprintf('frequency (Hz) Z_real Z''''\n100 5 -1\n10 6 -2\n1 7 -3\n'));
    verifyError(testCase, @() read_eis_file(hz, struct('input_frequency_unit', 'rad/s')), ...
        'DRTtools:ImportConventionConflict');
    verifyError(testCase, @() read_eis_file(hz, struct('imaginary_convention', ...
        'negative_Z_double_prime')), 'DRTtools:ImportConventionConflict');
    verifyError(testCase, @() read_eis_file(hz, struct('der_used', 1)), 'DRTtools:UnknownOption');
end


function testFrequencyUnitComesFromTheFrequencyColumn(testCase)
    % only the frequency column names the unit; Omega on Z' and Z'' is ohm
    f = [10000; 100; 1];
    body = sprintf('%.17g, 5, -1\n', f);
    hertz = {'f, Z''/Omega, Z''''/Omega', 'Frequency, Z'' (\Omega cm^2), Z'''' (\Omega cm^2)', ...
        'f/Hz, Z''/Omega, Z''''/Omega', 'f / Hz, Zre, Zim', 'Frequency (Hz), Zre, Zim', ...
        'freq_Hz, Zre, Zim', 'frequency [hertz], Zre, Zim', 'f, Z'' / kOmega, Z'''' / kOmega', ...
        ['f, Z'' (' char(937) '), Z'''' (' char(937) ')']};
    radians = {'omega, Zre, Zim', 'omega / rad s^-1, Zre, Zim', ...
        'angular frequency (rad/s), Zre, Zim', [char(969) ', Zre, Zim']};
    for k = 1:numel(hertz)
        [freq, ~, info] = read_eis_file(writeUtf8(testCase, [hertz{k} newline body]));
        verifyEqual(testCase, info.frequency_unit, 'Hz', hertz{k});
        verifyEqual(testCase, freq, f, hertz{k});
    end
    for k = 1:numel(radians)
        [freq, ~, info] = read_eis_file(writeUtf8(testCase, [radians{k} newline body]));
        verifyEqual(testCase, info.frequency_unit, 'rad/s', radians{k});
        verifyEqual(testCase, freq, f/(2*pi), 'RelTol', 8*eps, radians{k});
    end
end


function testUnknownFrequencyUnitIsRefused(testCase)
    body = sprintf('10000, 5, -1\n100, 6, -2\n1, 7, -3\n');
    cases = {'freq (kHz), Zre, Zim', 'Column 1 "freq (kHz)"', '"kHz"'
        'freq / mHz, Zre, Zim', 'Column 1 "freq / mHz"', '"mHz"'
        'f / MHz, Zre, Zim', 'Column 1 "f / MHz"', '"MHz"'
        'f (1/s), Zre, Zim', 'Column 1 "f (1/s)"', '"1/s"'
        'freq_GHz, Zre, Zim', 'Column 1 "freq_GHz"', '"GHz"'
        'Zre, Zim, freq (kHz)', 'Column 3 "freq (kHz)"', '"kHz"'};
    for k = 1:size(cases, 1)
        file = writeFile(testCase, '.csv', [cases{k, 1} newline body]);
        verifyError(testCase, @() read_eis_file(file), 'DRTtools:UnsupportedFrequencyUnit', cases{k, 1});
        try
            read_eis_file(file);
        catch err
            verifySubstring(testCase, err.message, cases{k, 2}, cases{k, 1});
            verifySubstring(testCase, err.message, cases{k, 3}, cases{k, 1});
            verifySubstring(testCase, err.message, 'Hz or rad/s', cases{k, 1});
        end
    end
    % an explicit unit does not make an unknown one acceptable
    khz = writeFile(testCase, '.csv', ['freq (kHz), Zre, Zim' newline body]);
    verifyError(testCase, @() read_eis_file(khz, struct('input_frequency_unit', 'Hz')), ...
        'DRTtools:UnsupportedFrequencyUnit');
    hz = writeFile(testCase, '.csv', ['f / Hz, Zre, Zim' newline body]);
    verifyError(testCase, @() read_eis_file(hz, struct('input_frequency_unit', 'rad/s')), ...
        'DRTtools:ImportConventionConflict');
end


function testCommentLinesNameTheFrequencyUnit(testCase)
    body = sprintf('10000, 5, -1\n100, 6, -2\n1, 7, -3\n');
    [~, ~, info] = readText(testCase, '.csv', ['# frequency unit: rad/s' newline 'f, Zre, Zim' newline body]);
    verifyEqual(testCase, info.frequency_unit, 'rad/s');
    [freq, ~, info] = readText(testCase, '.csv', ['# cell: Omega-3 test' newline 'f, Zre, Zim' newline body]);
    verifyEqual(testCase, info.frequency_unit, 'Hz');
    verifyEqual(testCase, freq, [10000; 100; 1]);
end


function testSinglePrimeNamesTheRealPart(testCase)
    body = sprintf('100 5 1\n10 6 -2\n1 7 3\n');
    % header, convention, whether the header names it (else the default)
    cases = {
        'freq_Hz, Z'', -Z''''',          'negative_Z_double_prime', true
        'freq_Hz, Z'', Z''''',           'signed_Z_double_prime',   true
        'f / Hz; Z'' / ohm; -Z" / ohm',  'negative_Z_double_prime', true
        'Frequency, Re(Z), -Im(Z)',      'negative_Z_double_prime', true
        'freq, Z_real, Z_imag',          'signed_Z_double_prime',   false};
    for k = 1:size(cases, 1)
        file = writeFile(testCase, '.csv', [cases{k, 1} newline body]);
        [f, Z, info] = read_eis_file(file);
        verifyEqual(testCase, info.imaginary_convention, cases{k, 2}, cases{k, 1});
        verifyEqual(testCase, f, [100; 10; 1], cases{k, 1});
        s = 1 - 2*strcmp(cases{k, 2}, 'negative_Z_double_prime');
        verifyEqual(testCase, Z, complex([5; 6; 7], s*[1; -2; 3]), cases{k, 1});
        [~, ZOpt] = read_eis_file(file, struct('imaginary_convention', cases{k, 2}));
        verifyEqual(testCase, ZOpt, Z, cases{k, 1});
        if cases{k, 3}
            other = setdiff({'signed_Z_double_prime', 'negative_Z_double_prime'}, cases(k, 2));
            verifyError(testCase, @() read_eis_file(file, struct('imaginary_convention', ...
                other{1})), 'DRTtools:ImportConventionConflict', cases{k, 1});
        end
    end

    % "Z'" with "-Z''" reads like "Z_real" with "-Z''"
    [fP, ZP] = readText(testCase, '.csv', ['freq_Hz, Z'', -Z''''' newline body]);
    [fR, ZR] = readText(testCase, '.csv', ['freq_Hz, Z_real, -Z''''' newline body]);
    verifyEqual(testCase, fP, fR);
    verifyEqual(testCase, ZP, ZR);

    % the double prime character U+2033, saved as UTF-8
    file = [tempname(testCase.TestData.dir), '.csv'];
    fid = fopen(file, 'w');
    fwrite(fid, unicode2native(['freq, Z'', -Z' char(8243) newline body], 'UTF-8'), 'uint8');
    fclose(fid);
    [~, ~, info] = read_eis_file(file);
    verifyEqual(testCase, info.imaginary_convention, 'negative_Z_double_prime');

    % -Z' with one prime names no convention, so the default applies; as a
    % column name it is a second Z' column, which is ambiguous
    file = writeFile(testCase, '.csv', ['freq, Z_real, -Z''' newline body]);
    verifyError(testCase, @() read_eis_file(file), 'DRTtools:AmbiguousColumns');
    file = writeFile(testCase, '.csv', ['# third column: -Z''' newline ...
        'freq, Z_real, X' newline body]);
    [~, ~, info] = read_eis_file(file);
    verifyEqual(testCase, info.imaginary_convention, 'signed_Z_double_prime');
    [~, ZOpt] = read_eis_file(file, struct('imaginary_convention', 'negative_Z_double_prime'));
    verifyEqual(testCase, ZOpt, complex([5; 6; 7], -[1; -2; 3]));

    conflict = writeFile(testCase, '.csv', ['# -Z'''' convention' newline ...
        'freq, Z'', Z''''' newline body]);
    verifyError(testCase, @() read_eis_file(conflict), 'DRTtools:ImportConventionConflict');
end


function testMinusSignBeforeImaginaryColumnName(testCase)
    body = sprintf('100 5 1\n10 6 -2\n1 7 3\n');
    % header, convention read with 'auto'
    cases = {
        'freq, Z_real, -Z_imag',        'negative_Z_double_prime'
        'freq, Zre, -Zim',              'negative_Z_double_prime'
        'freq, Z_re, -Z_im',            'negative_Z_double_prime'
        'freq, Zre, - Zim',             'negative_Z_double_prime'
        'freq, real, -imag',            'negative_Z_double_prime'
        'freq, Z_real, minus_Z_imag',   'negative_Z_double_prime'
        'freq, Zreal, -Zimag',          'negative_Z_double_prime'
        'freq, Re Z, -Im Z',            'negative_Z_double_prime'
        'freq, Zreal, -Im(Z)',          'negative_Z_double_prime'
        'freq, Z'', -Z''''',            'negative_Z_double_prime'
        'freq, Z'', Z''''',             'signed_Z_double_prime'
        'freq, Z_real, Z_imag',         'signed_Z_double_prime'
        'freq, Zre, Zim',               'signed_Z_double_prime'
        'freq, real, imag',             'signed_Z_double_prime'
        'freq, Z-real, Z-imag',         'signed_Z_double_prime'
        'freq, |Z|, phase',             'signed_Z_double_prime'
        'frequency, Z_image, -phase',   'signed_Z_double_prime'};
    for k = 1:size(cases, 1)
        [f, Z, info] = readText(testCase, '.csv', [cases{k, 1} newline body]);
        verifyEqual(testCase, info.imaginary_convention, cases{k, 2}, cases{k, 1});
        verifyEqual(testCase, f, [100; 10; 1], cases{k, 1});
        s = 1 - 2*strcmp(cases{k, 2}, 'negative_Z_double_prime');
        verifyEqual(testCase, Z, complex([5; 6; 7], s*[1; -2; 3]), cases{k, 1});
    end

    % a minus sign in the header contradicts an explicit signed Z''
    for header = {'freq, Z_real, -Z_imag', 'freq, Zre, -Zim'}
        file = writeFile(testCase, '.csv', [header{1} newline body]);
        verifyError(testCase, @() read_eis_file(file, struct('imaginary_convention', ...
            'signed_Z_double_prime')), 'DRTtools:ImportConventionConflict', header{1});
    end

    % Zim without a minus sign names no convention, so an explicit one applies
    file = writeFile(testCase, '.csv', ['freq, Zre, Zim' newline body]);
    [~, Z, info] = read_eis_file(file, struct('imaginary_convention', 'negative_Z_double_prime'));
    verifyEqual(testCase, info.imaginary_convention, 'negative_Z_double_prime');
    verifyEqual(testCase, Z, complex([5; 6; 7], -[1; -2; 3]));
end


%% Columns found by name

function testColumnsAreReadByName(testCase)
    % the columns are found by their names: Z' and Z'' in either order,
    % |Z| and the phase beside them, a pandas index before the frequency
    [f, Z] = read_eis_file(fullfile(testCase.TestData.root, 'import file samples', ...
        'csv files', 'quickstart_two_rc.csv'));
    cases = {
        'freq,imag,real',           [f, imag(Z), real(Z)],                          [1 3 2]
        'freq,Zmod,Phase,Zre,Zim',  [f, abs(Z), angle(Z)*180/pi, real(Z), imag(Z)], [1 4 5]
        ',Freq,Real,Imag',          [(0:numel(f) - 1).', f, real(Z), imag(Z)],      [2 3 4]};
    for k = 1:size(cases, 1)
        M = cases{k, 2};
        raw = [cases{k, 1} newline sprintf([repmat('%.17g,', 1, size(M, 2) - 1) '%.17g\n'], M.')];
        [fr, Zr, info] = readText(testCase, '.csv', raw);
        verifyEqual(testCase, numel(fr), 21, cases{k, 1});
        verifyEqual(testCase, [fr(1), real(Zr(1)), imag(Zr(1))], ...
            [10000, 5.001266, -0.159781], 'AbsTol', 5e-7, cases{k, 1});
        verifyEqual(testCase, [fr, Zr], [f, Z], cases{k, 1});
        verifyEqual(testCase, info.columns, cases{k, 3}, cases{k, 1});
    end
end


function testNamedColumnsInAnyOrderWithSign(testCase)
    f = [100; 10; 1];
    Z = complex([5; 6; 7], [-1; 2; -3]);
    names = {'freq', 'Z''', '-Z'''''};
    M = [f, real(Z), -imag(Z)];
    orders = perms(1:3);
    for k = 1:size(orders, 1)
        p = orders(k, :);
        raw = [strjoin(names(p), ', ') newline sprintf('%g, %g, %g\n', M(:, p).')];
        [fr, Zr, info] = readText(testCase, '.csv', raw);
        verifyEqual(testCase, fr, f, mat2str(p));
        verifyEqual(testCase, Zr, Z, mat2str(p));
        verifyEqual(testCase, info.imaginary_convention, 'negative_Z_double_prime', mat2str(p));
        [~, columns] = sort(p);
        verifyEqual(testCase, info.columns, columns, mat2str(p));
    end
end


function testPartlyNamedColumnsReadTheFirstThree(testCase)
    body = sprintf('100, 5, -1, 9\n10, 6, -2, 9\n1, 7, -3, 9\n');
    [f, Z, info] = readText(testCase, '.csv', ['f, R, X, Y' newline body]);
    verifyEqual(testCase, f, [100; 10; 1]);
    verifyEqual(testCase, Z, complex([5; 6; 7], [-1; -2; -3]));
    verifyEqual(testCase, info.columns, [1 2 3]);

    % a recognised name that contradicts the first three columns
    for header = {'Zre, freq, X, Y', 'freq, Zim, X, Y', 'freq, Zre, Z_real, Zim'}
        file = writeFile(testCase, '.csv', [header{1} newline body]);
        verifyError(testCase, @() read_eis_file(file), 'DRTtools:AmbiguousColumns', header{1});
    end
    try
        read_eis_file(writeFile(testCase, '.csv', ['Zre, freq, X' newline body]));
    catch err
        verifySubstring(testCase, err.message, 'column 1 "Zre" (Z'')');
        verifySubstring(testCase, err.message, 'column 2 "freq" (frequency)');
    end
end


function testSamplesAndExportReadTheFirstThreeColumns(testCase)
    % every bundled text sample and a fitted-EIS export read their first
    % three columns
    folder = fullfile(testCase.TestData.root, 'import file samples');
    files = [dir(fullfile(folder, '**', '*.txt')); dir(fullfile(folder, '**', '*.csv'))];
    for k = 1:numel(files)
        file = fullfile(files(k).folder, files(k).name);
        [f, Z, info] = read_eis_file(file);
        lines = strtrim(readlines(file));
        lines = lines(~cellfun(@isempty, regexp(lines, '^[0-9.+-]', 'once')));
        M = str2double(split(regexprep(lines, '\s*[\s,]\s*', ' '), ' '));
        verifyEqual(testCase, [f, real(Z), imag(Z)], M(:, 1:3), files(k).name);
        verifyEqual(testCase, info.columns, [1 2 3], files(k).name);
    end

    [freq, Z] = make_zarc_data(5);
    fit = fit_drt(freq, Z);
    file = [tempname(testCase.TestData.dir), '.csv'];
    export_fit_eis(file, fit);
    [f_out, Z_out, info] = read_eis_file(file);
    verifyEqual(testCase, f_out, fit.freq(:));
    verifyEqual(testCase, Z_out, fit.Z_fit(:));
    verifyEqual(testCase, info.columns, [1 2 3]);
end


%% MAT files

function testMatFixtureRowAndColumnVectors(testCase)
    freq = logspace(3, -1, 12);
    Z_prime = 5 + (1:12);
    Z_double_prime = -(1:12)/10;
    rowFile = fullfile(testCase.TestData.dir, 'rows.mat');
    save(rowFile, 'freq', 'Z_prime', 'Z_double_prime');
    [fRow, ZRow] = read_eis_file(rowFile);
    % column vectors, with -Z'' stored and declared
    freq = freq.';
    Z_prime = Z_prime.';
    Z_double_prime = -Z_double_prime.';
    frequency_unit = 'Hz';
    imaginary_convention = 'negative_Z_double_prime';
    colFile = fullfile(testCase.TestData.dir, 'cols.mat');
    save(colFile, 'freq', 'Z_prime', 'Z_double_prime', 'frequency_unit', 'imaginary_convention');
    [fCol, ZCol, info] = read_eis_file(colFile);

    verifyEqual(testCase, fRow, freq);
    verifyEqual(testCase, ZRow, complex(Z_prime, -Z_double_prime));
    verifyEqual(testCase, fCol, fRow);
    verifyEqual(testCase, ZCol, ZRow);
    verifyEqual(testCase, info.imaginary_convention, 'negative_Z_double_prime');
end


function testMissingMatFields(testCase)
    freq = (10:-1:1).';
    filename = fullfile(testCase.TestData.dir, 'missing.mat');
    save(filename, 'freq');
    verifyError(testCase, @() read_eis_file(filename), 'DRTtools:MissingMatFields');
end


function testMatVectorsOfAnyClassAreReadExactly(testCase)
    % each vector is converted to double before they are joined, so one
    % class does not act on the others: an int32 freq does not round Z to
    % whole ohms, a uint32 freq does not clip the negative Z'' to 0, a
    % single vector does not round the other two to single
    f = [10000 5000 2000 1000 500 200 100 50 20 10 5 2 1].';
    Zs = 0.005 + 0.020./(1 + 1i*2*pi*f*0.002);
    filename = fullfile(testCase.TestData.dir, 'classes.mat');
    classes = {'int32', 'uint32', 'uint8', 'single'};
    for k = 1:numel(classes)
        freq = cast(f, classes{k});
        if strcmp(classes{k}, 'uint8')
            freq = freq(f <= 255);
        end
        Z_prime = real(Zs(1:numel(freq)));
        Z_double_prime = imag(Zs(1:numel(freq)));
        save(filename, 'freq', 'Z_prime', 'Z_double_prime');
        [fRead, ZRead] = read_eis_file(filename);
        verifyEqual(testCase, fRead, double(freq), ['freq of class ' classes{k}]);
        verifyEqual(testCase, ZRead, complex(Z_prime, Z_double_prime), ...
            ['freq of class ' classes{k}]);
    end

    freq = logspace(4, 0, 13).';
    Z_prime = single(real(Zs));
    Z_double_prime = imag(Zs);
    save(filename, 'freq', 'Z_prime', 'Z_double_prime');
    [fRead, ZRead] = read_eis_file(filename);
    verifyEqual(testCase, fRead, freq);
    verifyEqual(testCase, ZRead, complex(double(Z_prime), Z_double_prime));
end


function testTextFileNamedMatIsMalformed(testCase)
    filename = fullfile(testCase.TestData.dir, 'text.mat');
    writelines(["freq,Zre,Zim"; "1,2,3"], filename);
    verifyError(testCase, @() read_eis_file(filename), 'DRTtools:MalformedMatFile');
end


%% Distributed samples

function testSamplesMatchReferenceImport(testCase)
    % read_eis_file + validate_eis output matches the goldens
    golden = load(fullfile(testCase.TestData.root, 'tests', 'golden', 'datasets.mat'));
    samples = {'lib', fullfile('text files', 'LIB_data.txt'); ...
        'quickstart', fullfile('synthetic', 'quickstart_two_rc.csv')};
    for k = 1:size(samples, 1)
        file = fullfile(testCase.TestData.root, 'import file samples', samples{k, 2});
        [freq, Z, info] = read_eis_file(file);
        [freq, Z] = validate_eis(freq, Z);
        ref = golden.(samples{k, 1});
        verifyEqual(testCase, freq, ref.freq(:), samples{k, 1});
        verifyEqual(testCase, real(Z), ref.Z_re(:), samples{k, 1});
        verifyEqual(testCase, imag(Z), ref.Z_im(:), samples{k, 1});
        verifyEqual(testCase, {info.frequency_unit, info.imaginary_convention}, ...
            {'Hz', 'signed_Z_double_prime'});
    end
    verifyEqual(testCase, numel(golden.lib.freq), 107);
end

function testEverySampleImportsAndFits(testCase)
    % the shipped samples (SAMPLE_DATA.md): file, rows, f_max, f_min
    samples = { ...
        fullfile('synthetic', 'quickstart_two_rc.csv'), 21, 1e4, 0.1; ...
        fullfile('text files', 'LIB_data.txt'), 107, 999.040405, 0.00500083202; ...
        fullfile('text files', 'LIB_data_2.txt'), 100, 999.040405, 0.0100057628; ...
        fullfile('text files', 'zarc_data.txt'), 81, 1e6, 0.01; ...
        fullfile('text files', 'negami_data.txt'), 81, 1e6, 0.01; ...
        fullfile('csv files', 'data_LIB.csv'), 107, 999.040405, 0.005000832; ...
        fullfile('csv files', 'data_ZARC.csv'), 81, 1e6, 0.01; ...
        fullfile('mat files', 'LIB_data.mat'), 107, 999.040405, 0.00500083202};
    % the format copies of each spectrum (tools/make_sample_formats)
    copies = { ...
        'quickstart_two_rc', {'text', 'csv', 'mat'}; 'LIB_data', {'csv'}; ...
        'LIB_data_2', {'csv', 'mat'}; 'zarc_data', {'csv', 'mat'}; ...
        'negami_data', {'csv', 'mat'}; 'data_LIB', {'text', 'mat'}; ...
        'data_ZARC', {'text', 'mat'}};
    source = {'quickstart_two_rc', 1; 'LIB_data', 2; 'LIB_data_2', 3; 'zarc_data', 4; ...
        'negami_data', 5; 'data_LIB', 6; 'data_ZARC', 7};
    ext = struct('text', '.txt', 'csv', '.csv', 'mat', '.mat');
    for k = 1:size(copies, 1)
        row = samples(source{strcmp(source(:, 1), copies{k, 1}), 2}, :);
        for format = copies{k, 2}
            row{1} = fullfile([format{1} ' files'], [copies{k, 1} ext.(format{1})]);
            samples(end + 1, :) = row; %#ok<AGROW>
        end
    end
    folder = fullfile(testCase.TestData.root, 'import file samples');
    shipped = [dir(fullfile(folder, '**', '*.txt')); dir(fullfile(folder, '**', '*.csv')); ...
        dir(fullfile(folder, '**', '*.mat'))];
    shipped = erase(fullfile({shipped.folder}, {shipped.name}), [folder filesep]);
    verifyEqual(testCase, sort(shipped(:)), sort(samples(:, 1)));
    testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({ ...
        'DRTtools:GridEdgePeak', 'DRTtools:OpenLowFrequencyTail', 'DRTtools:NoiseScaleUndefined'}));
    for k = 1:size(samples, 1)
        [freq, Z, info] = read_eis_file(fullfile(folder, samples{k, 1}));
        [freq, Z] = validate_eis(freq, Z);
        verifyEmpty(testCase, info.removed_rows, samples{k, 1});
        verifyEqual(testCase, [numel(freq), freq(1), freq(end)], [samples{k, 2:4}], ...
            'RelTol', 1e-9, samples{k, 1});
        fit = fit_drt(freq, Z);
        verifyLessThan(testCase, norm(fit.residual)/norm(Z), 0.05, samples{k, 1});
    end
end

function testEverySampleInEveryFormat(testCase)
    % each spectrum ships as .txt, .csv and .mat (tools/make_sample_formats),
    % and the three copies read back identically to the original file
    folder = fullfile(testCase.TestData.root, 'import file samples');
    originals = {fullfile('synthetic', 'quickstart_two_rc.csv'); ...
        fullfile('text files', 'LIB_data.txt'); fullfile('text files', 'LIB_data_2.txt'); ...
        fullfile('text files', 'zarc_data.txt'); fullfile('text files', 'negami_data.txt'); ...
        fullfile('csv files', 'data_LIB.csv'); fullfile('csv files', 'data_ZARC.csv')};
    formats = {'text files', '.txt'; 'csv files', '.csv'; 'mat files', '.mat'};
    for k = 1:numel(originals)
        [freq, Z] = read_eis_file(fullfile(folder, originals{k}));
        [~, name] = fileparts(originals{k});
        for t = 1:size(formats, 1)
            copy = fullfile(formats{t, 1}, [name formats{t, 2}]);
            [f_copy, Z_copy] = read_eis_file(fullfile(folder, copy));
            verifyEqual(testCase, [f_copy, Z_copy], [freq, Z], copy);
        end
    end
end


function testSourceFileIsNotModified(testCase)
    % the file is only read: a .txt file with ", " is not rewritten
    raw = sprintf('# comment\n1000.0, 10.5, -0.25\n100.0, 11.75, -1.5\n10.0, 12.0, -2.25\n');
    filename = writeFile(testCase, '.txt', raw);
    before = dir(filename);
    bytesBefore = readBytes(filename);
    pause(1.1);
    read_eis_file(filename);
    after = dir(filename);
    verifyEqual(testCase, readBytes(filename), bytesBefore);
    verifyEqual(testCase, after.datenum, before.datenum);
    verifyEqual(testCase, after.bytes, before.bytes);
end


%% Impedance units

function testMismatchedImpedanceUnitsAreRefused(testCase)
    % File B: Z' in milliohm, Z'' in ohm. Read as one unit it would give
    % 15000 - 10i at 1.59 Hz (R_inf 5195 instead of 5); it is refused.
    fixtures = fullfile(testCase.TestData.root, 'tests', 'fixtures');
    verifyError(testCase, @() read_eis_file(fullfile(fixtures, 'B_RC_mOhm_Ohm.csv')), ...
        'DRTtools:ImpedanceUnitMismatch');
    message = caught(@() read_eis_file(fullfile(fixtures, 'B_RC_mOhm_Ohm.csv'))).message;
    verifySubstring(testCase, message, ['m' char(937)]);
    verifySubstring(testCase, message, 'Zimag (Ohm)');
    [~, Z, info] = read_eis_file(fullfile(fixtures, 'A_RC_Ohm_Ohm.csv'));
    verifyEqual(testCase, info.impedance_unit, char(937));
    verifyEqual(testCase, Z(1), complex(5.0000005066059057, -0.0031830987812090723));
    rows = sprintf('1000,10.5,-0.25\n100,11.75,-1.5\n10,12,-2.25\n');
    for header = {'f / Hz, Z'' / kOhm, Z'''' / Ohm', 'freq,Zreal [Ohm cm^2],Zimag [Ohm]', ...
            'freq;Z_re_ohm;Z_im_mohm'}
        raw = [header{1} newline rows];
        if contains(header{1}, ';')
            raw = strrep(raw, ',', ';');
        end
        filename = writeFile(testCase, '.csv', raw);
        verifyError(testCase, @() read_eis_file(filename), ...
            'DRTtools:ImpedanceUnitMismatch', header{1});
    end
end


function testPrefixedImpedanceUnitIsConverted(testCase)
    % As pyDRTtools: a prefixed unit is converted to ohm (an area is kept),
    % INFO.impedance_unit is the unit of the values and
    % INFO.impedance_unit_source that of the file.
    rows = sprintf('1000,10.5,-0.25\n100,11.75,-1.5\n10,12,-2.25\n');
    raw = [10.5 - 0.25i; 11.75 - 1.5i; 12 - 2.25i];
    ohm = char(937);
    sq = char(178);
    cases = {
        'freq,Zreal (mOhm),Zimag (mOhm)', ohm, ['m' ohm], 1e-3
        'f / Hz,Z'' / Ohm,-Z'''' / Ohm', ohm, ohm, 1
        'freq,Z'' (\Omega cm^2),Z'''' (\Omega cm^2)', [ohm ' cm' sq], [ohm ' cm' sq], 1
        'freq,Zreal [Ohm*cm2],Zimag [ohm cm^2]', [ohm ' cm' sq], [ohm ' cm' sq], 1
        'freq,Zreal (mOhm cm2),Zimag (mOhm cm2)', [ohm ' cm' sq], ['m' ohm ' cm' sq], 1e-3
        'freq,Zreal (uOhm),Zimag (uOhm)', ohm, [char(181) ohm], 1e-6
        'freq,Zreal (MOhm),Zimag (MOhm)', ohm, ['M' ohm], 1e6
        'freq,Zreal (KOhm),Zimag (kOhm)', ohm, ['k' ohm], 1e3
        'freq,z_re_ohm,z_im_ohms', ohm, ohm, 1
        'freq,z_re_mohm,z_im_mOhm', ohm, ['m' ohm], 1e-3
        'freq,Zreal (Ohm),Zimag', ohm, ohm, 1
        'freq,Re(Z),Im(Z)', ohm, '', 1
        'freq,Zreal,Zimag', ohm, '', 1};
    for k = 1:size(cases, 1)
        label = cases{k, 1};
        [~, Z, info] = readText(testCase, '.csv', [label newline rows]);
        sign = 1 - 2*contains(label, '-Z');   % -Z'' flips the imaginary part
        verifyEqual(testCase, info.impedance_unit, cases{k, 2}, label);
        verifyEqual(testCase, info.impedance_unit_source, cases{k, 3}, label);
        verifyEqual(testCase, Z, cases{k, 4}*complex(real(raw), sign*imag(raw)), ...
            'RelTol', 1e-15, label);
    end
    % a file without column names, and a MAT file, name no unit
    [~, ~, info] = readText(testCase, '.csv', rows);
    verifyEqual(testCase, {info.impedance_unit, info.impedance_unit_source}, {ohm, ''});
    [~, ~, info] = read_eis_file(fullfile(testCase.TestData.root, 'import file samples', ...
        'mat files', 'zarc_data.mat'));
    verifyEqual(testCase, {info.impedance_unit, info.impedance_unit_source}, {ohm, ''});
end


function testUnitThatIsNotOfImpedanceIsRefused(testCase)
    rows = sprintf('1000,10.5,-0.25\n100,11.75,-1.5\n10,12,-2.25\n');
    for header = {'freq,Zreal (Ohm),Zimag (V)', 'freq,Zreal (milliohm),Zimag (milliohm)', ...
            'freq,Z'' [a.u.],Z'''' [a.u.]'}
        filename = writeFile(testCase, '.csv', [header{1} newline rows]);
        verifyError(testCase, @() read_eis_file(filename), ...
            'DRTtools:UnsupportedImpedanceUnit', header{1});
    end
    % columns whose names are not recognized carry no unit check (first
    % three columns), as in pyDRTtools
    [~, Z, info] = readText(testCase, '.csv', ['A (Hz),B (V),C (V)' newline rows]);
    verifyEqual(testCase, Z(1), complex(10.5, -0.25));
    verifyEqual(testCase, info.impedance_unit_source, '');
end


function testMilliohmCopyGivesTheSameDrt(testCase)
    % The mOhm/mOhm control: file A written in milliohm is converted on
    % reading and gives A's spectrum and DRT.
    fixtures = fullfile(testCase.TestData.root, 'tests', 'fixtures');
    [f, Z] = read_eis_file(fullfile(fixtures, 'A_RC_Ohm_Ohm.csv'));
    raw = sprintf('freq / Hz,Zreal (mOhm),Zimag (mOhm)\n');
    raw = [raw sprintf('%.17g,%.17g,%.17g\n', [f, 1000*real(Z), 1000*imag(Z)].')];
    [f_m, Z_m, info] = readText(testCase, '.csv', raw);
    verifyEqual(testCase, {info.impedance_unit, info.impedance_unit_source}, ...
        {char(937), ['m' char(937)]});
    verifyEqual(testCase, Z_m, Z, 'RelTol', 1e-14);
    ohms = fit_drt(f, Z);
    milliohms = fit_drt(f_m, Z_m);
    verifyEqual(testCase, milliohms.gamma_fine, ohms.gamma_fine, ...
        'RelTol', 1e-9, 'AbsTol', 1e-9*max(ohms.gamma_fine));
end


function testMismatchMessageGivesTheConversionFactor(testCase)
    % The message gives the factor between the two units, says which
    % column to multiply, and does not offer to remove the units from the
    % header, which would leave Z' of file B 1000 times too large.
    fixtures = fullfile(testCase.TestData.root, 'tests', 'fixtures');
    ohm = char(937);
    message = caught(@() read_eis_file(fullfile(fixtures, 'B_RC_mOhm_Ohm.csv'))).message;
    verifyEqual(testCase, message, sprintf(['Column 2 "Zreal (mOhm)" (Z'') is in m%s ' ...
        'but column 3 "Zimag (Ohm)" (Z'''') is in %s. Both parts of a spectrum must be ' ...
        'in one unit; DRTtools converts a prefixed unit to ohm (or ohm times an area), ' ...
        'but not two different units. Convert the values of one column to the unit of ' ...
        'the other: 1 m%s = 0.001 %s, so multiply the values of column 2 by 0.001 and ' ...
        'label it %s, or multiply the values of column 3 by 1000 and label it m%s. ' ...
        'Deleting the units alone leaves the values unconverted.'], ohm, ohm, ohm, ohm, ...
        ohm, ohm));
    verifyFalse(testCase, contains(message, 'remove', 'IgnoreCase', true));
    % following the message gives the spectrum of file A
    [f, Z] = read_eis_file(fullfile(fixtures, 'A_RC_Ohm_Ohm.csv'));
    raw = readlines(fullfile(fixtures, 'B_RC_mOhm_Ohm.csv'));
    data = str2double(split(raw(2:end-(raw(end) == "")), ','));
    converted = sprintf('freq / Hz,Zreal (Ohm),Zimag (Ohm)\n%s', ...
        sprintf('%.17g,%.17g,%.17g\n', [data(:, 1), 0.001*data(:, 2), data(:, 3)].'));
    [f_c, Z_c] = readText(testCase, '.csv', converted);
    verifyEqual(testCase, [f_c, Z_c], [f, Z], 'RelTol', 1e-15);
    % other prefixes, and units of which one has an area
    rows = sprintf('1000,10.5,-0.25\n100,11.75,-1.5\n10,12,-2.25\n');
    cases = {'freq,Zreal (kOhm),Zimag (mOhm)', ...
        sprintf('1 k%s = 1000000 m%s, so multiply the values of column 2 by 1000000 and label it m%s, or multiply the values of column 3 by 1e-06 and label it k%s', ohm, ohm, ohm, ohm); ...
        'freq,Zreal (Ohm cm^2),Zimag (mOhm cm^2)', ...
        sprintf('1 %s cm%s = 1000 m%s cm%s', ohm, char(178), ohm, char(178)); ...
        'freq,Zreal (Ohm m^2),Zimag (Ohm cm^2)', ...
        sprintf('1 %s m%s = 10000 %s cm%s', ohm, char(178), ohm, char(178)); ...
        'freq,Zreal (mOhm cm^2),Zimag (Ohm mm^2)', ...
        sprintf('1 m%s cm%s = 0.1 %s mm%s', ohm, char(178), ohm, char(178)); ...
        'freq,Zreal (Ohm cm^2),Zimag (Ohm)', ...
        sprintf(['%s cm%s and %s are not the same quantity (an area-specific impedance ' ...
        'is the impedance times the electrode area), so no factor converts one into ' ...
        'the other'], ohm, char(178), ohm)};
    for k = 1:size(cases, 1)
        filename = writeFile(testCase, '.csv', [cases{k, 1} newline rows]);
        err = caught(@() read_eis_file(filename));
        verifyEqual(testCase, err.identifier, 'DRTtools:ImpedanceUnitMismatch', cases{k, 1});
        verifySubstring(testCase, err.message, cases{k, 2}, cases{k, 1});
        verifySubstring(testCase, err.message, 'Deleting the units alone leaves the values unconverted.');
    end
end


function testUnsupportedUnitMessageOffersNoRemoval(testCase)
    % "milliohm" is not a unit DRTtools reads; deleting it would read the
    % values as ohm, 1000 times too large. The message says so and does not
    % offer it.
    rows = sprintf('1000,10.5,-0.25\n100,11.75,-1.5\n10,12,-2.25\n');
    filename = writeFile(testCase, '.csv', ['freq,Zreal (milliohm),Zimag (milliohm)' newline rows]);
    err = caught(@() read_eis_file(filename));
    verifyEqual(testCase, err.identifier, 'DRTtools:UnsupportedImpedanceUnit');
    verifyEqual(testCase, err.message, ['Column 2 "Zreal (milliohm)" (Z'') gives the unit ' ...
        '"milliohm", which is not a unit of impedance. If the column holds impedances, ' ...
        'write their unit as ohm with an optional SI prefix and area (Ohm, mOhm, kOhm, ' ...
        'Ohm cm^2, ...), which DRTtools converts to ohm; if they are in another unit, ' ...
        'convert the values first. A column without a unit is read as ohm, unconverted.']);
    verifyFalse(testCase, contains(err.message, 'remove', 'IgnoreCase', true));
end


function testPyDRTtoolsFittedExportsAreRead(testCase)
    % The native fit and its portable three-column copy have the same unit.
    fixtures = fullfile(testCase.TestData.root, 'tests', 'fixtures', 'area_unit');
    raw = readmatrix(fullfile(fixtures, 'py_area.csv'), 'NumHeaderLines', 4);
    file = fullfile(fixtures, 'py_area.csv');
    [f, Z, info] = verifyWarningFree(testCase, @() read_eis_file(file));
    verifyEqual(testCase, [f, real(Z), imag(Z)], raw(:, 1:3), 'AbsTol', 0);
    verifyEqual(testCase, info.columns, [1, 2, 3]);
    area = [char(937) ' cm' char(178)];
    verifyEqual(testCase, {info.impedance_unit, info.impedance_unit_source}, {area, area});
    [f_x, Z_x, info_x] = read_eis_file(fullfile(fixtures, 'py_portable_area_csv.csv'));
    verifyEqual(testCase, {info_x.impedance_unit, info_x.impedance_unit_source}, {area, area});
    verifyEqual(testCase, [f_x, real(Z_x), imag(Z_x)], raw(:, 1:3), 'RelTol', 1e-15);
end


function testPyFitRequiresMatchingMetadata(testCase)
    [raw, meta] = pyFitExample();
    file = writeFile(testCase, '.csv', raw);
    wrongLambda = meta;
    wrongLambda.lambda = 0.01;
    wrongMethod = meta;
    wrongMethod.diagnostics.lambda_selection.effective_method = 'GCV';
    prefixed = meta;
    prefixed.impedance_unit = 'mOhm cm^2';
    for text = {'', '{', '{"impedance_unit":"Ohm cm^2"}', jsonencode(wrongLambda), ...
            jsonencode(wrongMethod), jsonencode(prefixed)}
        if ~isempty(text{1})
            writeNamedFile([file '.metadata.json'], text{1});
        end
        [~, Z, info] = verifyWarning(testCase, @() read_eis_file(file), ...
            'DRTtools:UnverifiedFitUnit');
        verifyEqual(testCase, Z, 10-2i);
        verifyEqual(testCase, {info.impedance_unit, info.impedance_unit_source}, ...
            {char(937), ''});
    end
end


function testPyFitColumnUnitsTakePrecedence(testCase)
    [raw, meta] = pyFitExample();
    raw = strrep(raw, 'mu_Z_re,mu_Z_im', 'mu_Z_re (mOhm),mu_Z_im (mOhm)');
    file = writeFile(testCase, '.csv', raw);
    writeNamedFile([file '.metadata.json'], jsonencode(meta));
    [~, Z, info] = verifyWarning(testCase, @() read_eis_file(file), ...
        'DRTtools:FitUnitConflict');
    verifyEqual(testCase, Z, 0.01-0.002i, 'AbsTol', 1e-16);
    verifyEqual(testCase, info.impedance_unit_source, ['m' char(937)]);

    % A three-column spectrum with the same names is independent of JSON.
    file = writeFile(testCase, '.csv', sprintf('freq,mu_Z_re,mu_Z_im\n1000,10,-2\n'));
    writeNamedFile([file '.metadata.json'], jsonencode(meta));
    [~, Z, info] = verifyWarningFree(testCase, @() read_eis_file(file));
    verifyEqual(testCase, Z, 10-2i);
    verifyEmpty(testCase, info.impedance_unit_source);
end


function testPyBatchMetadataIsLocalToEisFit(testCase)
    [raw, meta] = pyFitExample();
    meta.status = 'succeeded';
    folder = tempname(testCase.TestData.dir);
    mkdir(folder);
    file = fullfile(folder, 'eis_fit.csv');
    writeNamedFile(file, raw);
    writeNamedFile(fullfile(folder, 'metadata.json'), jsonencode(meta));
    [~, ~, info] = verifyWarningFree(testCase, @() read_eis_file(file));
    verifyEqual(testCase, info.impedance_unit, [char(937) ' cm' char(178)]);
    other = fullfile(folder, 'other.csv');
    writeNamedFile(other, raw);
    verifyWarning(testCase, @() read_eis_file(other), 'DRTtools:UnverifiedFitUnit');
    meta.status = 'failed';
    writeNamedFile(fullfile(folder, 'metadata.json'), jsonencode(meta));
    verifyWarning(testCase, @() read_eis_file(file), 'DRTtools:UnverifiedFitUnit');
end


function testPyBhtFitMatchesScores(testCase)
    raw = sprintf(['bht_status,ok\nbht_message,\ns_res_re,0.7,0.9,1\n' ...
        's_res_im,0.6,0.8,1\ns_mu_re,0.8\ns_mu_im,0.9\ns_HD_re,0.5\n' ...
        's_HD_im,0.4\ns_JSD_re,0.6\ns_JSD_im,0.3\n' ...
        'freq,mu_Z_re,mu_Z_im,mu_H_re,mu_H_im,Z_H_re_band,Z_H_im_band,' ...
        'Z_H_re_res,Z_H_im_res\n1000,10,-2,0,0,0,0,0,0\n']);
    file = writeFile(testCase, '.txt', strrep(raw, ',', char(9)));
    scores = struct('s_res_re', [0.7 0.9 1], 's_res_im', [0.6 0.8 1], ...
        's_mu_re', 0.8, 's_mu_im', 0.9, 's_HD_re', 0.5, 's_HD_im', 0.4, ...
        's_JSD_re', 0.6, 's_JSD_im', 0.3);
    meta = struct('package_version', '2.5.1', 'method', 'bht_consistency', ...
        'impedance_unit', 'Ohm mm^2', 'diagnostics', struct('status', 'ok', 'scores', scores));
    writeNamedFile([file '.metadata.json'], jsonencode(meta));
    [~, Z, info] = verifyWarningFree(testCase, @() read_eis_file(file));
    verifyEqual(testCase, Z, 10-2i);
    verifyEqual(testCase, info.impedance_unit, [char(937) ' mm' char(178)]);
    meta.diagnostics.scores.s_JSD_im = 0.2;
    writeNamedFile([file '.metadata.json'], jsonencode(meta));
    verifyWarning(testCase, @() read_eis_file(file), 'DRTtools:UnverifiedFitUnit');
end


function testPyResultTablesAreNotSpectra(testCase)
    cases = {
        'tau,MAP,Mean,Upperbound,Lowerbound', '1,2,3,4,5'
        'tau_s,bht_real_branch_coeff_diagnostic,bht_imag_branch_coeff_diagnostic', '1,2,3'
        'tau,gamma,gamma_fit_tot', '1,2,3'
        'tau_s,Gaussian_1,Gaussian_2', '1,2,3'
        ['peak_number,peak_height_ohm,mu_ln_tau,sigma_ln_tau,tau_peak_s,' ...
         'characteristic_frequency_peak_hz,peak_area_ohm'], ...
            sprintf('1,2,3,4,5,6,7\n\ntau_s,Gaussian_1\n1,2')};
    for k = 1:size(cases, 1)
        raw = [cases{k, 1} newline cases{k, 2} newline];
        verifyError(testCase, @() readText(testCase, '.csv', raw), ...
            'DRTtools:NotASpectrum', cases{k, 1});
        verifyError(testCase, @() readText(testCase, '.txt', strrep(raw, ',', char(9))), ...
            'DRTtools:NotASpectrum', cases{k, 1});
    end
    raw = sprintf('Freq.,R,X,tau,MAP,Mean,Upperbound,Lowerbound\n1000,10,-2,1,2,3,4,5\n');
    [f, Z] = readText(testCase, '.csv', raw);
    verifyEqual(testCase, [f, Z], [1000, 10-2i]);
end


function testDrtTableIsNotASpectrum(testCase)
    % The pyDRTtools DRT export (key-value lines, then L,R,tau,gamma) is
    % refused, not read with L, R and tau as frequency, Z' and Z'' (415 rows
    % of one frequency). So is any column-name row that names every column
    % with a DRT-table name only (L, R, tau, gamma, with or without units),
    % one of them tau or gamma.
    fixtures = fullfile(testCase.TestData.root, 'tests', 'fixtures', 'area_unit');
    file = fullfile(fixtures, 'py_drt_ohm.csv');
    err = caught(@() read_eis_file(file));
    verifyEqual(testCase, err.identifier, 'DRTtools:NotASpectrum');
    verifyEqual(testCase, err.message, sprintf(['"%s" is a DRT table (columns L, R, ' ...
        'tau, gamma), not a spectrum: its columns are named L, R, tau or gamma only, as ' ...
        'in the DRT export of pyDRTtools. Import the measured data, or a fitted-EIS ' ...
        'export.'], file));
    rows = sprintf('1000,10.5,-0.25\n100,11.75,-1.5\n10,12,-2.25\n');
    for header = {'tau (s),gamma (Ohm),R (Ohm)', 'tau_s,gamma_ohm,L_H', ...
            [char(964) ' / s,' char(947) ' / Ohm,R'], 'L R tau', 'L;R;tau', 'R,tau,gamma'}
        raw = [header{1} newline rows];
        if contains(header{1}, ';')
            raw = strrep(raw, ',', ';');
        elseif ~contains(header{1}, ',')
            raw = strrep(raw, ',', ' ');
        end
        verifyError(testCase, @() read_eis_file(writeUtf8(testCase, raw)), ...
            'DRTtools:NotASpectrum', header{1});
    end
    % read as spectra: a row that names a frequency, Z' or Z'', a title line
    % with another number of fields than the data have columns, and a
    % spectrum with a tau column beside names that DRTtools does not
    % recognise
    rows4 = strrep(rows, newline, [',1' newline]);
    for header = {'freq,Zre,Zim,tau', 'tau,Zreal,Zimag', 'tau measurement of cell 3', ...
            'a,b,c', 'Freq. (Hz),Re (Ohm),Im (Ohm),Tau (s)', ...
            'Frequenz (Hz),Realteil (Ohm),Imaginaerteil (Ohm),tau (s)', 'Freq.,R,X,tau', ...
            'Fr,Zr,Zi,tau', 'Freq. (Hz),Re (Ohm),Im (Ohm),gamma'}
        raw = [header{1} newline rows];
        if numel(strsplit(header{1}, ',')) == 4
            raw = [header{1} newline rows4];
        end
        [f, Z] = readText(testCase, '.csv', raw);
        verifyEqual(testCase, [f, Z], [1000 100 10; complex([10.5 11.75 12], ...
            [-0.25 -1.5 -2.25])].', header{1});
    end
    % a column x that is not a DRT name: not a DRT table, but its first
    % column, read as the frequency, is in seconds and is refused
    verifyError(testCase, @() readText(testCase, '.csv', ['tau (s),gamma (Ohm),x' ...
        newline rows]), 'DRTtools:UnsupportedFrequencyUnit');
end


%% validate_eis

function testDuplicateFrequencyMessageIsShort(testCase)
    % Up to 10 rows are listed; beyond, the first nine, the last and the
    % count; when all rows share the frequency the message says that the
    % column does not hold frequencies.
    f = logspace(4, -1, 30).';
    Z = complex(1 + f.^0, -f./(1 + f.^2));
    err = caught(@() validate_eis([f; f(3); f(3)], [Z; Z(3); Z(3)]));
    verifyEqual(testCase, err.message, sprintf('Duplicate frequency %.15g Hz at rows [3 31 32].', f(3)));
    err = caught(@() validate_eis([f; repmat(f(5), 14, 1)], [Z; repmat(Z(5), 14, 1)]));
    verifyEqual(testCase, err.identifier, 'DRTtools:DuplicateFrequency');
    verifyEqual(testCase, err.message, sprintf(['Duplicate frequency %.15g Hz at rows ' ...
        '[5 31 32 33 34 35 36 37 38 ... 44] (15 rows).'], f(5)));
    err = caught(@() validate_eis(repmat(2.0014342606255965e-05, 415, 1), Z(1)*ones(415, 1)));
    verifyEqual(testCase, err.identifier, 'DRTtools:DuplicateFrequency');
    verifyEqual(testCase, err.message, ['All 415 points have the frequency ' ...
        '2.0014342606256e-05 Hz: the frequency column does not hold the frequencies of a ' ...
        'spectrum. Check that the data are a spectrum and that the column read as the ' ...
        'frequency is the frequency.']);
end


function testValidateRejectsInvalidData(testCase)
    f = (10:-1:1).';
    Z = complex((1:10).', -(1:10).');
    verifyError(testCase, @() validate_eis([f(1:9); NaN], Z), 'DRTtools:InvalidEISData');
    verifyError(testCase, @() validate_eis(f, [Z(1:9); complex(NaN, 1)]), 'DRTtools:InvalidEISData');
    verifyError(testCase, @() validate_eis([f(1:9); 0], Z), 'DRTtools:InvalidEISData');
    verifyError(testCase, @() validate_eis([f(1:9); -1], Z), 'DRTtools:InvalidEISData');
    verifyError(testCase, @() validate_eis(f(1:9), Z), 'DRTtools:InvalidEISData');
    verifyError(testCase, @() validate_eis([f; 5], [Z; 500]), 'DRTtools:DuplicateFrequency');
    verifyError(testCase, @() validate_eis(f(1:9), Z(1:9)), 'DRTtools:TooFewPoints');
end


function testValidateRejectsNearDuplicateFrequency(testCase)
    % Frequencies within 1e-12 relative are duplicates, with the same
    % identifier and the rows named as for an exact duplicate.
    f = logspace(5, -2, 31).';
    Z = complex(1 + f*0, -f*1e-3);
    f(10) = f(11)*(1 + eps);
    verifyError(testCase, @() validate_eis(f, Z), 'DRTtools:DuplicateFrequency');
    try
        validate_eis(f, Z);
    catch err
        verifySubstring(testCase, err.message, 'at rows [10 11]');
    end
    % 1e-10 apart is two frequencies
    f(10) = f(11)*(1 + 1e-10);
    verifyEqual(testCase, numel(validate_eis(f, Z)), 31);
end


function testValidateSortsAndReturnsPermutation(testCase)
    f = [3; 10; 1; 7; 2; 9; 4; 8; 6; 5];
    Z = complex(10 + f, -f);
    [sf, sZ, perm] = validate_eis(f.', Z.');
    verifyEqual(testCase, sf, (10:-1:1).');
    verifyEqual(testCase, sZ, complex(10 + sf, -sf));
    verifyEqual(testCase, f(perm), sf);
    [~, ~, perm] = validate_eis(uint16(sf), sZ);
    verifyEqual(testCase, perm, (1:10).');
end


%% discard_inductive_rows

function testRemovesOnlyContiguousHighFrequencyPrefix(testCase)
    freq = (12:-1:1).';
    Z = complex((1:12).', -ones(12, 1));
    Z([1, 2, 9]) = complex(real(Z([1, 2, 9])), 1);
    [f, Zk, n] = discard_inductive_rows(freq, Z);
    verifyEqual(testCase, n, 2);
    verifyEqual(testCase, f, freq(3:12));
    verifyEqual(testCase, Zk, Z(3:12));
    verifyGreaterThan(testCase, imag(Zk(7)), 0);
end


function testDoesNotBridgeNoncontiguousPositiveRows(testCase)
    freq = (12:-1:1).';
    Z = complex((1:12).', -ones(12, 1));
    Z([1, 3, 11]) = complex(real(Z([1, 3, 11])), 1);
    [f, Zk, n] = discard_inductive_rows(flipud(freq), flipud(Z));
    verifyEqual(testCase, n, 1);
    verifyEqual(testCase, f, freq(2:end));
    verifyEqual(testCase, Zk, Z(2:end));
end


function testRefusesWhenFewerThanTenPointsRemain(testCase)
    freq = (12:-1:1).';
    inductive = complex((1:12).', ones(12, 1));
    verifyError(testCase, @() discard_inductive_rows(freq, inductive), 'DRTtools:TooFewPoints');
    Z = complex((1:12).', -ones(12, 1));
    Z(1:3) = complex(real(Z(1:3)), 1);
    verifyError(testCase, @() discard_inductive_rows(freq, Z), 'DRTtools:TooFewPoints');
    [~, ~, n] = discard_inductive_rows(freq, -1i*abs(Z));
    verifyEqual(testCase, n, 0);
end


%% helpers

function verifyThreeRows(testCase, ext, raw, tol)
    if nargin < 4
        tol = 0;
    end
    [freq, Z] = readText(testCase, ext, raw);
    verifyEqual(testCase, freq, [1000; 100; 10], 'AbsTol', tol);
    verifyEqual(testCase, real(Z), [10.5; 11.75; 12], 'AbsTol', tol);
    verifyEqual(testCase, imag(Z), [-0.25; -1.5; -2.25], 'AbsTol', tol);
end


function rows = sampleRows(testCase)
    % the rows "f,Z',Z''" of the quickstart sample, 21 points
    [freq, Z] = read_eis_file(fullfile(testCase.TestData.root, 'import file samples', ...
        'csv files', 'quickstart_two_rc.csv'));
    rows = compose("%.17g,%.17g,%.17g", [freq, real(Z), imag(Z)]);
end


function verifyReadsSample(testCase, lines, removed, label)
    % LINES read as the quickstart sample, with the rows REMOVED dropped
    [freq, Z] = read_eis_file(fullfile(testCase.TestData.root, 'import file samples', ...
        'csv files', 'quickstart_two_rc.csv'));
    filename = writeFile(testCase, '.csv', char(strjoin(lines, newline)));
    try
        [f_read, Z_read, info] = read_eis_file(filename);
    catch err
        verifyFail(testCase, sprintf('%s: %s', label, err.message));
        return
    end
    verifyEqual(testCase, [f_read, Z_read], [freq, Z], label);
    verifyEqual(testCase, info.removed_rows, reshape(removed, [], 1), label);
end


function [freq, Z, info] = readText(testCase, ext, raw)
    [freq, Z, info] = read_eis_file(writeFile(testCase, ext, raw));
end


function [raw, meta] = pyFitExample()
    raw = sprintf(['lambda_selection_requested_method,custom,,,\n' ...
        'lambda_selection_effective_method,custom,,,\nlambda_selected,0.001,,,\n' ...
        'freq,mu_Z_re,mu_Z_im,Z_re_res,Z_im_res\n1000,10,-2,0,0\n']);
    selection = struct('requested_method', 'custom', 'effective_method', 'custom', ...
        'lambda', 0.001);
    meta = struct('package_version', '2.5.1', 'method', 'simple', 'lambda', 0.001, ...
        'impedance_unit', 'Ohm cm^2', 'diagnostics', struct('lambda_selection', selection));
end


function writeNamedFile(file, text)
    fid = fopen(file, 'w', 'n', 'UTF-8');
    fwrite(fid, text, 'char');
    fclose(fid);
end


function filename = writeFile(testCase, ext, raw)
    filename = [tempname(testCase.TestData.dir), ext];
    fid = fopen(filename, 'w');
    fwrite(fid, raw, 'char');
    fclose(fid);
end


function filename = writeUtf8(testCase, raw)
    filename = [tempname(testCase.TestData.dir), '.csv'];
    fid = fopen(filename, 'w', 'n', 'UTF-8');
    fwrite(fid, raw, 'char');
    fclose(fid);
end


function err = caught(fn)
    err = [];
    try
        fn();
    catch err
    end
end


function bytes = readBytes(filename)
    fid = fopen(filename, 'r');
    bytes = fread(fid, Inf, '*uint8');
    fclose(fid);
end
