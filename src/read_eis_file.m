function [freq, Z, info] = read_eis_file(filename, opts)
%READ_EIS_FILE Read an EIS spectrum from a text or MAT file.
%   [FREQ, Z, INFO] = READ_EIS_FILE(FILENAME, OPTS) returns the frequency FREQ
%   in Hz and the complex impedance Z = Z' + i*Z'' (signed Z'', negative for
%   capacitive data) as column vectors in file order. The file is only read.
%
%   Text files (.txt, .csv or any other extension) hold one point per line.
%   Columns are separated by commas, semicolons, tabs or spaces; a comma is
%   read as a decimal separator only when it is not the column separator.
%   U+2212 counts as a minus sign in numbers, exponents and headings.
%   The data are the rows of at least three numbers at the end of the file,
%   in the format (comma; blanks with a decimal point or comma; semicolon
%   with a decimal comma or point) that reads the most such rows; every text
%   line before them is a header line, also one that starts with a digit
%   ("10 mV amplitude", "19.11.2026"). Blank lines, lines of delimiters only
%   (",,") and comment lines (#, %, ;, //) may appear anywhere; a delimiter
%   at the end of a row is ignored. A non-numeric line inside the data, a
%   row in another format or a row with another number of columns than the
%   first raises DRTtools:MalformedTextInput. MAT files hold the
%   vectors freq, Z_prime and Z_double_prime, each of any real numeric class
%   and read as double, and optionally the text variables frequency_unit and
%   imaginary_convention.
%
%   The columns of a text file are found by name. The column-name row is the
%   last non-comment line before the data, split with the delimiter of the
%   data (over blank-separated data, at its tabs, commas or semicolons if it
%   has them). Each name is compared in lower case, without quotes, a trailing
%   unit ("(Hz)", "[Ohm]", "/ Hz", "_hz", "_ohm", "_ohms") or a leading sign
%   ("-", U+2212, "minus", "negative"), with
%     frequency  freq, frequency, f, omega, U+03C9 (omega), angular_frequency,
%                angular frequency, observation_frequency
%     Z'         real, zreal, z', z_re, zre, z_prime, zprime, z_real, re(z),
%                re z, re_z, rez, mu_z_re, z with U+2032
%     Z''        imag, imaginary, zimag, z'', z", z_im, zim, z_double_prime,
%                zdoubleprime, signed_z_double_prime, z_imag, z_imaginary,
%                im(z), im z, im_z, imz, mu_z_im, z with U+2033 or two U+2032
%   A row that names one column of each kind selects those three columns, in
%   any order and among any others. Otherwise the first three columns are
%   read as frequency, Z', Z'' (further columns are ignored), as they are in a
%   file without a column-name row or whose row has more fields than the data
%   have columns; a recognised name elsewhere than in its place among the
%   first three, or a kind named twice, raises DRTtools:AmbiguousColumns.
%
%   OPTS fields (default 'auto'):
%     input_frequency_unit  'auto' | 'Hz' | 'rad/s'
%     imaginary_convention  'auto' | 'signed_Z_double_prime' |
%                           'negative_Z_double_prime'
%   'auto' takes the convention from header keywords (e.g. "Hz", "rad/s",
%   "Z''", "-Z''", "-Im(Z)", "-Z_imag", "-Zim", "-imag", "minus_Z_imag",
%   "negative_Z_double_prime") or MAT variables, and otherwise uses Hz and
%   signed Z''.
%
%   In the column-name row only the frequency column (the column named as
%   the frequency, else the first column) names the frequency unit: the unit
%   at the end of its name, in round or square brackets, after a slash or
%   after the last underscore ("f / Hz", "Frequency (Hz)", "freq_Hz",
%   "omega / rad s^-1"). Hz or hertz is Hz; rad/s, rad s^-1 or rad s-1 is
%   rad/s; the names omega, U+03C9, angular frequency and angular_frequency
%   without a unit are rad/s. Any other unit (kHz, mHz, MHz, 1/s, ...) raises
%   DRTtools:UnsupportedFrequencyUnit: DRTtools reads Hz and rad/s only. The
%   units of the Z' and Z'' columns name no frequency unit.
%
%   Impedance units are read at the end of a
%   recognized Z' or Z'' name, in brackets, after a slash or as the suffix
%   _ohm, _ohms or a prefixed ohm ("Z' / Ohm", "Zreal (mOhm)", "Z'' [Ohm
%   cm^2]", "z_im_kohm", "Zreal_nOhm"). A name such as "Re(Z)" has none.
%   A unit is the ohm (ohm, ohms, Omega, U+03A9, U+2126) with an optional SI
%   prefix (y z a f p n u m c k M G T; m and M apart, K is k) and an optional
%   area (cm^2, mm^2, m^2). A prefixed unit is CONVERTED to ohm, or to ohm
%   times the area, which is kept: mOhm values are divided by 1000, mOhm cm^2
%   becomes ohm cm^2. Both columns must give the same unit, or one of them
%   none; different units raise DRTtools:ImpedanceUnitMismatch, whose
%   message gives the factor between the two units and says which column to
%   multiply by it (or, for units with and without an area, that no factor
%   converts them), and a unit that is not one of impedance ("Zimag (V)")
%   raises DRTtools:UnsupportedImpedanceUnit. INFO.impedance_unit is the
%   unit of the returned values (U+03A9, or U+03A9 and the area) and
%   INFO.impedance_unit_source the unit of the file ('k' U+03A9, ...; '' when
%   no unit is given). The GUI labels impedances in INFO.impedance_unit
%   (the ohm, or the ohm times the area), and so does DRTTOOLS_PLOT when it
%   is given the unit (option impedance_unit, or RESULT.import_info); the
%   column names of exports keep the suffix _ohm, and the values are in the
%   unit of their "# impedance_unit:" line.
%
%   In a DRTtools export (see below) with a "# impedance_unit:" line, that
%   line gives the unit, as EXPORT_DRT writes it: the values are in it, the
%   suffix _ohm of the column names (mu_Z_re_ohm, ...) stands for it, and
%   INFO.impedance_unit and INFO.impedance_unit_source are both that unit
%   (a prefixed unit in the line would be converted as above). The line
%   "# impedance_unit_source:" describes the file the export was made from
%   and converts nothing. A unit written otherwise in a Z' or Z'' column
%   name of an export must be the unit of the line, and the source line
%   must give a unit of the same area; else DRTtools:ImpedanceUnitMismatch.
%   An export without the line (written without import_info) is read by
%   its column names, in ohm. In comment lines and other header lines,
%   "Hz", "hertz", "rad/s" and "angular frequency" name the unit, the bare
%   word omega does not. In a header row that cannot name the columns (more
%   fields than the data have columns) these keywords and "omega" name the
%   unit anywhere in the row.
%
%   Z' (one prime) names the real part and Z'' the imaginary part, written
%   with two apostrophes, a double quote, U+2033 or two U+2032 characters. Z'
%   and -Z' name no convention, nor do Z_imag, Zim and imag without a minus
%   sign. The hyphen in Z-imag is not a minus sign. Comment lines count as
%   header lines, except in a file with a "# software_version:" comment line
%   (a DRTtools export), where only the column names count. An explicit
%   option that contradicts the file raises DRTtools:ImportConventionConflict;
%   it does not make an unknown frequency unit acceptable.
%
%   A DRTtools export is read only if its table is a spectrum: its
%   column-name row begins with observation_frequency_hz (an EXPORT_FIT_EIS
%   file) or names the frequency, Z' and Z'' once each. A DRT export
%   (EXPORT_DRT, columns tau_s, gamma_ohm, ...) raises DRTtools:NotASpectrum.
%   So does any other text file whose column-name row names every data
%   column with a DRT-table name only, L, R, tau or gamma (with or without a
%   unit), at least one of them tau or gamma: a DRT table such as the DRT
%   export of pyDRTtools (columns L, R, tau, gamma). The Bayesian DRT, BHT
%   branch diagnostics and peak tables of pyDRTtools are also rejected by
%   their full column names. A spectrum with a tau column
%   beside columns whose names DRTtools does not recognise ("Freq. (Hz),
%   Re (Ohm), Im (Ohm), Tau (s)") is read by position.
%
%   For the five- or nine-column fit export of pyDRTtools only, the unit
%   comes from <filename>.metadata.json (or metadata.json beside a batch
%   eis_fit.csv) when its lambda selection or BHT scores match the table.
%   These checks cannot distinguish two runs with identical settings and
%   matching diagnostics. Explicit column units take precedence and a
%   conflict warns with DRTtools:FitUnitConflict. With neither a column
%   unit nor matching metadata, DRTtools:UnverifiedFitUnit warns that the
%   values are labelled as ohm with an empty impedance_unit_source.
%
%   Rows with a non-finite or non-positive frequency (placeholder rows such
%   as NaN,NaN,NaN) are dropped; Z' and Z'' must be finite on the rows that
%   remain, else DRTtools:InvalidImpedanceColumns is raised. INFO has the
%   fields source, frequency_unit, imaginary_convention, removed_rows (the
%   dropped data rows, counted from 1 in the file's data block), columns
%   (the columns read as frequency, Z' and Z''; empty for a MAT file),
%   mostly_positive_imaginary, impedance_unit and impedance_unit_source (see
%   above; U+03A9 and '' for a MAT file).
%
%   When more than half of the non-zero values of Z'' are positive after the
%   convention is applied (as when a file without a header stores -Z''),
%   INFO.mostly_positive_imaginary is true and the warning
%   DRTtools:PositiveImaginaryColumn says so; the data are returned all the
%   same. Read such a file with imaginary_convention =
%   'negative_Z_double_prime' if it stores -Z''.
%
%   See also VALIDATE_EIS, DISCARD_INDUCTIVE_ROWS.

    if nargin < 2
        opts = [];
    end
    opts = check_options(opts, struct('input_frequency_unit', 'auto', ...
        'imaginary_convention', 'auto'), 'read_eis_file');
    unit_opt = canonical_unit(opts.input_frequency_unit, true);
    sign_opt = canonical_sign(opts.imaginary_convention, true);

    filename = char(filename);
    if ~isfile(filename)
        error('DRTtools:FileNotFound', 'File "%s" does not exist.', filename);
    end
    [~, ~, ext] = fileparts(filename);
    if strcmpi(ext, '.mat')
        [data, units, signs] = read_mat(filename);
        columns = [];
        ambiguity = '';
        impedance = struct('factor', 1, 'unit', char(937), 'source', '');
    else
        [data, units, signs, columns, ambiguity, impedance] = read_text(filename);
    end

    unit = resolve(unit_opt, cellfun(@(u) canonical_unit(u, false), units, ...
        'UniformOutput', false), 'Hz', 'frequency unit');
    convention = resolve(sign_opt, cellfun(@(s) canonical_sign(s, false), signs, ...
        'UniformOutput', false), 'signed_Z_double_prime', 'imaginary convention');
    if ~isempty(ambiguity)
        error('DRTtools:AmbiguousColumns', '%s', ambiguity);
    end

    % rows with an unusable frequency (placeholder rows such as NaN,NaN,NaN)
    % are dropped first; Z' and Z'' must be finite on the rows that remain
    removed = find(~isfinite(data(:, 1)) | data(:, 1) <= 0);
    bad_Z = setdiff(find(any(~isfinite(data(:, 2:3)), 2)), removed);
    if ~isempty(bad_Z)
        error('DRTtools:InvalidImpedanceColumns', ...
            'Z'' and Z'''' must be finite; data row(s) %s are not.', mat2str(bad_Z.'));
    end
    data(removed, :) = [];

    freq = data(:, 1);
    if strcmp(unit, 'rad/s')
        freq = freq./(2*pi);
    end
    Z_im = data(:, 3);
    if strcmp(convention, 'negative_Z_double_prime')
        Z_im = -Z_im;
    end
    % a prefixed impedance unit is converted to ohm (or ohm times an area)
    Z_im = impedance.factor*Z_im;
    Z = complex(impedance.factor*data(:, 2), Z_im);
    mostly_positive = nnz(Z_im > 0) > nnz(Z_im ~= 0)/2;
    if mostly_positive
        warning('DRTtools:PositiveImaginaryColumn', ['Most imaginary values are ' ...
            'positive; DRTtools expects Z'''' with capacitive arcs negative. If the ' ...
            'file stores -Z'''', read it with imaginary_convention = ' ...
            '''negative_Z_double_prime''.']);
    end
    info = struct('source', filename, 'frequency_unit', unit, ...
        'imaginary_convention', convention, 'removed_rows', removed, ...
        'columns', columns, 'mostly_positive_imaginary', mostly_positive, ...
        'impedance_unit', impedance.unit, 'impedance_unit_source', impedance.source);
end


function [data, units, signs, columns, ambiguity, impedance] = read_text(filename)
% IMPEDANCE is a struct with the fields factor, unit and source of
% SHARED_IMPEDANCE_UNIT.
% Parse the whole file in memory. For each (delimiter, decimal) format the
% data block is the run of rows of at least three numbers at the end of the
% file (comment and blank lines aside); the format with the longest block
% wins, the first in FORMATS on a tie. The data begin at the first line that
% is a row in any format; the lines before it are header lines, and every
% line from there on must be a row of the winning format, all with the same
% number of columns. The column-name row, the last non-comment line before
% the data, selects the frequency, Z' and Z'' columns (COLUMNS); AMBIGUITY is
% the message for a row whose names contradict the first three columns,
% raised by the caller. IMPEDANCE is the unit that the Z' and Z'' names
% share ('' if neither names one); different units raise
% DRTtools:ImpedanceUnitMismatch. In a DRTtools export with a
% '# impedance_unit:' line that line gives the unit (EXPORT_IMPEDANCE_UNIT).
% CHECK_NOT_DRT_TABLE rejects known DRT tables before positional import.

    txt = fileread(filename);
    bom = char(65279);
    if startsWith(txt, bom)
        txt(1:numel(bom)) = [];
    end
    % Normalize before finding the first row: a U+2212 in that row would
    % otherwise make it look like a heading, hiding the real column units.
    txt = strrep(txt, char(8722), '-');
    lines = strtrim(regexp(txt, '\r\n|\n|\r', 'split'));
    % blank lines, lines of delimiters only (",,") and comment lines
    is_skip = cellfun(@isempty, lines) | ...
        ~cellfun(@isempty, regexp(lines, '^[\s,;]+$', 'once')) | ...
        ~cellfun(@isempty, regexp(lines, '^(#|%|;|//)', 'once'));
    is_numeric = ~is_skip & ...
        ~cellfun(@isempty, regexpi(lines, ...
        '^[+-]?([0-9]|[.,][0-9]|(nan|inf(inity)?)([^a-z]|$))', 'once'));
    dot = '^[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$';
    comma = '^[+-]?([0-9]+(,[0-9]+)?|,[0-9]+)([eE][+-]?[0-9]+)?$';
    formats = {'\s*,\s*', dot; '[ \t]+', dot; '[ \t]+', comma; ...
        '\s*;\s*', comma; '\s*;\s*', dot};
    rest = find(~is_skip);
    is_row = false(size(formats, 1), numel(lines));
    width = zeros(size(is_row));
    block = zeros(size(formats, 1), 1);
    for k = 1:size(formats, 1)
        [is_row(k, rest), width(k, rest)] = parse_rows(lines(rest), formats{k, :});
        block(k) = numel(rest) - max([0, find(~is_row(k, rest), 1, 'last')]);
    end
    if any(block)
        [~, k] = max(block);
    else
        % no format reads the last line; take the one that reads most rows
        [~, k] = max(sum(is_row, 2));
    end
    first = find(any(is_row, 1), 1);
    if isempty(first)
        first = find(is_numeric, 1);
    end
    if isempty(first)
        error('DRTtools:NoNumericData', 'No numeric data found in "%s".', filename);
    end
    is_data = ~is_skip & (1:numel(lines)) >= first;
    header = find(~is_skip(1:first - 1), 1, 'last');
    % A DRTtools export (a '# software_version:' comment) is read only if it
    % is a spectrum, not a DRT. It describes its source file in the comments;
    % only its column names describe the columns.
    is_export = any(~cellfun(@isempty, regexp(lines, '^#\s*software_version\s*:', 'once')));
    if is_export
        check_spectrum_export(filename, lines(header));
    end
    fields = {};
    if ~isempty(header)
        fields = header_fields(lines{header}, formats{k, 1}, width(k, first));
        if ~is_export
            % A peak companion has two tables. Recognize the first header
            % before the second one can be mistaken for a malformed row.
            check_not_drt_table(filename, fields, width(k, first));
        end
    end
    bad = find(is_data & ~is_row(k, :), 1);
    if ~isempty(bad) && ~is_numeric(bad)
        error('DRTtools:MalformedTextInput', ['Line %d is not numeric but lies ' ...
            'inside the data block: "%s". Prefix comments with #, %%, ; or //.'], ...
            bad, lines{bad});
    elseif ~isempty(bad)
        error('DRTtools:MalformedTextInput', ['Line %d does not match the numeric ' ...
            'format of the other data lines (three columns separated by commas, ' ...
            'semicolons, tabs or spaces, one decimal separator throughout): "%s".'], ...
            bad, lines{bad});
    end
    line_no = find(is_data);
    widths = width(k, line_no);
    other = find(widths ~= widths(1), 1);
    if ~isempty(other)
        error('DRTtools:MalformedTextInput', ['Line %d has %d columns, but line %d, ' ...
            'the first data line, has %d. Every data line must have the same columns ' ...
            '(a decimal comma needs another column separator than the comma).'], ...
            line_no(other), widths(other), line_no(1), widths(1));
    end
    described = ~is_data;
    if is_export
        described = described & ~is_skip;
    end
    [~, signs] = header_conventions(lines(described), false);
    % In the column-name row only the frequency column names the unit.
    described(header) = false;
    units = header_conventions(lines(described), false);

    [columns, ambiguity] = named_columns(fields);
    impedance = struct('factor', 1, 'unit', char(937), 'source', '');
    if ~isempty(fields)
        units = [units, column_unit(fields{columns(1)}, columns(1))];
        % a title row ("10 mV amplitude") has fewer fields than columns
        if isempty(ambiguity) && numel(fields) >= max(columns(2:3))
            [impedance.factor, impedance.unit, impedance.source] = ...
                shared_impedance_unit(fields, columns);
            if is_export
                impedance = export_impedance_unit(filename, lines, fields, columns, ...
                    impedance);
            elseif isequal(columns, 1:3) && numel(fields) == widths(1) && ...
                    any(widths(1) == [5 9])
                impedance = py_fit_impedance(filename, fields, lines(rest(rest < header)), ...
                    impedance);
            end
        end
    elseif ~isempty(header)
        units = [units, header_conventions(lines(header), true)];
    end
    tokens = split_fields(lines(is_data), formats{k, 1});
    tokens = cellfun(@(t) t(columns), tokens, 'UniformOutput', false);
    data = str2double(strrep(vertcat(tokens{:}), ',', '.'));
end


function [ok, width] = parse_rows(lines, delimiter, number)
% Whether each of LINES is a row of at least three numbers (NUMBER, NaN or
% Inf) separated by DELIMITER, and its number of columns WIDTH.

    tokens = split_fields(lines, delimiter);
    width = cellfun(@numel, tokens);
    ok = width >= 3 & cellfun(@(t) all(~cellfun(@isempty, regexpi(t, ...
        ['(' number ')|^[+-]?(nan|inf(inity)?)$'], 'once'))), tokens);
end


function tokens = split_fields(lines, delimiter)
% The fields of each of LINES split at DELIMITER, without an empty last field
% (a trailing delimiter).

    tokens = regexp(lines, delimiter, 'split');
    for n = 1:numel(tokens)
        if numel(tokens{n}) > 1 && isempty(tokens{n}{end})
            tokens{n}(end) = [];
        end
    end
end


function check_spectrum_export(filename, header)
% A DRTtools export, HEADER its column-name row (empty if it has none), is a
% spectrum if that row begins with observation_frequency_hz, as a fitted-EIS
% export does, or names the frequency, Z' and Z'' once each; otherwise it
% raises DRTtools:NotASpectrum.

    fields = {};
    if ~isempty(header)
        fields = strtrim(regexp(header{1}, '\s*[,;\t]\s*', 'split'));
        if isscalar(fields)
            fields = regexp(fields{1}, ' +', 'split');
        end
        kinds = cellfun(@column_kind, fields);
        if strcmpi(unquote(fields{1}), 'observation_frequency_hz') || ...
                all(arrayfun(@(k) nnz(kinds == k), 1:3) == 1)
            return
        end
    end
    if isempty(fields)
        columns = 'no column names';
    elseif numel(fields) > 2
        columns = ['columns ' strjoin(fields(1:2), ', ') ', ...'];
    else
        columns = ['columns ' strjoin(fields, ', ')];
    end
    error('DRTtools:NotASpectrum', ['"%s" is a DRTtools export of a DRT (%s), ' ...
        'not a spectrum; import the measured data, or a fitted-EIS export.'], ...
        filename, columns);
end


function check_not_drt_table(filename, fields, width)
% Reject known pyDRTtools tables and headers consisting entirely of L, R,
% tau and gamma (at least one tau or gamma, with or without units). Leave
% other headers alone. For instance, a spectrum may have an unrecognised
% frequency label ("Freq. (Hz)", "Fr") and a supplementary tau column.

    fields = cellfun(@strtrim, fields, 'UniformOutput', false);
    if width < 2 || numel(fields) ~= width || any(cellfun(@column_kind, fields) > 0)
        return
    end
    % Only complete export signatures count. A tau column or an extra
    % column called Mean in an EIS file is not enough.
    names = lower(cellfun(@unquote, fields, 'UniformOutput', false));
    if isequal(names, {'tau', 'map', 'mean', 'upperbound', 'lowerbound'}) || ...
            isequal(names, {'tau_s', 'bht_real_branch_coeff_diagnostic', ...
            'bht_imag_branch_coeff_diagnostic'}) || ...
            isequal(names, {'tau', 'gamma', 'gamma_fit_tot'}) || ...
            isequal(names, {'peak_number', 'peak_height_ohm', 'mu_ln_tau', ...
            'sigma_ln_tau', 'tau_peak_s', 'characteristic_frequency_peak_hz', ...
            'peak_area_ohm'}) || ...
            (strcmp(names{1}, 'tau_s') && all(~cellfun(@isempty, ...
            regexp(names(2:end), '^gaussian_[0-9]+$', 'once'))))
        error('DRTtools:NotASpectrum', ['"%s" contains pyDRTtools results ' ...
            '(columns %s, %s, ...). Import the measured spectrum or a fitted-EIS ' ...
            'export.'], filename, fields{1:2});
    end
    names = regexprep(names, ...
        '\s*(_s|_ohm|_h|\([^()]*\)|\[[^\[\]]*\]|/.*)$', '');
    drt = {'tau', char(964), 'gamma', char(947)};
    if ~all(ismember(names, [drt, {'l', 'r'}])) || ~any(ismember(names, drt))
        return
    end
    shown = fields(1:min(4, end));
    if numel(fields) > 4
        shown{end + 1} = '...';
    end
    error('DRTtools:NotASpectrum', ['"%s" is a DRT table (columns %s), not a ' ...
        'spectrum: its columns are named L, R, tau or gamma only, as in the DRT ' ...
        'export of pyDRTtools. Import the measured data, or a fitted-EIS export.'], ...
        filename, strjoin(shown, ', '));
end


function impedance = py_fit_impedance(filename, fields, preamble, impedance)
% pyDRTtools.io.eis_table writes already converted values. Check its full
% fit header before consulting another file. A portable three-column file,
% for example, must never take its unit from a JSON file in the same folder.

    names = lower(cellfun(@unquote, fields, 'UniformOutput', false));
    bht = isequal(names(4:end), {'mu_h_re', 'mu_h_im', 'z_h_re_band', ...
        'z_h_im_band', 'z_h_re_res', 'z_h_im_res'});
    if ~(bht || isequal(names(4:end), {'z_re_res', 'z_im_res'})) || ...
            ~strcmp(names{1}, 'freq') || ...
            ~startsWith(names{2}, 'mu_z_re') || column_kind(fields{2}) ~= 2 || ...
            ~startsWith(names{3}, 'mu_z_im') || column_kind(fields{3}) ~= 3
        return
    end
    path = [filename '.metadata.json'];
    [folder, base, ext] = fileparts(filename);
    batch = ~isfile(path) && strcmp([base ext], 'eis_fit.csv');
    if batch
        path = fullfile(folder, 'metadata.json');
    end
    unit = matching_fit_unit(path, preamble, bht, batch);
    if isempty(unit)
        if isempty(impedance.source)
            warning('DRTtools:UnverifiedFitUnit', ['Cannot verify the unit of "%s" ' ...
                'from "%s". Assuming ohm without scaling. Check the companion file ' ...
                'or specify the unit in both impedance column names.'], filename, path);
        end
    elseif isempty(impedance.source)
        impedance = unit;
    elseif ~strcmp(impedance.source, unit.source)
        warning('DRTtools:FitUnitConflict', ['The columns of "%s" give %s, but "%s" ' ...
            'gives %s. Using the column unit %s.'], filename, impedance.source, ...
            path, unit.source, impedance.source);
    end
end


function unit = matching_fit_unit(path, preamble, bht, batch)
% Compare the fields shared by the table and pyDRTtools.io.export_metadata.
% The format supplies no unique run ID. A missing, incomplete or stale
% companion must not change a spectrum's values or supply an unchecked unit.

    unit = [];
    if ~isfile(path) || (bht && numel(preamble) ~= 10) || ...
            (~bht && numel(preamble) ~= 3)
        return
    end
    rows = regexp(preamble, '[,\t]', 'split');
    try
        meta = jsondecode(fileread(path));
        if ~isscalar(meta) || ~ischar(meta.package_version) || ...
                isempty(meta.package_version) || ~ischar(meta.impedance_unit) || ...
                ~ischar(meta.method) || ((batch || isfield(meta, 'status')) && ...
                ~isequal(meta.status, 'succeeded'))
            return
        end
        if bht
            if ~isequal(meta.method, 'bht_consistency') || ...
                    ~isequal(meta.diagnostics.status, 'ok') || ...
                    ~isequal(rows{1}(1:2), {'bht_status', 'ok'}) || ...
                    ~strcmp(rows{2}{1}, 'bht_message')
                return
            end
            keys = {'s_res_re', 's_res_im', 's_mu_re', 's_mu_im', ...
                's_HD_re', 's_HD_im', 's_JSD_re', 's_JSD_im'};
            for k = 1:numel(keys)
                row = rows{k + 2};
                count = 1;
                if k <= 2
                    count = 3;  % three band fractions for each residual
                end
                if ~strcmp(row{1}, keys{k}) || ~fit_numbers_match( ...
                        str2double(row(2:1+count)), meta.diagnostics.scores.(keys{k}))
                    return
                end
            end
        else
            selection = meta.diagnostics.lambda_selection;
            if ~ismember(meta.method, {'simple', 'bayesian', 'peak_analysis'}) || ...
                    ~isequal(rows{1}(1:2), {'lambda_selection_requested_method', ...
                    selection.requested_method}) || ...
                    ~isequal(rows{2}(1:2), {'lambda_selection_effective_method', ...
                    selection.effective_method}) || ...
                    ~strcmp(rows{3}{1}, 'lambda_selected') || ...
                    ~fit_numbers_match(str2double(rows{3}{2}), meta.lambda) || ...
                    ~fit_numbers_match(meta.lambda, selection.lambda)
                return
            end
        end
    catch
        % Unreadable JSON, or a required key or table cell is missing.
        return
    end
    parsed = parse_impedance_unit(meta.impedance_unit);
    if ~isempty(parsed) && parsed.factor == 1
        unit = parsed;  % a native fit has already removed any SI prefix
    end
end


function ok = fit_numbers_match(actual, recorded)
% Allow a few ulps for the two different decimal parsers.

    ok = isnumeric(recorded) && isreal(recorded) && isreal(actual) && ...
        numel(actual) == numel(recorded) && all(isfinite(recorded(:))) && ...
        all(abs(actual(:) - recorded(:)) <= 4*eps(recorded(:)));
end


function impedance = export_impedance_unit(filename, lines, fields, columns, impedance)
% The impedance unit of a DRTtools export, LINES its lines and
% FIELDS(COLUMNS(2:3)) its Z' and Z'' column names. EXPORT_DRT and
% EXPORT_FIT_EIS write the values in the unit of the line
% '# impedance_unit: <unit>' (ohm, or ohm times an area) and name the
% columns with the suffix _ohm (mu_Z_re_ohm, ...) whatever that unit is.
% So the line gives the unit and the conversion factor (1 for any unit
% DRTtools writes), and the suffix _ohm or _ohms of a column name stands
% for it. A unit written otherwise in a column name ("mu_Z_re (Ohm cm^2)",
% "Z' / mOhm") must be the unit of the line. The line
% '# impedance_unit_source: <unit>' describes the file the export was made
% from and converts nothing; it must be a unit of impedance with the same
% area as the unit of the line (an export keeps the area). IMPEDANCE (the
% struct of SHARED_IMPEDANCE_UNIT) is returned unchanged when the export
% has no '# impedance_unit:' line (an export without import_info); else
% its source is the unit of the line. A unit line that is not a unit of
% impedance raises DRTtools:UnsupportedImpedanceUnit; two different unit
% lines, a column unit other than that of the line, or a source line of
% another area raise DRTtools:ImpedanceUnitMismatch.

    stated = header_values(lines, 'impedance_unit');
    if isempty(stated)
        return
    end
    if numel(unique(stated)) > 1
        error('DRTtools:ImpedanceUnitMismatch', ['The DRTtools export "%s" has ' ...
            'more than one "# impedance_unit:" line, with the units %s.'], filename, ...
            strjoin(unique(stated, 'stable'), ' and '));
    end
    unit = parse_impedance_unit(stated{1});
    if isempty(unit)
        % DRTtools writes the line in UTF-8; a spreadsheet program that saves
        % the file again in another encoding turns the ohm sign into "?",
        % a replacement character or a byte the reader cannot decode
        encoding = '';
        if any(stated{1} == '?' | stated{1} == char(65533) | ...
                (stated{1} >= 128 & stated{1} <= 255 & stated{1} ~= 178 & stated{1} ~= 181))
            encoding = [' The line holds characters that are not those DRTtools ' ...
                'writes: the file may have been saved again in another encoding than ' ...
                'UTF-8 (by a spreadsheet program, for example). Save it as UTF-8, or ' ...
                'write the unit as "Ohm", "Ohm cm^2", ...'];
        end
        error('DRTtools:UnsupportedImpedanceUnit', ['The line "# impedance_unit: %s" ' ...
            'of the DRTtools export "%s" does not give a unit of impedance (ohm with ' ...
            'an optional SI prefix and area, such as %s or %s cm%s).%s'], stated{1}, ...
            filename, char(937), char(937), char(178), encoding);
    end
    source = header_values(lines, 'impedance_unit_source');
    for k = 1:numel(source)
        original = parse_impedance_unit(source{k});
        if isempty(original) || ~strcmp(original.unit, unit.unit)
            error('DRTtools:ImpedanceUnitMismatch', ['The DRTtools export "%s" gives ' ...
                'its values in %s ("# impedance_unit:") but its source file in "%s" ' ...
                '("# impedance_unit_source:"). The source unit must be a unit of ' ...
                'impedance with the same area: an export converts a prefix, never an ' ...
                'area. Correct the header, or export the fit again.'], filename, ...
                unit.source, source{k});
        end
    end
    labels = {'Z''', 'Z'''''};
    for k = 2:3
        field = fields{columns(k)};
        written = written_impedance_unit(field, k);
        if isempty(written) || ~isempty(regexpi(unquote(field), '_ohms?$', 'once'))
            continue   % no unit, or the export's own suffix
        end
        named = parse_impedance_unit(written);   % a unit: SHARED_IMPEDANCE_UNIT checked it
        if ~strcmp(named.source, unit.source)
            error('DRTtools:ImpedanceUnitMismatch', ['Column %d "%s" (%s) of the ' ...
                'DRTtools export "%s" is in %s, but its line "# impedance_unit: %s" ' ...
                'gives %s. In a DRTtools export that line gives the unit of the ' ...
                'values; correct the column name or the line so that they agree.'], ...
                columns(k), strtrim(field), labels{k - 1}, filename, named.source, ...
                stated{1}, unit.source);
        end
    end
    impedance = struct('factor', unit.factor, 'unit', unit.unit, 'source', unit.source);
end


function values = header_values(lines, key)
% The values of the comment lines '# KEY: value' among LINES, in file order.

    tokens = regexp(lines, ['^#\s*' key '\s*:\s*(.*?)\s*$'], 'tokens', 'once');
    tokens = tokens(~cellfun(@isempty, tokens));
    values = cellfun(@(t) t{1}, tokens, 'UniformOutput', false);
end


function fields = header_fields(line, delimiter, width)
% The fields of the column-name row, split with the delimiter of the data. A
% row over blank-separated data is split at its tabs, commas or semicolons if
% it has them, else at blanks, where a unit, a sign word and the two-word
% names stay with their name. A row with more fields than the data have
% columns cannot name them and gives no fields.

    if ~strcmp(delimiter, '[ \t]+')
        fields = regexp(line, delimiter, 'split');
    elseif contains(line, char(9))
        fields = regexp(line, '\s*\t\s*', 'split');
    elseif contains(line, {',', ';'})
        fields = regexp(line, '\s*[,;]\s*', 'split');
    else
        fields = {};
        for word = regexp(line, ' +', 'split')
            if ~isempty(fields) && (any(word{1}(1) == '([/') || ...
                    endsWith(fields{end}, '/') || ...
                    sum(fields{end} == '(') > sum(fields{end} == ')') || ...
                    sum(fields{end} == '[') > sum(fields{end} == ']') || ...
                    any(strcmpi(fields{end}, {'-', 'minus', 'negative'})) || ...
                    any(strcmpi([fields{end} ' ' word{1}], {'angular frequency', 're z', 'im z'})))
                fields{end} = [fields{end} ' ' word{1}];
            else
                fields{end+1} = word{1}; %#ok<AGROW>
            end
        end
    end
    last = find(~cellfun(@isempty, strtrim(fields)), 1, 'last');
    fields = fields(1:last);
    if numel(fields) > width
        fields = {};
    end
end


function [columns, ambiguity] = named_columns(fields)
% The columns of frequency, Z' and Z'' named by FIELDS: each named once, or
% else the first three columns, provided that no name contradicts them.

    kinds = cellfun(@column_kind, fields);
    counts = arrayfun(@(k) nnz(kinds == k), 1:3);
    columns = 1:3;
    ambiguity = '';
    if all(counts == 1)
        columns = arrayfun(@(k) find(kinds == k), 1:3);
    elseif any(counts > 1) || any(kinds(kinds > 0) ~= find(kinds > 0))
        labels = {'frequency', 'Z''', 'Z'''''};
        named = find(kinds > 0);
        found = arrayfun(@(c) sprintf('column %d "%s" (%s)', c, strtrim(fields{c}), ...
            labels{kinds(c)}), named, 'UniformOutput', false);
        ambiguity = sprintf(['The column names do not say which columns hold the ' ...
            'frequency, Z'' and Z'''': %s. Name each of them once (e.g. freq, Z'', ' ...
            'Z'''') or put them in the first three columns in that order.'], ...
            strjoin(found, ', '));
    end
end


function kind = column_kind(field)
% 1, 2 or 3 if FIELD names the frequency, Z' or Z'' (the names pyDRTtools
% knows, plus those of the DRTtools samples and exports), else 0. The name is
% compared in lower case, without quotes, a trailing unit or a leading sign.

    names = column_aliases();
    name = lower(unquote(field));
    unit = ['\s*(_rad/s|_hz|_' ohm_suffix() '|\([^()]*\)|\[[^\[\]]*\]|/.*)$'];
    sign = '^(-|minus|negative)[\s_]*';
    bare = regexprep(name, unit, '');
    candidates = {name, regexprep(name, sign, ''), bare, regexprep(bare, sign, '')};
    kind = 0;
    for k = 1:3
        if any(ismember(candidates, names{k}))
            kind = k;
            return
        end
    end
end


function names = column_aliases()
% The names of the frequency, Z' and Z'' columns, in lower case.

    names = {
        [frequency_names(), angular_names()]
        {'real', 'zreal', 'z''', 'z_re', 'zre', 'z_prime', 'zprime', 'z_real', ...
            're(z)', 're z', 're_z', 'rez', 'mu_z_re', ['z' char(8242)]}
        {'imag', 'imaginary', 'zimag', 'z''''', 'z_im', 'zim', 'z_double_prime', ...
            'zdoubleprime', 'signed_z_double_prime', 'z_imag', 'z_imaginary', ...
            'im(z)', 'im z', 'im_z', 'imz', 'mu_z_im', 'z"', ['z' char(8243)], ...
            ['z' char(8242) char(8242)]}};
end


function names = frequency_names()
% The names of a frequency column that say no unit.

    names = {'freq', 'frequency', 'f', 'observation_frequency'};
end


function names = angular_names()
% The names of a frequency column in rad/s.

    names = {'omega', char(969), 'angular_frequency', 'angular frequency'};
end


function name = unquote(field)
% FIELD without surrounding blanks and quotes.

    name = strtrim(field);
    if numel(name) >= 2 && name(1) == '"' && name(end) == '"'
        name = strrep(name(2:end-1), '""', '"');
    elseif numel(name) >= 2 && name(1) == '''' && name(end) == ''''
        name = name(2:end-1);
    end
    name = strtrim(name);
end


function units = column_unit(field, column)
% The frequency unit named by FIELD, the name of the frequency column COLUMN:
% its unit (in round or square brackets, after a slash, or after the last
% underscore of a frequency name, at the end of the name), else rad/s for
% omega and the angular frequency. Any unit but Hz and rad/s raises
% DRTtools:UnsupportedFrequencyUnit.

    name = unquote(field);
    known = [frequency_names(), angular_names()];
    unit = '';
    stem = name;
    if ~ismember(lower(name), known)
        parts = regexpi(name, '^(.+)_(rad\s*/\s*s)$', 'tokens', 'once');
        if isempty(parts)
            parts = regexp(name, '^(.*?)\s*(\([^()]*\)|\[[^\[\]]*\]|/.*)$', 'tokens', 'once');
        end
        if isempty(parts)
            parts = regexp(name, '^(.+)_([^_]*)$', 'tokens', 'once');
            if ~isempty(parts) && ~ismember(lower(parts{1}), known)
                parts = {};
            end
        end
        if ~isempty(parts)
            stem = strtrim(parts{1});
            unit = strtrim(regexprep(parts{2}, '^[(\[/]|[)\]]$', ''));
        end
    end
    key = lower(regexprep(unit, '\s+', ''));
    if isempty(key)
        units = {};
        if ismember(lower(stem), angular_names())
            units = {'rad/s'};
        end
    elseif any(strcmp(key, {'hz', 'hertz'}))
        units = {'Hz'};
    elseif any(strcmp(key, {'rad/s', 'rads^-1', 'rads-1'}))
        units = {'rad/s'};
    else
        error('DRTtools:UnsupportedFrequencyUnit', ['Column %d "%s", the frequency, ' ...
            'is in "%s". DRTtools reads frequencies in Hz or rad/s only; convert the ' ...
            'column to Hz or rad/s and name its unit.'], column, strtrim(field), unit);
    end
end


function [factor, unit, source] = shared_impedance_unit(fields, columns)
% The impedance unit of the Z' and Z'' columns FIELDS(COLUMNS(2:3)), as
% pyDRTtools reads it. A unit is read only after a recognized Z' or Z'' name
% (WRITTEN_IMPEDANCE_UNIT). Both columns must name the same unit, or one of
% them none. A unit that is not one of impedance raises
% DRTtools:UnsupportedImpedanceUnit; two different units raise
% DRTtools:ImpedanceUnitMismatch. FACTOR converts the values to UNIT: ohm,
% or ohm times the area of an area-specific unit, whose area is kept
% (mOhm -> ohm, mOhm cm^2 -> ohm cm^2). SOURCE is the unit of the file in
% symbols ('' when neither column names one).

    ohm = char(937);
    factor = 1;
    unit = ohm;
    source = '';
    written = {written_impedance_unit(fields{columns(2)}, 2), ...
        written_impedance_unit(fields{columns(3)}, 3)};
    parsed = cell(1, 2);
    labels = {'Z''', 'Z'''''};
    for k = 1:2
        if isempty(written{k})
            continue
        end
        parsed{k} = parse_impedance_unit(written{k});
        if isempty(parsed{k})
            % deleting the unit would not help: the values would be read as
            % ohm, unconverted
            error('DRTtools:UnsupportedImpedanceUnit', ['Column %d "%s" (%s) gives ' ...
                'the unit "%s", which is not a unit of impedance. If the column holds ' ...
                'impedances, write their unit as ohm with an optional SI prefix and ' ...
                'area (Ohm, mOhm, kOhm, Ohm cm^2, ...), which DRTtools converts to ' ...
                'ohm; if they are in another unit, convert the values first. A column ' ...
                'without a unit is read as ohm, unconverted.'], columns(k+1), ...
                strtrim(fields{columns(k+1)}), labels{k}, written{k});
        end
    end
    given = parsed(~cellfun(@isempty, parsed));
    if isempty(given)
        return
    end
    if numel(given) == 2 && ~strcmp(given{1}.source, given{2}.source)
        error('DRTtools:ImpedanceUnitMismatch', ['Column %d "%s" (Z'') is in %s but ' ...
            'column %d "%s" (Z'''') is in %s. Both parts of a spectrum must be in one ' ...
            'unit; DRTtools converts a prefixed unit to ohm (or ohm times an area), ' ...
            'but not two different units. %s'], columns(2), strtrim(fields{columns(2)}), ...
            given{1}.source, columns(3), strtrim(fields{columns(3)}), given{2}.source, ...
            unit_conversion(given{1}, given{2}, columns(2:3)));
    end
    factor = given{1}.factor;
    unit = given{1}.unit;
    source = given{1}.source;
end


function text = unit_conversion(first, second, columns)
% How to bring the Z' column COLUMNS(1), in the unit FIRST, and the Z''
% column COLUMNS(2), in SECOND (PARSE_IMPEDANCE_UNIT structs), to one unit:
% the factor between the two units, prefixes and areas included
% (1 Ohm m^2 = 10000 Ohm cm^2), and what to multiply; or, when one unit has
% an area and the other none, that no factor converts them. Deleting the
% units alone is not a remedy: it leaves the values as they are.

    areas = [area_m2(first.unit), area_m2(second.unit)];
    if xor(isnan(areas(1)), isnan(areas(2)))
        text = sprintf(['%s and %s are not the same quantity (an area-specific ' ...
            'impedance is the impedance times the electrode area), so no factor ' ...
            'converts one into the other: write both columns as impedances, or both ' ...
            'as area-specific impedances, converting the values of one column with ' ...
            'the electrode area. Deleting the units alone leaves the values ' ...
            'unconverted.'], first.source, second.source);
        return
    end
    areas(isnan(areas)) = 1;
    ratio = first.factor*areas(1)/(second.factor*areas(2));   % 1 FIRST = RATIO SECOND
    text = sprintf(['Convert the values of one column to the unit of the other: ' ...
        '1 %s = %s %s, so multiply the values of column %d by %s and label it %s, ' ...
        'or multiply the values of column %d by %s and label it %s. Deleting the ' ...
        'units alone leaves the values unconverted.'], first.source, ...
        number_text(ratio), second.source, columns(1), number_text(ratio), ...
        second.source, columns(2), number_text(1/ratio), first.source);
end


function a = area_m2(unit)
% The area of the impedance unit UNIT (U+03A9 and the area of
% PARSE_IMPEDANCE_UNIT) in square metres, NaN without an area.
    areas = struct('m', 1, 'cm', 1e-4, 'mm', 1e-6);
    name = regexp(unit, ['([cm]?m)' char(178) '$'], 'tokens', 'once');
    a = NaN;
    if ~isempty(name)
        a = areas.(name{1});
    end
end


function text = number_text(value)
% VALUE, a power of ten or another positive factor, as short text: 0.001,
% 1000, 1e+06.

    text = sprintf('%.15g', value);
end


function pattern = ohm_suffix()
% Recognize the same suffix when locating a column and reading its unit.
% Leave the prefix check to PARSE_IMPEDANCE_UNIT, using its original case.
% In particular, an unsupported letter before Ohm must raise an error
% instead of silently treating the column as unscaled.

    pattern = ['[a-z' char(181) char(956) ']?(?:ohms?|omega|[' char([937 969 8486]) '])' ...
        '(?:\s*[*.' char([183 8901]) ']?\s*[cm]?m(?:2|\^2|' char(178) '))?'];
end


function written = written_impedance_unit(field, kind)
% The unit written at the end of FIELD, the name of a Z' (KIND 2) or Z''
% (KIND 3) column: in round or square brackets, after a slash, or the suffix
% _ohm, _ohms or a prefixed ohm (_mOhm, _kohm, _uOhm). It counts only when
% the name before it, in lower case and without a leading sign, is one of
% the names of that column; a name that is one as written ("Re(Z)") has no
% unit. '' when there is none.

    written = '';
    aliases = column_aliases();
    aliases = aliases{kind};
    name = unquote(field);
    sign = '^(-|minus|negative)[\s_]*';
    lower_name = lower(name);
    if any(ismember({lower_name, regexprep(lower_name, sign, '')}, aliases))
        return
    end
    % one group for the whole unit: MATLAB drops groups nested in an
    % alternation
    tokens = regexp(name, '^(.*?)\s*(\([^()]*\)|\[[^\[\]]*\]|/[^/]*)\s*$', ...
        'tokens', 'once');
    if isempty(tokens)
        tokens = regexpi(name, ['^(.*)_(' ohm_suffix() ')$'], ...
            'tokens', 'once');
    end
    if numel(tokens) < 2
        return
    end
    stem = lower(strtrim(tokens{1}));
    if ~any(ismember({stem, regexprep(stem, sign, '')}, aliases))
        return
    end
    written = strtrim(regexprep(tokens{2}, '^[(\[/]\s*|\s*[)\]]$', ''));
    if isempty(written)
        written = '';
    end
end


function u = parse_impedance_unit(text)
% The unit TEXT (blanks ignored) as an impedance unit: an SI prefix (y z a f p
% n u/U+00B5/U+03BC m c k/K M G T; m and M apart) before the ohm (U+03A9, the
% ohm sign U+2126, U+03C9, ohm or ohms in any case, Omega or \Omega), and for
% an area-specific impedance an area cm, mm or m squared ("Ohm cm2",
% "Ohm*cm^2", U+00B7, U+22C5 and U+00B2 too). A struct with FACTOR (to ohm
% or ohm times the area), UNIT (U+03A9 and the area) and SOURCE (the unit in
% symbols, e.g. 'k' U+03A9), or [] when TEXT is not a unit of impedance.

    ohm = char(937);
    s = regexprep(text, '[\s\\${}]', '');
    s = regexprep(s, '(?i)(omega|ohms?)', ohm);
    s = strrep(strrep(s, char(8486), ohm), char(969), ohm);
    u = [];
    % the area first, then prefix and ohm; only top-level groups, since
    % MATLAB drops groups nested in an alternation
    area = '';
    found = regexp(s, [ohm '[*.' char(183) char(8901) ']?([cCmM]?[mM])(2|' char(178) ...
        '|\^2)$'], 'tokens', 'once');
    if ~isempty(found)
        area = [' ' lower(found{1}) char(178)];
        s = regexprep(s, ['[*.' char(183) char(8901) ']?[cCmM]?[mM](2|' char(178) ...
            '|\^2)$'], '');
    end
    % Match the whole prefix against the scale table, including a bare ohm.
    if ~endsWith(s, ohm)
        return
    end
    prefix = s(1:end-numel(ohm));
    if any(strcmp(prefix, {char(181), char(956)}))
        prefix = 'u';
    elseif strcmp(prefix, 'K')
        prefix = 'k';
    end
    prefixes = {'y', 'z', 'a', 'f', 'p', 'n', 'u', 'm', 'c', '', 'k', 'M', 'G', 'T'};
    factors = [1e-24, 1e-21, 1e-18, 1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1e-2, 1, ...
        1e3, 1e6, 1e9, 1e12];
    match = strcmp(prefix, prefixes);
    if ~any(match)
        return
    end
    symbol = prefix;
    if strcmp(prefix, 'u')
        symbol = char(181);
    end
    u = struct('factor', factors(match), 'unit', [ohm area], ...
        'source', [symbol ohm area]);
end


function [units, signs] = header_conventions(lines, omega)
% Keywords in header and comment lines that name the frequency unit and the
% sign convention of the imaginary column; the bare word omega names rad/s
% only if OMEGA is true. Z'' is two apostrophes, a double quote or the double
% prime U+2033 or two U+2032. A single prime names no convention.

    lines = lower(lines);
    units = {};
    angular = 'rad\s*/\s*s|rad\s+s\s*\^?\s*-?1|angular[_ ]frequency';
    if omega
        angular = [angular '|omega'];
    end
    if any(~cellfun(@isempty, regexp(lines, angular, 'once')))
        units{end+1} = 'rad/s';
    end
    if any(~cellfun(@isempty, regexp(lines, '(^|[^a-z])hz([^a-z]|$)|hertz', 'once')))
        units{end+1} = 'Hz';
    end
    double_prime = ['(''''|"|' char(8243) '|' char([8242 8242]) ')'];
    % A minus sign before Z (-Z'', -Z_imag, -Zim) or at the start of a column
    % name that begins with imag (-imag); the hyphen in Z-imag is not a sign.
    negative = ['negative[_ ]z[_ ]double[_ ]prime|(-|minus)[\s_]*z[\s_]*(' double_prime ...
        '|imag|im([^a-z]|$))|(-|minus)\s*im\s*\(?z|(^|[,;\s])-\s*imag'];
    signs = {};
    if any(~cellfun(@isempty, regexp(lines, negative, 'once')))
        signs{end+1} = 'negative_Z_double_prime';
    end
    if any(~cellfun(@isempty, regexp(regexprep(lines, negative, ' '), ...
            ['z[_ ]double[_ ]prime|z\s*(' double_prime '|imag)|im\s*\(?z'], 'once')))
        signs{end+1} = 'signed_Z_double_prime';
    end
end


function [data, units, signs] = read_mat(filename)

    try
        names = who('-file', filename);
    catch err
        error('DRTtools:MalformedMatFile', '"%s" cannot be read as a MAT file: %s', ...
            filename, err.message);
    end
    required = {'freq', 'Z_prime', 'Z_double_prime'};
    missing = setdiff(required, names, 'stable');
    if ~isempty(missing)
        error('DRTtools:MissingMatFields', 'MAT file is missing the variable(s) %s.', ...
            strjoin(missing, ', '));
    end
    meta = intersect({'frequency_unit', 'input_frequency_unit', ...
        'imaginary_convention'}, names);
    try
        S = load(filename, required{:}, meta{:});
    catch err
        error('DRTtools:MalformedMatFile', '"%s" cannot be read as a MAT file: %s', ...
            filename, err.message);
    end
    cols = cellfun(@(n) S.(n), required, 'UniformOutput', false);
    if ~all(cellfun(@(c) (isnumeric(c) || islogical(c)) && isreal(c) && ...
            isvector(c) && numel(c) == numel(S.freq), cols))
        error('DRTtools:MalformedMatFile', ['freq, Z_prime and Z_double_prime ' ...
            'must be real numeric vectors of the same length.']);
    end
    % convert each vector before joining them: concatenation would give all
    % three the integer or single class of one
    data = [double(cols{1}(:)), double(cols{2}(:)), double(cols{3}(:))];
    units = cellfun(@(n) char(S.(n)), intersect(meta, ...
        {'frequency_unit', 'input_frequency_unit'}), 'UniformOutput', false);
    signs = cellfun(@(n) char(S.(n)), intersect(meta, {'imaginary_convention'}), ...
        'UniformOutput', false);
end


function unit = canonical_unit(unit, allow_auto)

    key = lower(strrep(strtrim(char(unit)), ' ', ''));
    if allow_auto && strcmp(key, 'auto')
        unit = 'auto';
    elseif any(strcmp(key, {'hz', 'hertz'}))
        unit = 'Hz';
    elseif any(strcmp(key, {'rad/s', 'rads-1', 'radpersecond'}))
        unit = 'rad/s';
    else
        error('DRTtools:InvalidFrequencyUnit', ...
            'Frequency unit must be ''Hz'', ''rad/s'' or ''auto'', not ''%s''.', char(unit));
    end
end


function convention = canonical_sign(convention, allow_auto)

    key = lower(strtrim(char(convention)));
    names = {'signed_Z_double_prime', 'negative_Z_double_prime'};
    k = find(strcmp(key, lower(names)));
    if allow_auto && strcmp(key, 'auto')
        convention = 'auto';
    elseif ~isempty(k)
        convention = names{k};
    else
        error('DRTtools:InvalidImaginaryConvention', ['Imaginary convention must ' ...
            'be ''signed_Z_double_prime'', ''negative_Z_double_prime'' or ''auto'', ' ...
            'not ''%s''.'], char(convention));
    end
end


function value = resolve(requested, found, default, label)
% The explicit option wins only if the file agrees with it; 'auto' takes the
% file's convention, or the default when the file names none.

    found = unique(found(:)).';
    if numel(found) > 1
        error('DRTtools:ImportConventionConflict', ...
            'The file gives conflicting %s labels: %s.', label, strjoin(found, ' and '));
    end
    if ~strcmp(requested, 'auto')
        if ~isempty(found) && ~strcmp(found{1}, requested)
            error('DRTtools:ImportConventionConflict', ['The %s option ''%s'' ' ...
                'conflicts with the file, which says ''%s''.'], label, requested, found{1});
        end
        value = requested;
    elseif ~isempty(found)
        value = found{1};
    else
        value = default;
    end
end
