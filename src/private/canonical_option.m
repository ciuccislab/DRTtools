function [value, note] = canonical_option(name, value)
%CANONICAL_OPTION DRTtools value of an option value spelt as in pyDRTtools.
%   [VALUE, NOTE] = CANONICAL_OPTION(NAME, VALUE) returns the DRTtools value
%   when VALUE is the pyDRTtools spelling of a value of the option NAME, and
%   VALUE unchanged otherwise, so the caller's own check still rejects an
%   unknown value. The entries of the Derivative Order menu ('1st-order',
%   ...), which pyDRTtools accepts too, are mapped as well. Matching is
%   exact. NAME is one of
%
%     rbf_type      'PWL'                    -> 'Piecewise linear'
%                   'Inverse Quadratic'      -> 'Inverse quadratic'
%     penalty_type  '0th order', 'zeroth order', '0th-order' -> '0th-order L2'
%                   '1st order', '1st-order' -> '1st-order L2'
%                   '2nd order', '2nd-order' -> '2nd-order L2'
%     tau_grid      '1/f'                    -> 'reciprocal_frequency'
%                   '1/(2pi f)', '1/(2<pi>f)' -> 'characteristic_time'
%
%   (<pi> is the Greek letter.) A tau_grid struct has its mode field mapped.
%   NOTE is the sentence an error message about NAME adds: "The pyDRTtools
%   spellings ... are accepted too."

    switch name
        case 'rbf_type'
            table = {'PWL', 'Piecewise linear'; 'Inverse Quadratic', 'Inverse quadratic'};
        case 'penalty_type'
            table = {'0th order', '0th-order L2'; 'zeroth order', '0th-order L2'; ...
                '0th-order', '0th-order L2'; '1st order', '1st-order L2'; ...
                '1st-order', '1st-order L2'; '2nd order', '2nd-order L2'; ...
                '2nd-order', '2nd-order L2'};
        case 'tau_grid'
            table = {'1/f', 'reciprocal_frequency'; '1/(2pi f)', 'characteristic_time'; ...
                ['1/(2' char(960) 'f)'], 'characteristic_time'};
        otherwise
            error('DRTtools:UnknownOption', 'No pyDRTtools spellings for option ''%s''.', name);
    end
    if nargout > 1
        spellings = strcat('''', table(:, 1).', '''');
        note = sprintf('The pyDRTtools spellings %s and %s are accepted too.', ...
            strjoin(spellings(1:end-1), ', '), spellings{end});
    end

    if strcmp(name, 'tau_grid') && isstruct(value) && isscalar(value) && isfield(value, 'mode')
        value.mode = canonical_option(name, value.mode);
    elseif (ischar(value) && isrow(value)) || (isstring(value) && isscalar(value))
        index = find(strcmp(table(:, 1), value), 1);
        if ~isempty(index)
            value = table{index, 2};
        end
    end
end
