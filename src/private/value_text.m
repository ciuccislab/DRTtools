function text = value_text(value)
%VALUE_TEXT An option value as it appears in an error message.
%   TEXT = VALUE_TEXT(VALUE) is MAT2STR(VALUE) for a small numeric, logical
%   or char matrix, the quoted text of a string scalar, and the size and
%   class otherwise.

    if (isnumeric(value) || islogical(value) || ischar(value)) && ismatrix(value) && numel(value) <= 10
        text = mat2str(value);
    elseif isstring(value) && isscalar(value)
        text = sprintf('"%s"', value);
    else
        text = sprintf('a %s %s', strjoin(string(size(value)), 'x'), class(value));
    end
end
