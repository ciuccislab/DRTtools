function value = check_flag(value, name, identifier)
%CHECK_FLAG Accept a true/false option and return it as a logical scalar.
%   VALUE = CHECK_FLAG(VALUE, NAME, IDENTIFIER) returns logical(VALUE) if
%   VALUE is a scalar true or false, or a real scalar 1 or 0. Anything else
%   (2, 0.5, NaN, text, an array) raises IDENTIFIER with a message that
%   names the option NAME and the value. For inductance = 2 the message
%   points from pyDRTtools induct_used = 2 to DISCARD_INDUCTIVE_ROWS.

    if islogical(value) && isscalar(value)
        return
    end
    if isnumeric(value) && isscalar(value) && isreal(value) && (value == 0 || value == 1)
        value = logical(value);
        return
    end
    if strcmp(name, 'inductance') && isnumeric(value) && isequal(value, 2)
        error(identifier, ['inductance must be true or false (1 or 0); got 2. In ' ...
            'pyDRTtools induct_used = 2 discards the inductive data; here remove those ' ...
            'rows with discard_inductive_rows and fit with inductance = false.']);
    end
    error(identifier, '%s must be true or false (1 or 0); got %s.', name, value_text(value));
end
