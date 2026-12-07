function value = check_number(value, name, identifier, requirement, valid)
%CHECK_NUMBER Check a numeric option or argument and return it as double.
%   VALUE = CHECK_NUMBER(VALUE, NAME, IDENTIFIER, REQUIREMENT, VALID)
%   returns double(VALUE) when VALUE is a real numeric array of any class
%   (double, single or an integer class) and VALID(double(VALUE)) is true,
%   so that the solvers, which need double, get the value the caller meant.
%   Anything else, a complex value, a logical or text included, raises
%   IDENTIFIER with the message "NAME must be REQUIREMENT; got VALUE.".

    if ~(isnumeric(value) && isreal(value) && valid(double(value)))
        error(identifier, '%s must be %s; got %s.', name, requirement, value_text(value));
    end
    value = double(value);
end
