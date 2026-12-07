function text = tex_label(text, unit)
%TEX_LABEL Replace the label macros \minus, \dprime, \prime and \degsign by
%   the characters the TeX interpreter lacks. TEXT is a char array or a
%   cell array of them.
%
%   TEX_LABEL(TEXT, UNIT) first writes the impedance unit UNIT in place of
%   \Omega. UNIT is the ohm or the ohm times an area, as READ_EIS_FILE gives
%   it in INFO.impedance_unit (U+03A9, U+03A9 cm^2, mm^2 or m^2; ohm, Ohm,
%   Omega, the ohm sign, ^2 and a product sign are read too); [] or '' is
%   the ohm, and leaves TEXT as it is. Other units raise
%   DRTtools:InvalidOptions. TEX_LABEL('\Omega', UNIT) is the unit in TeX,
%   '\Omega' or '\Omega cm^{2}'.

    if nargin > 1
        text = strrep(text, '\Omega', unit_tex(unit));
    end
    if iscell(text)
        text = cellfun(@tex_label, text, 'UniformOutput', false);
        return
    end
    text = strrep(text, '\minus', char(8722));
    text = strrep(text, '\dprime', char(8243));
    text = strrep(text, '\prime', char(8242));
    text = strrep(text, '\degsign', char(176));
end


% The impedance unit UNIT in TeX: '\Omega', or '\Omega' and the area.
function tex = unit_tex(unit)

    tex = '\Omega';
    if isempty(unit) && (ischar(unit) || isnumeric(unit) || isstring(unit))
        return
    end
    ohm = char(937);
    if ~((ischar(unit) && isrow(unit)) || (isstring(unit) && isscalar(unit)))
        error('DRTtools:InvalidOptions', ['impedance_unit must be text, ' ...
            'the ohm or the ohm times an area.']);
    end
    s = strrep(char(unit), char(8486), ohm);
    s = regexprep(s, '(?i)\\?(omega|ohms?)', ohm);
    s = regexprep(s, ['[\s*.' char(183) char(8901) ']'], '');
    s = regexprep(s, ['(\^\{2\}|\^2|2|' char(178) ')$'], char(178));
    area = regexp(s, ['^' ohm '((c|m)?m)' char(178) '$'], 'tokens', 'once');
    if ~isempty(area)
        tex = ['\Omega ' area{1} '^{2}'];
    elseif ~strcmp(s, ohm)
        error('DRTtools:InvalidOptions', ['impedance_unit must be the ohm or ' ...
            'the ohm times an area (cm%s, mm%s or m%s), as read_eis_file gives it; ' ...
            'got "%s".'], char(178), char(178), char(178), char(unit));
    end
end
