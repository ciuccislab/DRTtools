function opts = check_options(opts, defaults, context)
%CHECK_OPTIONS Fill missing option fields with defaults; reject unknown ones.
%   OPTS = CHECK_OPTIONS(OPTS, DEFAULTS, CONTEXT) returns OPTS with every
%   field of the struct DEFAULTS that OPTS lacks set to its default. OPTS may
%   be [] or struct(). A field of OPTS that is not in DEFAULTS raises
%   DRTtools:UnknownOption; CONTEXT (e.g. 'fit_drt') names the caller.

    if isempty(opts)
        opts = struct();
    end
    if ~isstruct(opts) || ~isscalar(opts)
        error('DRTtools:InvalidOptions', '%s: options must be a scalar struct.', context);
    end

    allowed = fieldnames(defaults);
    given = fieldnames(opts);
    unknown = setdiff(given, allowed, 'stable');
    if ~isempty(unknown)
        error('DRTtools:UnknownOption', '%s: unknown option ''%s''. Allowed options: %s.', ...
            context, unknown{1}, strjoin(allowed.', ', '));
    end

    for k = 1:numel(allowed)
        if ~isfield(opts, allowed{k})
            opts.(allowed{k}) = defaults.(allowed{k});
        end
    end
end
