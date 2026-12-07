function check_progress_fn(progress_fn, identifier)
%CHECK_PROGRESS_FN Refuse a progress_fn option that is not a function handle.
%   CHECK_PROGRESS_FN(PROGRESS_FN, IDENTIFIER) returns when PROGRESS_FN is
%   empty or a function handle, and raises IDENTIFIER with a message that
%   names progress_fn and the value otherwise.

    if ~(isempty(progress_fn) || (isa(progress_fn, 'function_handle') && isscalar(progress_fn)))
        error(identifier, 'progress_fn must be empty or a function handle; got %s.', ...
            value_text(progress_fn));
    end
end
