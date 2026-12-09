function report_progress(progress_fn, done, total, message)
%REPORT_PROGRESS Pass DONE of TOTAL steps to an optional progress_fn.
%   PROGRESS_FN(DONE, TOTAL, MESSAGE) is called at every 1/20 of TOTAL and
%   at the end, so at most about 20 times per run. A return value of true
%   cancels the run with DRTtools:OperationCancelled. An empty PROGRESS_FN
%   does nothing.

    if isempty(progress_fn) || (mod(done, ceil(total/20)) ~= 0 && done ~= total)
        return
    end
    if progress_fn(done, total, message)
        error('DRTtools:OperationCancelled', 'The run was cancelled.');
    end
end
