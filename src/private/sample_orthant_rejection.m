function [X, proposed] = sample_orthant_rejection(model, count, progress)
%SAMPLE_ORTHANT_REJECTION Draw COUNT independent truncated Gaussian vectors.
%   PROPOSED counts through the proposal that produced the final draw.
%   PROGRESS is [] or a function of (completed draws, count).
    X = zeros(numel(model.scale), count);
    kept = 0;
    proposed = 0;
    misses = 0;
    progress_step = ceil(count/20);
    while kept < count
        batch = min([1024, max(32, count-kept), 65536-misses]);
        [draws, indices] = orthant_proposals(model, batch);
        take = min(numel(indices), count-kept);
        if take == 0
            misses = misses + batch;
            if misses >= 65536
                error('DRTtools:HMCChainStuck', ['The rejection sampler obtained no ' ...
                    'draw in %d consecutive proposals. Use sampler = ''hmc'' or ''auto''.'], misses);
            end
        else
            misses = batch - indices(end);
            X(:, kept+(1:take)) = draws(:, 1:take);
            if ~isempty(progress)
                next = (floor(kept/progress_step)+1)*progress_step;
                for i = next:progress_step:kept+take
                    progress(i, count);
                end
                if kept+take == count && mod(count, progress_step) ~= 0
                    progress(count, count);
                end
            end
            kept = kept + take;
        end
        if kept == count
            proposed = proposed + indices(take);
        else
            proposed = proposed + batch;
        end
    end
end
