function setup_drttools()
%SETUP_DRTTOOLS Add DRTtools to the MATLAB path and check requirements.
%   SETUP_DRTTOOLS adds the DRTtools folder (DRTtools, Contents) and its
%   src folder to the path, so that DRTtools, HELP CONTENTS and the
%   functions are found from any folder. It warns with DRTtools:OldMatlab
%   if MATLAB is older than the tested release. Last it checks with
%   CHECK_OPTIMIZATION_TOOLBOX that the Optimization Toolbox is licensed
%   and that its functions optimoptions, fminunc and fmincon are found; if
%   not, it errors with DRTtools:MissingToolbox, whose message says whether
%   the toolbox is not licensed, licensed but not installed (and which
%   functions are missing), or both. The path is added before the check, so
%   after that error the functions that need no toolbox (FIT_DRT,
%   SELECT_LAMBDA_CV, SAMPLE_DRT_POSTERIOR, the import and the exports)
%   work; FIT_BHT and FIT_GAUSSIAN_PEAKS raise the same error when called.

    root = fileparts(mfilename('fullpath'));
    addpath(root, fullfile(root, 'src'));

    minimum_release = 'R2026a';
    if isMATLABReleaseOlderThan(minimum_release)
        warning('DRTtools:OldMatlab', ...
            'DRTtools is tested on MATLAB %s and later; this is %s.', ...
            minimum_release, ['R' version('-release')]);
    end

    check_optimization_toolbox('DRTtools', {'optimoptions', 'fminunc', 'fmincon'});
end
