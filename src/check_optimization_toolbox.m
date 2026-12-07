function previous = check_optimization_toolbox(caller, needed)
%CHECK_OPTIMIZATION_TOOLBOX Error unless the Optimization Toolbox functions can be called.
%   CHECK_OPTIMIZATION_TOOLBOX(CALLER, NEEDED) returns without output when
%   the Optimization Toolbox is licensed and every function named in NEEDED
%   (a cell array of names, e.g. {'optimoptions', 'fminunc'}) is found.
%   Otherwise it raises DRTtools:MissingToolbox. The message names CALLER
%   (what needs the toolbox: the function name, or 'DRTtools' from
%   SETUP_DRTTOOLS) and NEEDED, and says which of three cases holds:
%     not licensed            license('test', 'Optimization_Toolbox') is
%                             false, the functions are found
%     licensed, not installed the license test passes, but the functions
%                             it names are not found (as on an installation
%                             without the toolbox folder)
%     neither                 not licensed, and the functions it names are
%                             not found
%   It ends by naming the functions that need the toolbox and those that do
%   not.
%
%   The functions that call the toolbox (MATLAB's requiredFilesAndProducts
%   lists the Optimization Toolbox for these and the GUI only):
%     FIT_BHT             optimoptions, fminunc
%     FIT_GAUSSIAN_PEAKS  optimoptions, fmincon
%   FIT_DRT, SELECT_LAMBDA_CV, SAMPLE_DRT_POSTERIOR, CHECK_TAU_GRID,
%   READ_EIS_FILE, the exports and the plots need base MATLAB only
%   (lsqnonneg and fzero are part of it). FIT_BHT, FIT_GAUSSIAN_PEAKS and
%   SETUP_DRTTOOLS call this check before they do anything else.
%
%   The check asks a probe, a struct with two function handles:
%     licensed   LICENSED() is true if the toolbox is licensed (default:
%                license('test', 'Optimization_Toolbox'))
%     installed  INSTALLED(NAME) is true if the function NAME is found
%                (default: WHICH(NAME) is not empty)
%   PREVIOUS = CHECK_OPTIMIZATION_TOOLBOX('probe', PROBE) makes PROBE the
%   probe of all later calls, until it is replaced or MATLAB clears the
%   function; PROBE [] restores the default. It returns the probe it
%   replaced ([] for the default). PREVIOUS = CHECK_OPTIMIZATION_TOOLBOX(
%   'probe') returns the probe in use without changing it. The tests use it
%   to check the missing cases without changing the MATLAB path.
%
%   See also SETUP_DRTTOOLS, FIT_BHT, FIT_GAUSSIAN_PEAKS.

    persistent probe
    if strcmp(caller, 'probe')
        previous = probe;
        if nargin > 1
            if ~(isempty(needed) || (isstruct(needed) && isscalar(needed) && ...
                    all(isfield(needed, {'licensed', 'installed'})) && ...
                    isa(needed.licensed, 'function_handle') && ...
                    isa(needed.installed, 'function_handle')))
                error('DRTtools:InvalidOptions', ['The probe must be [] or a ' ...
                    'struct with the function handles licensed and installed.']);
            end
            probe = needed;
        end
        return
    end
    active = probe;
    if isempty(active)
        active = struct('licensed', @() license('test', 'Optimization_Toolbox'), ...
            'installed', @(name) ~isempty(which(name)));
    end

    licensed = logical(active.licensed());
    missing = needed(~cellfun(@(name) logical(active.installed(name)), needed));
    if licensed && isempty(missing)
        return
    end
    names = strjoin(needed, ', ');
    if isscalar(missing)
        found = sprintf('the function %s is not found', missing{1});
    else
        found = sprintf('the functions %s are not found', strjoin(missing, ', '));
    end
    if ~licensed && isempty(missing)
        state = sprintf(['The toolbox is not licensed on this installation ' ...
            '(license(''test'', ''Optimization_Toolbox'') is false).']);
    elseif licensed
        state = sprintf(['The toolbox is licensed, but it is not installed: %s on ' ...
            'the MATLAB path. Install the Optimization Toolbox (Home > Add-Ons), or ' ...
            'add its folder to the path if it is installed.'], found);
    else
        state = sprintf(['The toolbox is not licensed on this installation, and ' ...
            '%s on the MATLAB path.'], found);
    end
    error('DRTtools:MissingToolbox', ['%s needs the Optimization Toolbox (%s). %s ' ...
        'fit_bht and fit_gaussian_peaks (the BHT and peak fits of the GUI) need it; ' ...
        'fit_drt, select_lambda_cv, sample_drt_posterior, the import and the ' ...
        'exports do not.'], caller, names, state);
end
