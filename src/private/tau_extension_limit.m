function decades = tau_extension_limit()
%TAU_EXTENSION_LIMIT Largest tau_extension per side, in decades.
%   DECADES = TAU_EXTENSION_LIMIT() is the upper bound of the tau_extension
%   of MAKE_TAU_GRID and of CHECK_TAU_GRID. The ext15 grid of the Boundary-20
%   study extends by 1.5 decades, and one decade past the measured window
%   frees a pinned peak (EXTENDED_TAU_GRID). 5 decades is far more than any
%   relaxation the data can resolve, so a larger value is taken for a typing
%   mistake (15 for 1.5).

    decades = 5;
end
