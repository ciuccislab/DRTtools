function style = plot_style()
%PLOT_STYLE Colours, line weights, marker and font sizes of every DRTtools plot.

    % Helvetica through the TeX interpreter renders more cleanly on screen
    % than MATLAB's LaTeX fonts.
    style.font_name = 'Helvetica';
    style.tick_font_size = 13;
    style.label_font_size = 15;
    style.legend_font_size = 12;
    style.title_font_size = 11;
    style.axis_line_width = 0.9;
    style.axis_colour = [0.15, 0.15, 0.15];
    style.line_width = 2;
    style.marker = 'o';
    style.marker_size = 5.5;
    style.marker_line_width = 0.9;
    style.data_edge = [0.80, 0.22, 0.13];
    style.data_face = [0.99, 0.84, 0.80];
    style.model = [0.12, 0.12, 0.12];
    style.hilbert = [0.00, 0.42, 0.76];
    style.real_part = [0.00, 0.42, 0.76];
    style.imaginary_part = [0.85, 0.37, 0.01];
    style.credible_band = [0.78, 0.86, 0.95];
    style.residual_band = [0.87, 0.87, 0.87];
    style.reference = [0.45, 0.45, 0.45];
    style.alert = [0.70, 0.10, 0.10];
    % Okabe-Ito palette (safe for colour-vision deficiency), cycled for the
    % Gaussian peaks
    style.peaks = [ ...
        0.90, 0.62, 0.00; ...
        0.34, 0.71, 0.91; ...
        0.00, 0.62, 0.45; ...
        0.80, 0.47, 0.65; ...
        0.84, 0.37, 0.00; ...
        0.00, 0.45, 0.70; ...
        0.94, 0.89, 0.26];
end
