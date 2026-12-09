% MAKE_GUI_FIGURE Screenshot of the DRTtools window for the manual and the guide.
%   Opens the GUI, imports the synthetic two-RC sample, runs the simple DRT
%   at the start-up settings and writes the window (without the title bar) to
%   figures/faithful/gui.png and ../images/drttools_gui.png. The annotations
%   of gui-guide.tex, gui-overview.tex and gui-settings.tex are placed in
%   fractions of that image, so the window must open at its start-up size;
%   the script checks that the new image has the size of the existing one.
%   Run it from any folder in a MATLAB session with a display.

here = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(fileparts(here)));
addpath(root);
setup_drttools();
targets = {fullfile(here, 'faithful', 'gui.png'), ...
    fullfile(root, 'docs', 'images', 'drttools_gui.png')};
previous = size(imread(targets{1}));

delete(findall(groot, 'Type', 'figure', 'Tag', 'figure1'));
fig = DRTtools;
cleanup = onCleanup(@() delete(fig));
sample = fullfile(root, 'import file samples', 'synthetic', 'quickstart_two_rc.csv');
DRTtools('import_file', fig, [], guidata(fig), sample);
DRTtools('regularization_button_Callback', fig, [], guidata(fig));
figure(fig);
% Windows can keep drawing the buttons that the import enabled in their
% disabled look until they change again; set every enabled control off and
% on once so that it is drawn as it is
enabled = findall(fig, 'Type', 'uicontrol', 'Enable', 'on');
set(enabled, 'Enable', 'off');
drawnow;
set(enabled, 'Enable', 'on');
drawnow;
pause(1);
frame = getframe(fig);
if ~isequal(size(frame.cdata), previous)
    error('make_gui_figure:Size', ['The window gives a %d x %d image, the ' ...
        'annotations expect %d x %d; nothing was written.'], size(frame.cdata, 2), ...
        size(frame.cdata, 1), previous(2), previous(1));
end
for k = 1:numel(targets)
    imwrite(frame.cdata, targets{k});
end
fprintf('Wrote %s and %s\n', targets{:});
