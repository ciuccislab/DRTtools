function [freq, Z, cs] = boundary20_case(id)
%BOUNDARY20_CASE Return one spectrum of the Boundary-20 fixtures.
%   [FREQ, Z, CS] = BOUNDARY20_CASE(ID) reads tests/fixtures/boundary20/ID.csv
%   and the matching entry of cases.json, for ID = 'C01' ... 'C20'. FREQ
%   [Hz] and Z [ohm] are columns in the order of the file (descending
%   frequency); Z'' is signed, negative for capacitive data.
%
%   CS fields:
%     id, label, stratum   from cases.json
%     R_inf          true R_inf [ohm]
%     R, tau         true R [ohm] and tau [s] of every RC component (rows)
%     target         1-based index of the target component
%     gap_case       true for C05 ... C17, the fast-gap cases
%     raw            the cases.json entry as decoded
%
%   jsondecode gives components as a struct array when all components have
%   the same fields and as a cell array otherwise; both are accepted.

    folder = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'fixtures', 'boundary20');
    cases = jsondecode(fileread(fullfile(folder, 'cases.json')));
    if ~iscell(cases)
        cases = num2cell(cases);
    end
    ids = cellfun(@(c) c.id, cases, 'UniformOutput', false);
    k = find(strcmp(ids, id));
    if numel(k) ~= 1
        error('DRTtools:UnknownBoundaryCase', 'No Boundary-20 case %s.', id);
    end
    raw = cases{k};

    comp = raw.components;
    if ~iscell(comp)
        comp = num2cell(comp);
    end
    cs = struct('id', raw.id, 'label', raw.label, 'stratum', raw.stratum, ...
        'R_inf', raw.R_inf_ohm, 'R', cellfun(@(c) c.R_ohm, comp(:)), ...
        'tau', cellfun(@(c) c.tau_s, comp(:)), 'target', raw.target_index + 1, ...
        'gap_case', any(strcmp(raw.id, compose('C%02d', 5:17))), 'raw', raw);

    data = readmatrix(fullfile(folder, [id '.csv']));
    freq = data(:, 1);
    Z = complex(data(:, 2), data(:, 3));
end
