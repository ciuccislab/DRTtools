function make_sample_formats()
%MAKE_SAMPLE_FORMATS Write every sample spectrum as .txt, .csv and .mat.
%   MAKE_SAMPLE_FORMATS reads each original sample in 'import file samples'
%   and writes the formats it lacks, under the original's base name:
%     text files/<name>.txt   tab-separated, no header
%     csv files/<name>.csv    comma-separated, no header
%     mat files/<name>.mat    column vectors freq, Z_prime, Z_double_prime
%   Values are written with up to 15 significant digits, so each copy reads
%   back exactly as the original (checked here). Original files are never
%   overwritten.

    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root, 'src'));
    folder = fullfile(root, 'import file samples');
    originals = { ...
        fullfile('synthetic', 'quickstart_two_rc.csv'); ...
        fullfile('text files', 'LIB_data.txt'); ...
        fullfile('text files', 'LIB_data_2.txt'); ...
        fullfile('text files', 'zarc_data.txt'); ...
        fullfile('text files', 'negami_data.txt'); ...
        fullfile('csv files', 'data_LIB.csv'); ...
        fullfile('csv files', 'data_ZARC.csv')};
    targets = {'text files', '.txt', sprintf('\t'); 'csv files', '.csv', ','; 'mat files', '.mat', ''};

    for k = 1:numel(originals)
        source = fullfile(folder, originals{k});
        [freq, Z] = read_eis_file(source);
        [~, name, source_ext] = fileparts(source);
        for t = 1:size(targets, 1)
            target = fullfile(folder, targets{t, 1}, [name targets{t, 2}]);
            if strcmp(targets{t, 2}, source_ext) && ~contains(originals{k}, 'synthetic')
                continue
            end
            if isfile(target)
                % an original (e.g. mat files/LIB_data.mat) or an earlier copy
                [f_old, Z_old] = read_eis_file(target);
                assert(isequal(f_old, freq) && isequal(Z_old, Z), ...
                    '%s exists and differs from %s.', target, source);
                continue
            end
            if strcmp(targets{t, 2}, '.mat')
                Z_prime = real(Z);
                Z_double_prime = imag(Z);
                save(target, 'freq', 'Z_prime', 'Z_double_prime');
            else
                rows = [freq, real(Z), imag(Z)].';
                fid = fopen(target, 'w');
                fprintf(fid, ['%.15g' targets{t, 3} '%.15g' targets{t, 3} '%.15g\n'], rows);
                fclose(fid);
            end
            [f_new, Z_new] = read_eis_file(target);
            assert(isequal(f_new, freq) && isequal(Z_new, Z), ...
                '%s does not read back as %s.', target, source);
            fprintf('wrote %s\n', erase(target, [folder filesep]));
        end
    end
end
