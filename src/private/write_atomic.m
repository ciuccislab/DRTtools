function write_atomic(filename, writer)
%WRITE_ATOMIC Write a text file through a temporary file in the same folder.
%   WRITE_ATOMIC(FILENAME, WRITER) calls WRITER(FID) on a temporary file next
%   to FILENAME and then moves it over FILENAME. A failed write leaves an
%   existing FILENAME untouched and removes the temporary file. FILENAME must
%   be a nonempty character row or string scalar that is not a folder; an
%   existing write-protected FILENAME is refused. Every refusal raises
%   DRTtools:ExportFailed before anything is written.

    if ~((ischar(filename) && isrow(filename)) || ...
            (isstring(filename) && isscalar(filename) && ~ismissing(filename))) || ...
            strlength(filename) == 0
        error('DRTtools:ExportFailed', ...
            'The file name must be a nonempty character row or string scalar.');
    end
    filename = char(filename);
    if isfolder(filename)
        error('DRTtools:ExportFailed', '"%s" is a folder, not a file.', filename);
    end
    if isfile(filename)
        % Windows keeps the read-only attribute apart from the permissions.
        permissions = filePermissions(filename);
        if ~permissions.Writable || (isprop(permissions, 'ReadOnly') && permissions.ReadOnly)
            error('DRTtools:ExportFailed', ...
                '"%s" is write-protected; it was left unchanged.', filename);
        end
    end
    folder = fileparts(filename);
    if isempty(folder)
        folder = pwd;
    elseif ~isfolder(folder)
        % Some runtimes fall back to the system temp directory for a
        % missing folder. Fail before creating or writing any file.
        error('DRTtools:ExportFailed', 'Cannot write in folder "%s": folder does not exist.', folder);
    end
    temporary = [tempname(folder) '.tmp'];
    % UTF-8 is the default on R2026a+; stated for the reader
    [fid, message] = fopen(temporary, 'w', 'n', 'UTF-8');
    if fid < 0
        error('DRTtools:ExportFailed', 'Cannot write in folder "%s": %s', folder, message);
    end
    try
        writer(fid);
        fclose(fid);
        fid = -1;
        [ok, message] = movefile(temporary, filename, 'f');
        if ~ok
            error('DRTtools:ExportFailed', 'Cannot replace "%s": %s', filename, message);
        end
    catch err
        if fid >= 0
            fclose(fid);
        end
        if isfile(temporary)
            delete(temporary);
        end
        rethrow(err);
    end
end
