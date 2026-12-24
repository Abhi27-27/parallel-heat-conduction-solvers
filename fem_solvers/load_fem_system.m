% Load the FEM system A x = b written by the mesh-to-FEM pipeline (Kmat.txt and Fvec.txt).
%
%   [A, b] = load_fem_system(folder, storage)      storage = "dense" or "sparse"
%
% Kmat.txt may hold either the full N x N matrix or (row, column, value) triplets, with or
% without a leading size line, and with 0- or 1-based indices. I detect the layout from the
% number of values, so the same function works for every mesh.
function [A, b] = load_fem_system(folder, storage)
  if nargin < 2, storage = "sparse"; end
  b = read_numbers(fullfile(folder, "Fvec.txt"));
  if numel(b) == b(1) + 1 && b(1) == round(b(1)), b = b(2:end); end   % drop a size header
  n = numel(b);

  v = read_numbers(fullfile(folder, "Kmat.txt"));
  m = numel(v);
  if any(m - n*n == [0 1 2])                       % full matrix, possibly after a size line
    A = reshape(v(m - n*n + 1:end), n, n)';        % the file is written row by row
  else
    h = find(mod(m - (0:2), 3) == 0, 1) - 1;       % number of header values before the triplets
    t = reshape(v(h + 1:end), 3, [])';
    if min(t(:, 1)) == 0 || min(t(:, 2)) == 0, t(:, 1:2) += 1; end    % 0-based (C) indices
    A = sparse(t(:, 1), t(:, 2), t(:, 3), n, n);   % repeated entries are summed
  end

  if strcmp(storage, "dense"), A = full(A); else, A = sparse(A); end
end

function v = read_numbers(file)
  fid = fopen(file, "r");
  if fid < 0, error("Cannot open %s", file); end
  v = fscanf(fid, "%f");
  fclose(fid);
end
