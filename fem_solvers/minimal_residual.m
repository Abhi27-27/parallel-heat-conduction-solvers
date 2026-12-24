% Minimal residual iteration: step along the residual with  alpha = (r, A r) / (A r, A r),
% which minimises ||b - A x|| along r. Octave has no built-in for this one-dimensional
% projection method, so I wrote it directly.
function [x, iters, relres] = minimal_residual(A, b, tol, maxit)
  x = zeros(rows(A), 1);
  r = b;
  nb = norm(b, Inf);
  for iters = 1:maxit
    Ar = A * r;
    alpha = (r' * Ar) / (Ar' * Ar);
    x += alpha * r;
    r -= alpha * Ar;
    relres = norm(r, Inf) / nb;
    if relres < tol, return; end
  end
end
