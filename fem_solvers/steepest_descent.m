% Steepest descent: step along the residual with  alpha = (r, r) / (r, A r).
% Minimises the A-norm of the error along r; guaranteed to converge only for SPD A.
function [x, iters, relres] = steepest_descent(A, b, tol, maxit)
  x = zeros(rows(A), 1);
  r = b;
  nb = norm(b, Inf);
  for iters = 1:maxit
    Ar = A * r;
    alpha = (r' * r) / (r' * Ar);
    x += alpha * r;
    r -= alpha * Ar;
    relres = norm(r, Inf) / nb;
    if relres < tol, return; end
  end
end
