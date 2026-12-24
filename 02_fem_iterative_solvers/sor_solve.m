% Successive over-relaxation in matrix form.
%   M x_{k+1} = M x_k + (b - A x_k),   M = D / omega + L   (L = strictly lower part of A)
% M is lower triangular, so each step is one matrix-vector product and one forward substitution.
% The same code runs on dense and sparse A; only the storage changes.
function [x, iters, relres] = sor_solve(A, b, omega, tol, maxit)
  n = rows(A);
  if issparse(A)
    M = tril(A, -1) + spdiags(diag(A) / omega, 0, n, n);
  else
    M = tril(A, -1) + diag(diag(A) / omega);
  end
  M = matrix_type(M, "lower");       % tell Octave to use forward substitution
  x = zeros(n, 1);
  nb = norm(b, Inf);
  for iters = 1:maxit
    r = b - A * x;
    relres = norm(r, Inf) / nb;
    if relres < tol, iters -= 1; return; end
    x += M \ r;
  end
  relres = norm(b - A * x, Inf) / nb;
end
