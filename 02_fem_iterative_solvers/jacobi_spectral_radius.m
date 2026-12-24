% Spectral radius of the Jacobi iteration matrix  J = D^-1 (D - A),  and the optimum SOR factor
%   omega = 2 / (1 + sqrt(1 - rho^2)).
% A dense eigenvalue solve is used for small systems, and eigs (largest magnitude) for large ones.
function [rho, omega] = jacobi_spectral_radius(A)
  n = rows(A);
  d = full(diag(A));
  J = speye(n) - spdiags(1 ./ d, 0, n, n) * sparse(A);
  if n <= 2000
    rho = max(abs(eig(full(J))));
  else
    opts.tol = 1e-10; opts.maxit = 3000;
    rho = abs(eigs(J, 1, "lm", opts));
  end
  omega = 2 / (1 + sqrt(1 - rho^2));
end
