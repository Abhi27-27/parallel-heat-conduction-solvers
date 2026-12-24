% Spectral radius and convergence rate of Jacobi, Gauss-Seidel and SOR.
% Assembles A, splits it as A = D - E - F, and finds max |eig(G)| for each iteration matrix G.
% Run in Octave or MATLAB:  spectral_radius(0.1, 0.1)
function spectral_radius(dx, dy)
  nx = round(1/dx) - 1; ny = round(1/dy) - 1; cx = 1/dx^2; cy = 1/dy^2;
  Tx = spdiags(ones(nx,1)*[-1 2 -1], -1:1, nx, nx) * cx;
  Ty = spdiags(ones(ny,1)*[-1 2 -1], -1:1, ny, ny) * cy;
  A = full(kron(speye(ny), Tx) + kron(Ty, speye(nx)));   % same node order as stationary_solvers.cpp (x fastest)
  D = diag(diag(A)); E = -tril(A, -1); F = -triu(A, 1);
  rhoJ = max(abs(eig(D \ (E + F))));
  wopt = 2 / (1 + sqrt(1 - rhoJ^2));
  printf("dx=%g dy=%g, n=%d, omega_opt=%.4f\n", dx, dy, nx*ny, wopt);
  printf("%-16s %8s %8s %10s\n", "method", "omega", "rho(G)", "-ln(rho)");
  show("Jacobi", NaN, rhoJ);
  show("Gauss-Seidel", NaN, max(abs(eig((D - E) \ F))));
  for w = [1.2 1.5 1.8 wopt]
    G = (D - w*E) \ (w*F + (1 - w)*D);
    show("SOR", w, max(abs(eig(G))));
  end
end

function show(name, w, rho)
  if isnan(w), ws = "-"; else, ws = sprintf("%.4f", w); end    % Jacobi and GS have no omega
  printf("%-16s %8s %8.4f %10.4f\n", name, ws, rho, -log(rho));
end
