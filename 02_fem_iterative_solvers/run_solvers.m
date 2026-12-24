% Compare iterative solvers on one FEM system, in three parts:
%   Part 1  raw matrix A, full (dense) storage
%   Part 2  raw matrix A, sparse storage
%   Part 3  symmetrised matrix (A + A') / 2, full storage, b unchanged
%
% Solvers: SOR at the optimum omega, steepest descent, minimal residual, CG (pcg) and BiCGSTAB.
% Every solver starts from x = 0. SOR, steepest descent and minimal residual stop when
% ||b - A x||_inf / ||b||_inf < 1e-5; pcg and bicgstab use the same tolerance with their own 2-norm test.
%
% Usage (from this folder):   run_solvers("path/to/mesh_folder")
%                             run_solvers("path/to/mesh_folder", [2 3])   only some parts
% The folder must contain Kmat.txt and Fvec.txt. Results are printed and saved to
% <folder>/solver_results.csv.
function run_solvers(folder, which_parts)
  if nargin < 2, which_parts = 1:3; end
  tol = 1e-5;
  maxit_stationary = 50000;      % SOR, steepest descent, minimal residual
  maxit_krylov = 10000;          % CG, BiCGSTAB
  name = "solver_results.csv";
  if !isequal(which_parts, 1:3), name = sprintf("solver_results_part%s.csv", sprintf("%d", which_parts)); end
  out = fopen(fullfile(folder, name), "w");
  fprintf(out, "part,solver,iterations,time_s,relative_residual,flag\n");

  parts = {"raw, full storage", "dense", false;
           "raw, sparse storage", "sparse", false;
           "symmetrised, full storage", "dense", true};
  for p = which_parts
    [A, b] = load_fem_system(folder, parts{p, 2});
    if parts{p, 3}, A = (A + A') / 2; end
    [rho, omega] = jacobi_spectral_radius(A);
    printf("\nPart %d: %s   N = %d, nonzeros = %d, Jacobi rho = %.6f, optimum omega = %.6f\n", ...
           p, parts{p, 1}, rows(A), nnz(A), rho, omega);
    printf("  %-18s %10s %12s %12s %6s\n", "solver", "iterations", "time (s)", "rel. resid.", "flag");

    tic; [~, it, rr] = sor_solve(A, b, omega, tol, maxit_stationary); t = toc;
    report(out, p, "SOR (optimum)", it, t, rr, double(rr >= tol));
    tic; [~, it, rr] = steepest_descent(A, b, tol, maxit_stationary); t = toc;
    report(out, p, "Steepest descent", it, t, rr, double(rr >= tol));
    tic; [~, it, rr] = minimal_residual(A, b, tol, maxit_stationary); t = toc;
    report(out, p, "Minimal residual", it, t, rr, double(rr >= tol));
    % flag: 0 = converged, 1 = iteration limit reached, 4 = breakdown (see help pcg / bicgstab)
    tic; [~, flag, rr, it] = pcg(A, b, tol, maxit_krylov); t = toc;
    report(out, p, "CG", it, t, rr, flag);
    tic; [~, flag, rr, it] = bicgstab(A, b, tol, maxit_krylov); t = toc;
    report(out, p, "BiCGSTAB", it, t, rr, flag);
  end
  fclose(out);
end

function report(out, part, name, iters, t, relres, flag)
  status = {"", "  (did not converge)", "", "", "  (breakdown)"}{min(flag, 4) + 1};
  printf("  %-18s %10g %12.4f %12.2e %6d%s\n", name, iters, t, relres, flag, status);
  fprintf(out, "%d,%s,%g,%.6f,%.3e,%d\n", part, name, iters, t, relres, flag);
end
