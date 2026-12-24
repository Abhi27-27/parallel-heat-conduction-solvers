% Compare iterative solvers on one FEM system, in three experiments:
%   raw matrix A, full (dense) storage
%   raw matrix A, sparse storage
%   symmetrised matrix (A + A') / 2, full storage, b unchanged
%
% Solvers: SOR at the optimum omega, steepest descent, minimal residual, CG (pcg) and BiCGSTAB.
% Every solver starts from x = 0. SOR, steepest descent and minimal residual stop when
% ||b - A x||_inf / ||b||_inf < 1e-5; pcg and bicgstab use the same tolerance with their own 2-norm test.
%
% Usage (from this folder):   run_solvers("mesh/mesh3")
% The folder must contain Kmat.txt and Fvec.txt. Results are printed and saved to
% <folder>/solver_results.csv.
function run_solvers(folder)
  tol = 1e-5;
  maxit_stationary = 50000;      % SOR, steepest descent, minimal residual
  maxit_krylov = 10000;          % CG, BiCGSTAB
  out = fopen(fullfile(folder, "solver_results.csv"), "w");
  fprintf(out, "storage,matrix,solver,iterations,time_s,relative_residual,flag\n");

  % name, storage, symmetrise?
  experiments = {"raw", "dense", false;
                 "raw", "sparse", false;
                 "symmetrised", "dense", true};
  for e = 1:rows(experiments)
    [matrix, storage, symmetrise] = experiments{e, :};
    [A, b] = load_fem_system(folder, storage);
    if symmetrise, A = (A + A') / 2; end
    [rho, omega] = jacobi_spectral_radius(A);
    printf("\n%s matrix, %s storage   N = %d, nonzeros = %d, Jacobi rho = %.6f, optimum omega = %.6f\n", ...
           matrix, storage, rows(A), nnz(A), rho, omega);
    printf("  %-18s %10s %12s %12s %6s\n", "solver", "iterations", "time (s)", "rel. resid.", "flag");
    tag = sprintf("%s,%s", storage, matrix);

    tic; [~, it, rr] = sor_solve(A, b, omega, tol, maxit_stationary); t = toc;
    report(out, tag, "SOR (optimum)", it, t, rr, double(rr >= tol));
    tic; [~, it, rr] = steepest_descent(A, b, tol, maxit_stationary); t = toc;
    report(out, tag, "Steepest descent", it, t, rr, double(rr >= tol));
    tic; [~, it, rr] = minimal_residual(A, b, tol, maxit_stationary); t = toc;
    report(out, tag, "Minimal residual", it, t, rr, double(rr >= tol));
    % flag: 0 = converged, 1 = iteration limit reached, 4 = breakdown (see help pcg / bicgstab)
    tic; [~, flag, rr, it] = pcg(A, b, tol, maxit_krylov); t = toc;
    report(out, tag, "CG", it, t, rr, flag);
    tic; [~, flag, rr, it] = bicgstab(A, b, tol, maxit_krylov); t = toc;
    report(out, tag, "BiCGSTAB", it, t, rr, flag);
  end
  fclose(out);
end

function report(out, tag, name, iters, t, relres, flag)
  status = {"", "  (did not converge)", "", "", "  (breakdown)"}{min(flag, 4) + 1};
  printf("  %-18s %10g %12.4f %12.2e %6d%s\n", name, iters, t, relres, flag, status);
  fprintf(out, "%s,%s,%g,%.6f,%.3e,%d\n", tag, name, iters, t, relres, flag);
end
