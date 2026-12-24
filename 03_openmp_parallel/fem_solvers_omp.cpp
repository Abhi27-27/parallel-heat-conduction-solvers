// Jacobi and Conjugate Gradient on the FEM matrices from Assignment 2, parallelised with OpenMP.
// A is symmetrised, (A + A^T) / 2, so that CG converges, and stored in CSR format.
// Both solvers start from x = 0 and stop when ||b - A x|| / ||b|| < 1e-5.
// Each solver is timed on 1, 2, 4 and 8 threads; speed-up = T1 / Tp.
//
// Build:  g++ -O3 -fopenmp -o fem_solvers_omp fem_solvers_omp.cpp
// Run:    ./fem_solvers_omp path/to/mesh_folder        (folder with Kmat.txt and Fvec.txt)
#include <omp.h>
#include <cmath>
#include <cstdio>
#include <vector>

#include "fem_system.hpp"

using Vec = std::vector<double>;

// y = A x, one row per loop iteration
void spmv(const CSR& a, const Vec& x, Vec& y) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < a.n; i++) {
        double s = 0.0;
        for (int k = a.row_start[i]; k < a.row_start[i + 1]; k++) s += a.val[k] * x[a.col[k]];
        y[i] = s;
    }
}

double dot(const Vec& u, const Vec& v) {
    double s = 0.0;
    #pragma omp parallel for reduction(+ : s) schedule(static)
    for (size_t i = 0; i < u.size(); i++) s += u[i] * v[i];
    return s;
}

// Jacobi: x_new[i] = (b[i] - sum_{j != i} a_ij x[j]) / a_ii. Every row reads only the old x,
// so the rows can be updated in parallel. The residual norm is accumulated in the same loop.
int jacobi(const CSR& a, const Vec& b, Vec& x, double tol, int maxit) {
    Vec x_new(a.n);
    const double nb = std::sqrt(dot(b, b));
    for (int it = 1; it <= maxit; it++) {
        double r2 = 0.0;
        #pragma omp parallel for reduction(+ : r2) schedule(static)
        for (int i = 0; i < a.n; i++) {
            double s = 0.0;
            for (int k = a.row_start[i]; k < a.row_start[i + 1]; k++) s += a.val[k] * x[a.col[k]];
            const double r = b[i] - s;                 // residual of the current x
            r2 += r * r;
            x_new[i] = x[i] + r / a.diag[i];
        }
        if (std::sqrt(r2) / nb < tol) return it - 1;   // x already satisfied the tolerance
        x.swap(x_new);
    }
    return maxit;
}

// Conjugate Gradient. Each iteration needs one sparse matrix-vector product and two dot
// products; the dot products are OpenMP reductions, which add a synchronisation point each.
int conjugate_gradient(const CSR& a, const Vec& b, Vec& x, double tol, int maxit) {
    Vec r = b, p = b, ap(a.n);
    double rr = dot(r, r);
    const double nb = std::sqrt(dot(b, b));
    for (int it = 1; it <= maxit; it++) {
        spmv(a, p, ap);
        const double alpha = rr / dot(p, ap);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < a.n; i++) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        const double rr_new = dot(r, r);
        if (std::sqrt(rr_new) / nb < tol) return it;
        const double beta = rr_new / rr;
        rr = rr_new;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < a.n; i++) p[i] = r[i] + beta * p[i];
    }
    return maxit;
}

double relative_residual(const CSR& a, const Vec& b, const Vec& x) {
    Vec ax(a.n);
    spmv(a, x, ax);
    double r2 = 0.0;
    for (int i = 0; i < a.n; i++) r2 += (b[i] - ax[i]) * (b[i] - ax[i]);
    return std::sqrt(r2 / dot(b, b));
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("usage: %s mesh_folder\n", argv[0]);
        return 1;
    }
    Vec b;
    CSR a = load_fem_system(argv[1], b, true);
    printf("N = %d, nonzeros = %zu (symmetrised)\n\n", a.n, a.val.size());
    printf("%-8s %8s %11s %12s %10s %12s\n", "solver", "threads", "iterations", "time (s)", "speed-up", "rel. resid.");

    const double tol = 1e-5;
    const int threads[] = {1, 2, 4, 8};
    for (int solver = 0; solver < 2; solver++) {
        double t1 = 0;
        for (int p : threads) {
            omp_set_num_threads(p);
            Vec x(a.n, 0.0);
            double t = omp_get_wtime();
            int it = solver == 0 ? jacobi(a, b, x, tol, 1000000) : conjugate_gradient(a, b, x, tol, 10000);
            t = omp_get_wtime() - t;
            if (p == 1) t1 = t;
            printf("%-8s %8d %11d %12.4f %9.2fx %12.2e\n", solver == 0 ? "Jacobi" : "CG", p, it, t, t1 / t,
                   relative_residual(a, b, x));
        }
    }
    return 0;
}
