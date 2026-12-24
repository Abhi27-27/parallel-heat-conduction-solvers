// Jacobi, Gauss-Seidel and SOR for  laplacian(u) = sin(xy)  on the unit square.
// u = 0 on the left, bottom and right edges, u = 1 on the top edge.
// Each method starts from u = 0 and stops when ||b - Au|| / ||b|| < 1e-8.
//
// Build:  g++ -O2 -o stationary_solvers stationary_solvers.cpp
// Run:    ./stationary_solvers 0.1 0.1                    (dx, dy)
//         ./stationary_solvers 0.1 0.1 history.csv        also writes the residual after every iteration
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
using namespace std;

struct Grid {
    int nx, ny;            // interior points in x and y
    double cx, cy, diag;   // 1/dx^2, 1/dy^2, 2/dx^2 + 2/dy^2
    vector<double> b;      // right-hand side, with boundary values folded in
    int id(int i, int j) const { return j * nx + i; }
};

// A u = b with A = -(discrete Laplacian): symmetric positive definite, pentadiagonal
Grid build(double dx, double dy) {
    Grid g;
    g.nx = (int)lround(1.0 / dx) - 1;
    g.ny = (int)lround(1.0 / dy) - 1;
    g.cx = 1.0 / (dx * dx);
    g.cy = 1.0 / (dy * dy);
    g.diag = 2 * g.cx + 2 * g.cy;
    g.b.assign(g.nx * g.ny, 0.0);
    for (int j = 0; j < g.ny; j++)
        for (int i = 0; i < g.nx; i++) {
            double x = (i + 1) * dx, y = (j + 1) * dy;
            double v = -sin(x * y);
            if (j == g.ny - 1) v += g.cy * 1.0;   // top boundary u = 1
            g.b[g.id(i, j)] = v;
        }
    return g;
}

// sum of neighbour values times their coefficients (missing neighbours are boundary values, already in b)
double neighbours(const Grid& g, const vector<double>& u, int i, int j) {
    double s = 0;
    if (i > 0) s += g.cx * u[g.id(i - 1, j)];
    if (i < g.nx - 1) s += g.cx * u[g.id(i + 1, j)];
    if (j > 0) s += g.cy * u[g.id(i, j - 1)];
    if (j < g.ny - 1) s += g.cy * u[g.id(i, j + 1)];
    return s;
}

double relative_residual(const Grid& g, const vector<double>& u) {
    double r2 = 0, b2 = 0;
    for (int j = 0; j < g.ny; j++)
        for (int i = 0; i < g.nx; i++) {
            double r = g.b[g.id(i, j)] - (g.diag * u[g.id(i, j)] - neighbours(g, u, i, j));
            r2 += r * r;
            b2 += g.b[g.id(i, j)] * g.b[g.id(i, j)];
        }
    return sqrt(r2 / b2);
}

// method: 0 = Jacobi, 1 = Gauss-Seidel, 2 = SOR with relaxation omega
// If history is given, the relative residual after every iteration is appended to it.
int solve(const Grid& g, int method, double omega, double tol, double& res, vector<double>* history = nullptr) {
    vector<double> u(g.nx * g.ny, 0.0), old;
    for (int it = 1; it <= 1000000; it++) {
        if (method == 0) old = u;
        const vector<double>& src = (method == 0) ? old : u;   // Jacobi reads only old values
        for (int j = 0; j < g.ny; j++)
            for (int i = 0; i < g.nx; i++) {
                double gs = (g.b[g.id(i, j)] + neighbours(g, src, i, j)) / g.diag;
                double& v = u[g.id(i, j)];
                v = (method == 2) ? (1 - omega) * v + omega * gs : gs;
            }
        res = relative_residual(g, u);
        if (history) history->push_back(res);
        if (res < tol) return it;
    }
    return -1;
}

int main(int argc, char** argv) {
    double dx = argc > 1 ? atof(argv[1]) : 0.1, dy = argc > 2 ? atof(argv[2]) : 0.1, tol = 1e-8;
    FILE* hist = argc > 3 ? fopen(argv[3], "w") : nullptr;
    Grid g = build(dx, dy);
    // Jacobi spectral radius for this matrix: the eigenvalues of the 5-point Laplacian are known in closed form
    double rho = (g.cx * cos(M_PI * dx) + g.cy * cos(M_PI * dy)) / (g.cx + g.cy);
    double wopt = 2 / (1 + sqrt(1 - rho * rho));
    printf("dx=%g dy=%g  interior %d x %d = %d unknowns  rho(Jacobi)=%.4f  omega_opt=%.4f\n",
           dx, dy, g.nx, g.ny, g.nx * g.ny, rho, wopt);
    printf("%-16s %8s %12s %14s\n", "method", "omega", "iterations", "final residual");
    if (hist) fprintf(hist, "method,omega,iteration,relative_residual\n");

    struct Run { const char* name; int method; double omega; };
    vector<Run> runs = {{"Jacobi", 0, 1}, {"Gauss-Seidel", 1, 1}, {"SOR", 2, 1.2}, {"SOR", 2, 1.5}, {"SOR", 2, 1.8},
                        {"SOR (optimal)", 2, wopt}};
    for (const Run& r : runs) {
        double res;
        vector<double> history;
        int n = solve(g, r.method, r.omega, tol, res, hist ? &history : nullptr);
        if (r.method == 2) printf("%-16s %8.4f %12d %14.1e\n", r.name, r.omega, n, res);
        else printf("%-16s %8s %12d %14.1e\n", r.name, "-", n, res);
        for (size_t k = 0; k < history.size(); k++) fprintf(hist, "%s,%.4f,%zu,%.6e\n", r.name, r.omega, k + 1, history[k]);
    }
    if (hist) fclose(hist);
    return 0;
}
