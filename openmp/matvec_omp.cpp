// Dense matrix-vector product y = A x, parallelised over rows with OpenMP.
// Times N = 50, 500 and 5000 on 1, 2, 4 and 8 threads and prints the speed-up T1 / Tp.
// Each case is timed once, so the times for small N include the cost of starting the threads.
//
// Build:  g++ -O3 -fopenmp -o matvec_omp matvec_omp.cpp
// Run:    ./matvec_omp
#include <omp.h>
#include <cstdio>
#include <vector>

// Each thread takes a block of rows; rows are independent, so no synchronisation is needed.
void matvec(const std::vector<double>& A, const std::vector<double>& x, std::vector<double>& y, int n) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        const double* row = &A[(size_t)i * n];
        for (int j = 0; j < n; j++) sum += row[j] * x[j];
        y[i] = sum;
    }
}

int main() {
    const int sizes[] = {50, 500, 5000};
    const int threads[] = {1, 2, 4, 8};
    printf("%8s %8s %12s %10s\n", "N", "threads", "time (s)", "speed-up");
    for (int n : sizes) {
        std::vector<double> A((size_t)n * n), x(n), y(n);
        for (size_t k = 0; k < A.size(); k++) A[k] = 1.0 / (1.0 + k % 97);     // any fixed values
        for (int j = 0; j < n; j++) x[j] = 1.0 + j % 7;
        double t1 = 0;
        for (int p : threads) {
            omp_set_num_threads(p);
            double t = omp_get_wtime();
            matvec(A, x, y, n);
            t = omp_get_wtime() - t;
            if (p == 1) t1 = t;
            printf("%8d %8d %12.6f %9.2fx\n", n, p, t, t1 / t);
        }
    }
    return 0;
}
