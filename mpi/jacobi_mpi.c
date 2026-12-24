/*
 * jacobi_mpi.c  --  MPI solver for the 2D Laplace equation on the unit square,
 *                   1D domain decomposition (vertical strips along x).
 *
 * This is the course code (jacobi_domain_decomposition.c) with ONLY the changes
 * needed to time it for large grids. The algorithm, boundary conditions,
 * decomposition, halo exchange, sweep order and convergence test are unchanged,
 * so it takes exactly the same iterations and gives the same answer.
 *
 * Changes w.r.t. the original:
 *   1. Grid size is read from the command line:  mpirun -np P ./jacobi_mpi NX NY
 *      NX, NY = number of GRID POINTS in x and y (e.g. 961 161), i.e.
 *      NUMBER_STEPS_X = NX-1, NUMBER_STEPS_Y = NY-1.
 *   2. The dense (elements x elements) matrix A is replaced by the 5-point
 *      stencil it encodes. The original allocates elements^2 doubles per rank
 *      (e.g. 194 GB for the 961x161 grid on 1 rank) and scans a full dense row
 *      per unknown, which is infeasible for the larger grids. The arithmetic,
 *      including the order of the floating-point operations, is identical.
 *   3. The per-iteration printf is removed (it would dominate the timing);
 *      a single summary line is printed at the end.
 *   4. With 1 process the original allocates one extra column of nodes
 *      (number_nodes_x = steps+2); here 1 process uses steps+1, the same as
 *      jacobi_single_process.c.
 *
 * Note on the method: as in the original, X_old[j] = X[j] is done inside the
 * sweep, so within a subdomain the update is in-place (Gauss-Seidel-like) and
 * only the halo values lag one iteration (Jacobi across subdomains). Hence the
 * iteration count grows slightly with the number of processes.
 *
 * Output (rank 0), one line:
 *   RESULT nx=.. ny=.. np=.. iters=.. time=.. t_per_iter=.. err=.. center=..
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* 1-based local numbering, same as the original p(j,i) */
#define P(j, i) (((j) - 1) * nnx + (i))

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int world_size, world_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    if (argc < 3) {
        if (world_rank == 0)
            fprintf(stderr, "usage: mpirun -np P %s NX NY [tol]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    const int NX = atoi(argv[1]), NY = atoi(argv[2]);
    const double global_error_max = (argc > 3) ? atof(argv[3]) : 1e-8;

    const double DOMAIN_LENGTH_X = 1., DOMAIN_LENGTH_Y = 1.;
    int NUMBER_STEPS_X = NX - 1;
    int NUMBER_STEPS_Y = NY - 1;

    double STEP_SIZE_X = DOMAIN_LENGTH_X / NUMBER_STEPS_X;
    double STEP_SIZE_Y = DOMAIN_LENGTH_Y / NUMBER_STEPS_Y;
    double COEFF_X = 1.0 / (STEP_SIZE_X * STEP_SIZE_X);
    double COEFF_Y = 1.0 / (STEP_SIZE_Y * STEP_SIZE_Y);
    double DIAG = -2 * (COEFF_X + COEFF_Y);

    if (NUMBER_STEPS_X < world_size) {
        if (world_rank == 0)
            fprintf(stderr, "need at least one x-step per process\n");
        MPI_Finalize();
        return 1;
    }

    /* load balancing in x (same as original) */
    int rem = NUMBER_STEPS_X % world_size;
    int number_steps_process_x = NUMBER_STEPS_X / world_size;
    if (world_rank < rem) number_steps_process_x++;

    /* local node counts incl. overlap/ghost columns (same as original) */
    int nnx = number_steps_process_x + 1;
    int nny = NUMBER_STEPS_Y + 1;
    if (world_size == 1)
        ; /* change 4: no extra column for a single process */
    else if (world_rank == 0 || world_rank == world_size - 1)
        nnx++;
    else
        nnx += 2;

    int elements = nnx * nny;
    int i, j;
    double *B = (double *)calloc(elements + 1, sizeof(double));
    double *X = (double *)calloc(elements + 1, sizeof(double));

    /* right-hand side / boundary values, set in the same order as the original */
    if (world_rank == 0)
        for (j = 1; j <= nny; j++) { B[P(j, 1)] = 1.0; B[P(j, nnx)] = 0.0; }
    if (world_rank == world_size - 1)
        for (j = 1; j <= nny; j++) { B[P(j, nnx)] = 0.0; if (world_size > 1) B[P(j, 1)] = 0.0; }
    for (i = 1; i <= nnx; i++) B[P(1, i)] = 1.0;    /* bottom */
    for (i = 1; i <= nnx; i++) B[P(nny, i)] = 0.0;  /* top    */
    /* (interior ranks' ghost columns start at 0, as in the original) */

    double *Send_to_R = (double *)malloc((nny + 1) * sizeof(double));
    double *Send_to_L = (double *)malloc((nny + 1) * sizeof(double));
    double *Receive_from_L = (double *)calloc(nny + 1, sizeof(double));
    double *Receive_from_R = (double *)calloc(nny + 1, sizeof(double));

    long long NUMBER_ITERATION_MAX = 1000000000;
    long long k;
    double row_error, local_error, global_error = 0.0, sum;

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    for (k = 1; k <= NUMBER_ITERATION_MAX; k++) {
        /* pack */
        if (world_rank != world_size - 1)
            for (j = 1; j <= nny; j++) Send_to_R[j] = X[P(j, nnx - 2)];
        if (world_rank != 0)
            for (j = 1; j <= nny; j++) Send_to_L[j] = X[P(j, 3)];

        /* halo exchange: identical even/odd blocking pattern to the original */
        if (world_rank % 2 == 0) {
            if (world_rank != world_size - 1)
                MPI_Send(Send_to_R, nny, MPI_DOUBLE, world_rank + 1, 100, MPI_COMM_WORLD);
        } else
            MPI_Recv(Receive_from_L, nny, MPI_DOUBLE, world_rank - 1, 100, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        if (world_rank % 2 == 1) {
            if (world_rank != world_size - 1)
                MPI_Send(Send_to_R, nny, MPI_DOUBLE, world_rank + 1, 200, MPI_COMM_WORLD);
        } else if (world_rank != 0)
            MPI_Recv(Receive_from_L, nny, MPI_DOUBLE, world_rank - 1, 200, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        if (world_rank % 2 == 0) {
            if (world_rank != 0)
                MPI_Send(Send_to_L, nny, MPI_DOUBLE, world_rank - 1, 300, MPI_COMM_WORLD);
        } else if (world_rank != world_size - 1)
            MPI_Recv(Receive_from_R, nny, MPI_DOUBLE, world_rank + 1, 300, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        if (world_rank % 2 == 1)
            MPI_Send(Send_to_L, nny, MPI_DOUBLE, world_rank - 1, 400, MPI_COMM_WORLD);
        else if (world_rank != world_size - 1)
            MPI_Recv(Receive_from_R, nny, MPI_DOUBLE, world_rank + 1, 400, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        /* unpack into ghost columns */
        if (world_rank != 0)
            for (j = 2; j <= nny - 1; j++) B[P(j, 1)] = Receive_from_L[j];
        if (world_rank != world_size - 1)
            for (j = 2; j <= nny - 1; j++) B[P(j, nnx)] = Receive_from_R[j];

        /* sweep in the original element order: rows j, then columns i.
           Fixed nodes (outer rows, first/last local column) have A_jj = 1, so X = B. */
        local_error = 0.0;
        /* fixed node (A_jj = 1): X = B.  Updates are in-place, as X_old[j] = X[j]
           in the original. */
#define FIXED_NODE(e) do { int e_ = (e); row_error = fabs(B[e_] - X[e_]); \
            local_error = (row_error > local_error) ? row_error : local_error; \
            X[e_] = B[e_]; } while (0)
        for (j = 1; j <= nny; j++) {
            if (j == 1 || j == nny) {               /* bottom / top rows: all fixed */
                for (i = 1; i <= nnx; i++) FIXED_NODE(P(j, i));
                continue;
            }
            FIXED_NODE(P(j, 1));                    /* left boundary or ghost */
            const double *S = &X[P(j - 1, 0)], *C = &X[P(j, 0)], *N = &X[P(j + 1, 0)];
            double *W = &X[P(j, 0)];
            const double *Bj = &B[P(j, 0)];
            for (i = 2; i <= nnx - 1; i++) {
                /* same summation order as the dense row: S, W, E, N */
                sum = 0.0;
                sum = sum + COEFF_Y * S[i];
                sum = sum + COEFF_X * C[i - 1];
                sum = sum + COEFF_X * C[i + 1];
                sum = sum + COEFF_Y * N[i];
                double xnew = (Bj[i] - sum) / DIAG;
                row_error = fabs(xnew - C[i]);
                if (row_error > local_error) local_error = row_error;
                W[i] = xnew;
            }
            FIXED_NODE(P(j, nnx));                  /* right boundary or ghost */
        }

        MPI_Barrier(MPI_COMM_WORLD);   /* kept from the original */
        MPI_Allreduce(&local_error, &global_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (global_error <= global_error_max) break;
    }

    double elapsed_time = MPI_Wtime() - start_time;
    if (k > NUMBER_ITERATION_MAX) k = NUMBER_ITERATION_MAX;

    /* value at the domain centre, as a check that every P gives the same answer */
    int first_global; /* global x-node index of local column 1 */
    {
        int s = 0, q;
        for (q = 0; q < world_rank; q++) s += NUMBER_STEPS_X / world_size + (q < rem ? 1 : 0);
        first_global = (world_rank == 0) ? 0 : s - 1;
    }
    int gx = NUMBER_STEPS_X / 2, gy = NUMBER_STEPS_Y / 2;
    double centre = -1e300, centre_g;
    int li = gx - first_global + 1;
    if (li >= 2 && li <= nnx - 1) centre = X[P(gy + 1, li)];
    else if (world_size == 1 || (world_rank == 0 && li == 1)) centre = X[P(gy + 1, li)];
    MPI_Reduce(&centre, &centre_g, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double tmax;
    MPI_Reduce(&elapsed_time, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (world_rank == 0)
        printf("RESULT nx=%d ny=%d np=%d iters=%lld time=%.6f t_per_iter=%.3e err=%.3e centre=%.10f\n",
               NX, NY, world_size, k, tmax, tmax / k, global_error, centre_g);

    MPI_Finalize();
    return 0;
}
