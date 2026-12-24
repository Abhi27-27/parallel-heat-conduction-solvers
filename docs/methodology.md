# Methodology

This document describes each study in more detail than the [README](../README.md): the equations, the discretisation, the solvers, how the timings were taken and what the results mean.

---

## 1. Finite differences and stationary methods

### Problem

$$\nabla^2 u = \sin(xy), \quad 0 \le x, y \le 1, \qquad u(0,y) = u(x,0) = u(1,y) = 0, \quad u(x,1) = 1$$

### Discretisation

The standard 5-point stencil on a uniform grid gives, at each interior node,

$$\frac{u_{i-1,j} - 2u_{i,j} + u_{i+1,j}}{\Delta x^2} + \frac{u_{i,j-1} - 2u_{i,j} + u_{i,j+1}}{\Delta y^2} = \sin(x_i y_j)$$

I write it as $Au = b$ with $A$ the negative discrete Laplacian, which is symmetric positive definite and pentadiagonal (diagonal $2/\Delta x^2 + 2/\Delta y^2$, off-diagonals $-1/\Delta x^2$ and $-1/\Delta y^2$). Known boundary values are moved into $b$.

| Case | Δx | Δy | Interior grid | Unknowns |
|---|---|---|---|---|
| (i) | 0.1 | 0.1 | 9 x 9 | 81 |
| (ii) | 0.1 | 0.05 | 9 x 19 | 171 |
| (iii) | 0.025 | 0.1 | 39 x 9 | 351 |

### Iteration matrices

Splitting $A = D - E - F$ (diagonal, strictly lower, strictly upper), each method is $x^{(k+1)} = Gx^{(k)} + c$ with

| Method | Iteration matrix $G$ |
|---|---|
| Jacobi | $D^{-1}(E + F)$ |
| Gauss-Seidel | $(D - E)^{-1}F$ |
| SOR | $(D - \omega E)^{-1}\left[\omega F + (1 - \omega)D\right]$ |

The error falls by a factor $\rho(G)$ per iteration, so the asymptotic convergence rate is $\tau = -\ln\rho(G)$ and the number of iterations to reduce the error by a factor $\epsilon$ is about $\ln\epsilon / \ln\rho$.

For the 5-point Laplacian the Jacobi eigenvalues are known in closed form, and the largest is

$$\rho_J = \frac{\cos(\pi\Delta x)/\Delta x^2 + \cos(\pi\Delta y)/\Delta y^2}{1/\Delta x^2 + 1/\Delta y^2}$$

Since $A$ is consistently ordered, $\rho_{GS} = \rho_J^2$, and the optimum relaxation factor is

$$\omega_{opt} = \frac{2}{1 + \sqrt{1 - \rho_J^2}}, \qquad \rho_{SOR}(\omega_{opt}) = \omega_{opt} - 1$$

### Implementation

- `stationary_solvers.cpp` applies the stencil directly without assembling $A$. Jacobi reads only the previous iterate; Gauss-Seidel and SOR update in place, in natural (x fastest) order.
- Each method starts from $u = 0$ and stops when $\|b - Au\|_2 / \|b\|_2 < 10^{-8}$.
- `spectral_radius.m` assembles $A$, forms each iteration matrix and computes $\max|\lambda|$ with a dense eigenvalue solver, as an independent check of the closed form.

### Results

| Case | $\rho_J$ | $\rho_{GS}$ | $\omega_{opt}$ | Jacobi | GS | SOR(1.2) | SOR(1.5) | SOR(1.8) | SOR($\omega_{opt}$) |
|---|---|---|---|---|---|---|---|---|---|
| (i) | 0.9511 | 0.9045 | 1.5279 | 326 | 166 | 109 | 44 | 88 | 36 |
| (ii) | 0.9804 | 0.9611 | 1.6706 | 772 | 392 | 260 | 125 | 93 | 55 |
| (iii) | 0.9942 | 0.9885 | 1.8061 | 2,813 | 1,410 | 938 | 463 | 115 | 102 |

- The ranking Jacobi < GS < SOR < SOR($\omega_{opt}$) holds on every grid, and GS always needs almost exactly half the Jacobi iterations, as $\rho_{GS} = \rho_J^2$ predicts.
- Refining the grid pushes $\rho$ towards 1. Case (iii) has the finest spacing (Δx = 0.025), so Jacobi needs 2,813 iterations. SOR at $\omega_{opt}$ is affected far less, so the advantage grows from 9x to 28x.
- $\omega_{opt}$ shifts with the grid (1.53, 1.67, 1.81). A fixed ω = 1.5 is close to optimal for (i) but poor for (iii), where it needs 4.5 times the optimal iterations.
- SOR with ω = 1.8 in case (i) is above the optimum, where $\rho_{SOR} = \omega - 1 = 0.8$ exactly; overshooting ω is penalised less than undershooting.

## 2. Finite elements and Krylov methods

### Problem and mesh

Laplace equation on the unit square with $T = 0$ on the bottom and left edges and $T = 1$ on the top and right. I meshed the square with unstructured quadrilaterals in Gmsh 3.0.6 (Mesh → 1D, 2D, Recombine 2D) at three size factors, using four points with element size 1.0 so that the size factor sets the element size directly.

| Mesh | Size factor | Quad elements | Nodes |
|---|---|---|---|
| 1 | 0.1 | 121 | 142 |
| 2 | 0.0312 | 1,275 | 1,340 |
| 3 | 0.012 | 9,017 | 9,186 |

The course programs turn each mesh into a linear system: `mshtofem.c` extracts nodes and elements, and `fem.c` assembles bilinear quadrilateral elements with 2 x 2 Gauss quadrature and writes the full matrix (`Kmat.txt`, one value per line) and the load vector (`Fvec.txt`). `mesh/make_fem_systems.sh` runs this chain from the command line.

`fem.c` applies each Dirichlet condition by replacing the boundary node's row with the identity row and setting $b_i$ to the boundary value. The matching columns are not cleared, so $A$ is not symmetric: interior rows still couple to boundary nodes.

### Solvers

All solvers start from $x_0 = 0$ and stop at relative residual $10^{-5}$ ($\|b - Ax\|_\infty / \|b\|_\infty$ for SOR, SD and MR; Octave's own test for `pcg` and `bicgstab`), with a limit of 50,000 iterations for SOR, SD and MR and 10,000 for CG and BiCGSTAB.

| Solver | Update | Requirement |
|---|---|---|
| SOR | $(D/\omega + L)\,\delta = r$, $x \leftarrow x + \delta$ | convergence depends on $\rho$ |
| Steepest descent | $x \leftarrow x + \alpha r$, $\alpha = (r, r)/(r, Ar)$ | SPD |
| Minimal residual | $x \leftarrow x + \alpha r$, $\alpha = (r, Ar)/(Ar, Ar)$ | positive definite symmetric part |
| CG | Octave `pcg` | SPD |
| BiCGSTAB | Octave `bicgstab` | nonsingular |

- SOR is written in matrix form: each iteration is one product $Ax$ and one forward substitution with the lower triangular $M = D/\omega + L$. The optimum ω comes from the Jacobi spectral radius, computed with a dense eigenvalue solver for small systems and `eigs` for the largest.
- Steepest descent and minimal residual are both one-dimensional projections along the residual. They differ only in what they minimise: the A-norm of the error, or the 2-norm of the residual. Octave has no built-in for minimal residual, so I wrote both directly.

### Three experiments

1. **Raw matrix, full storage.** $A$ stored as a dense $N \times N$ array.
2. **Raw matrix, sparse storage.** Same solvers, $A$ in Octave's compressed sparse format.
3. **Symmetrised matrix, full storage.** $A \leftarrow \tfrac{1}{2}(A + A^T)$, with $b$ unchanged, to test CG and BiCGSTAB on an SPD matrix.

### Results

| Mesh | Jacobi $\rho$ (raw) | ω (raw) | Jacobi $\rho$ (sym.) | ω (sym.) |
|---|---|---|---|---|
| 1 | 0.943625 | 1.502612 | 0.961094 | 1.567125 |
| 2 | 0.994494 | 1.810297 | 0.995228 | 1.822193 |
| 3 | 0.999198 | 1.923022 | 0.999242 | 1.925044 |

**Iterations**

| Solver | Raw, mesh 1 / 2 / 3 | Symmetrised, mesh 1 / 2 / 3 |
|---|---|---|
| SOR (optimum) | 26 / 81 / 212 | 31 / 86 / 206 |
| Steepest descent | 172 / 1,307 / 8,563 | 282 / 1,528 / 9,170 |
| Minimal residual | 148 / 1,203 / 7,920 | 273 / 1,450 / 8,693 |
| CG | did not converge | 30 / 72 / 168 |
| BiCGSTAB | breakdown (flag 4) | 19 / 48.5 / 113.5 |

BiCGSTAB reports half iterations because each iteration has two half-steps and it can converge after the first.

**Time on mesh 3 (s)**

| Solver | Raw, full | Raw, sparse | Symmetrised, full |
|---|---|---|---|
| SOR (optimum) | 35.24 | 0.107 | 33.89 |
| Steepest descent | 162.6 | 2.560 | 175.5 |
| Minimal residual | 152.8 | 2.358 | 170.8 |
| CG | 190.6 (no convergence) | 3.835 (no convergence) | 3.253 |
| BiCGSTAB | 0.059 (breakdown) | 0.002 (breakdown) | 4.416 |

### Analysis

- **Scaling with N.** For SD and MR the iteration count grows roughly in proportion to N (148 → 1,203 → 7,920 for MR), consistent with a condition number that grows like $h^{-2}$. SOR at $\omega_{opt}$ grows roughly with $\sqrt{N}$, because its rate depends on $\sqrt{1 - \rho_J}$ rather than $1 - \rho_J$.
- **Symmetry.** CG relies on the A-orthogonality of its search directions, which holds only for symmetric $A$, so it stagnates on the raw matrix. BiCGSTAB broke down on its first step. After symmetrising, CG needed 168 iterations on mesh 3, against 9,170 for steepest descent: CG's error falls with $\sqrt{\kappa}$ rather than $\kappa$.
- **Storage.** Each node of a quad mesh couples to about 9 nodes, so mesh 3 has about 0.1% nonzeros. Dense storage makes every product cost $N^2$ operations; sparse storage makes it cost about $9N$. Iteration counts were identical in both modes, and the speed-up on mesh 3 was 64x for SD, 65x for MR and 330x for SOR. SOR gains the most, probably because its dense forward substitution is also $O(N^2)$ and runs slower per operation than a dense matrix-vector product.
- **Small meshes.** On mesh 1, every solve takes about a millisecond, so the times mostly measure overhead. Iterations are the only reliable comparison at that size.

## 3. OpenMP

### Setup

Ubuntu in a VirtualBox VM on the same Ryzen 7 laptop, compiled with `g++ -O3 -fopenmp`. Times use `omp_get_wtime()`, and the speed-up is $S_p = T_1 / T_p$ for 1, 2, 4 and 8 threads.

### Dense matrix-vector product

Rows are independent, so the outer loop is split across threads with `#pragma omp parallel for` and no synchronisation inside the loop. The matrix is stored row-major so each thread streams through contiguous memory.

| N | 2 threads | 4 threads | 8 threads |
|---|---|---|---|
| 50 | 0.02x | 0.001x | 0.002x |
| 500 | 0.12x | 0.13x | 0.01x |
| 5,000 | 2.31x | 3.41x | 1.32x |

At N = 5,000 the matrix is 200 MB, so the product is limited by memory bandwidth, and 3.41x on 4 threads is close to what the memory system allows. For small N the whole product takes microseconds, less than the cost of starting a parallel region.

### Jacobi and CG on the FEM matrices

The FEM matrices from the FEM study are symmetrised and stored in CSR (row pointers, column indices, values). Both solvers stop at relative residual $10^{-5}$.

- **Jacobi.** Each row update reads only the previous iterate, so all rows are updated in parallel. The residual norm is accumulated in the same loop with `reduction(+:r2)`.
- **CG.** Each iteration has one sparse matrix-vector product, three vector updates and two dot products. The dot products use `reduction(+:sum)`, and each is a point where all threads must wait.

| N = 9,186 | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|
| Jacobi | 7.688 s | 3.19x | 6.53x | 4.49x |
| CG | 0.154 s | 1.90x | 4.16x | 2.80x |

- At N = 142 thread overhead dominates; at N = 1,340 and 9,186 computation dominates.
- Speed-ups above 4x on 4 threads are possible here because each thread's part of the matrix and vectors fits better in its cache, and because the CPU may boost differently after the single-thread run. These figures are therefore an upper bound, not a typical result.
- All cases slow down at 8 threads, which exceeds the virtual cores of the VM, so threads are time-sliced.
- CG has lower parallel efficiency than Jacobi because of its reductions, but needs far fewer iterations and is about 30x faster in absolute time.

## 4. MPI domain decomposition

### Problem and solver

$$\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} = 0, \qquad T(0, y) = T(x, 0) = 1, \quad T(1, y) = T(x, 1) = 0$$

on a uniform $n_x \times n_y$ grid, solved by Jacobi from $T = 0$ until the largest change over one sweep is at most $10^{-8}$. The solver (`jacobi_mpi.c`, C and MPI) splits the $n_x - 1$ intervals in x into p vertical strips as evenly as possible; the first $(n_x - 1) \bmod p$ processes take one extra. Each process stores only its strip plus one ghost column on each inner side.

### Changes to the course solver

The course code (`jacobi_domain_decomposition.c`) could not run the large grids, so I changed it as follows, without changing the algorithm, decomposition, halo exchange, sweep order or stopping test:

1. **Grid size from the command line** (`mpirun -np p ./jacobi_mpi NX NY`, with NX and NY the numbers of grid points), instead of a fixed 100 x 100.
2. **Stencil instead of a dense matrix.** The original stored each process's matrix as a dense (nodes x nodes) array and scanned a full row per unknown. On one process that is $8(n_x n_y)^2$ bytes, about 190 GB for 961 x 161, and the work per iteration would grow like $(n_x n_y / p)^2$, giving a misleading super-linear speed-up. I apply the 5-point stencil directly, summing the neighbours in the same order (south, west, east, north), so the floating-point results are identical. Memory per process is now proportional to $n_x n_y / p$.
3. **No print every iteration.** At about 350,000 iterations it would dominate the measured time; one summary line is printed at the end.
4. **1-process fix.** With one process the original allocated an extra column and set the left wall to 0 instead of 1. Since the 1-process run is $T_1$ for every speed-up, this matters.

Per iteration, each process:

1. exchanges its edge columns with its left and right neighbours (`MPI_Send` and `MPI_Recv`; even ranks send first, which avoids deadlock);
2. sweeps its strip row by row, updating in place;
3. joins an `MPI_Barrier` and an `MPI_Allreduce` (MAX) to get the global change for the stopping test.

### Experiment

- **Cluster:** ParamVidya, partition `cpu`, one exclusive node per job (2 x Intel Xeon Gold 6342, 24 cores each, 2.8 GHz), Open MPI 4.1.4, `mpicc -O3`, `mpirun -np p --bind-to core` through SLURM.
- **Runs:** 4 grids x p = 1, 2, 4, 8, 16, 32 x 3 repeats = 72 runs, all completed (`speedup_job.sh`, one SLURM job per grid, submitted by `submit_all.sh`). The raw log is `results/metrics/mpi_timings.csv`.
- **Timing:** `MPI_Wtime` around the iteration loop, maximum over ranks; I take the fastest repeat. Repeats agreed within 2% (5% for 41 x 41), except one 161 x 81 serial run that was 17% slower and is excluded by taking the fastest.
- **Metrics:** $S(p) = T_1 / T_p$ against the 1-process run of the same code, and $E(p) = S(p)/p$.

| Grid | Points | Columns per process at p = 2 / 8 / 32 | Halo message (values) |
|---|---|---|---|
| 41 x 41 | 1,681 | 20 / 5 / 1.25 | 41 |
| 161 x 81 | 13,041 | 80 / 20 / 5 | 81 |
| 961 x 41 | 39,401 | 480 / 120 / 30 | 41 |
| 961 x 161 | 154,721 | 480 / 120 / 30 | 161 |

### Results

| p | 41 x 41 | 161 x 81 | 961 x 41 | 961 x 161 |
|---|---|---|---|---|
| 1 | 0.0386 s | 2.364 s | 145.4 s | 603.7 s |
| 2 | 1.61x (0.81) | 1.61x (0.80) | 1.98x (0.99) | 2.00x (1.00) |
| 4 | 1.12x (0.28) | 2.97x (0.74) | 3.79x (0.95) | 3.97x (0.99) |
| 8 | 1.17x (0.15) | 5.64x (0.71) | 7.21x (0.90) | 7.91x (0.99) |
| 16 | 1.04x (0.07) | 8.32x (0.52) | 12.94x (0.81) | 15.66x (0.98) |
| 32 | 0.81x (0.03) | 9.71x (0.30) | 20.85x (0.65) | 29.51x (0.92) |

Speed-up, with efficiency in brackets.

| p | 41 x 41 | 161 x 81 | 961 x 41 | 961 x 161 |
|---|---|---|---|---|
| 1 | 2,117 | 17,511 | 348,723 | 356,494 |
| 32 | 2,932 (+38.5%) | 20,039 (+14.4%) | 358,751 (+2.9%) | 366,481 (+2.8%) |

Iterations to convergence.

### Analysis

- **Computation vs communication.** Per iteration, a process computes on about $n_x n_y / p$ nodes but always pays a fixed cost: two halo messages, a barrier and a global reduction. On 41 x 41, one iteration takes 11 to 18 µs whatever p is, so it is almost all communication and synchronisation; at p = 32 a process owns only 1 or 2 columns, and the run is slower than serial.
- **Work per message.** 961 x 41 and 961 x 161 have the same number of columns per process and the same number of messages. 961 x 161 does 4x more work per message, so its efficiency at p = 32 is 0.92 against 0.65.
- **Strip decomposition favours wide grids.** 161 x 81 has only 5 columns per process at p = 32, and its speed-up flattens after p = 16 (8.32 → 9.71). A 2D block decomposition would keep messages shorter on such grids.
- **Convergence changes with p.** The in-place update makes the sweep Gauss-Seidel-like inside each strip, but ghost values come from the previous iteration, so each strip boundary behaves like a Jacobi boundary. More strips means more iterations. Per iteration, the speed-up at p = 32 is 1.13, 11.1, 21.5 and 30.3 for the four grids, so on small grids part of the loss is numerical, not communication.
- **Correctness.** The centre temperature differs by less than $2 \times 10^{-5}$ between p = 1 and p = 32 on every grid (0.49952 vs 0.49950 on 961 x 161), consistent with the $10^{-8}$ stopping tolerance.
- **Hardware.** At p = 32 the processes span both sockets of the node, and 961 x 161 still keeps 92% efficiency, so memory traffic between sockets is not a bottleneck at this size.

## 5. Terminology

| Term | Meaning |
|---|---|
| Poisson / Laplace equation | $\nabla^2 u = f$ / $\nabla^2 u = 0$; steady heat conduction with / without a heat source |
| Stationary method | Iteration $x_{k+1} = Gx_k + c$ with a fixed matrix $G$ (Jacobi, Gauss-Seidel, SOR) |
| Spectral radius $\rho$ | Largest eigenvalue magnitude of the iteration matrix; the error shrinks by about $\rho$ per iteration |
| SOR | Successive over-relaxation: Gauss-Seidel with each update scaled by ω |
| Krylov method | Builds the solution from $b, Ab, A^2b, \dots$ (CG, BiCGSTAB) |
| SPD | Symmetric positive definite |
| Condition number $\kappa$ | Ratio of largest to smallest eigenvalue; larger means slower convergence |
| CSR | Compressed sparse row storage: values, column indices and row start positions |
| Speed-up | $T_1 / T_p$, serial time over parallel time |
| Parallel efficiency | Speed-up divided by the number of processes or threads |
| Strong scaling | Fixed problem size, increasing number of processes |
| Domain decomposition | Splitting the grid into parts that are solved by different processes |
| Halo (ghost) cells | Copies of a neighbour's edge values, exchanged every iteration |
| Reduction | Combining a value across all threads or processes (sum, max) |
