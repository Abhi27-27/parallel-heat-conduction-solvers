# Parallel Solvers for 2D Heat Conduction

Course project for High Performance Scientific Computing (CD61002), IIT Kharagpur.

I solved steady 2D heat conduction (the Poisson and Laplace equations) with finite differences on structured grids and finite elements on unstructured Gmsh meshes. I then compared iterative solvers, measured the effect of sparse storage, and parallelised the solvers with OpenMP on a shared-memory machine and with MPI on the ParamVidya cluster.

The project has four parts, each building on the one before:

| Part | Question | Method |
|---|---|---|
| 1. Finite differences | How do Jacobi, Gauss-Seidel and SOR converge, and why? | C++ solvers, spectral radius in Octave |
| 2. Finite elements | Which solver works on a real FEM matrix, and what does storage cost? | Octave: SOR, steepest descent, minimal residual, CG, BiCGSTAB |
| 3. OpenMP | How much does shared-memory parallelism help? | C++ with OpenMP, CSR storage |
| 4. MPI | How does a domain-decomposition solver scale on a cluster? | C + MPI, SLURM study on ParamVidya, 1 to 32 processes |

All timings were measured on my AMD Ryzen 7 laptop (Parts 1 and 2), an Ubuntu VirtualBox VM on the same laptop (Part 3) and the ParamVidya cluster (Part 4). The results are also saved as CSV files in [`results/`](results/). A detailed description is in [docs/methodology.md](docs/methodology.md).

---

## Results at a glance

| | Result |
|---|---|
| **Optimal SOR** | Cut iterations up to **28x** vs Jacobi (2,813 → 102) on the finest finite difference grid |
| **Krylov methods** | After symmetrising the FEM matrix, CG converged in **168** iterations vs **9,170** for steepest descent (9,186 nodes) |
| **Sparse storage** | Cut SOR solve time **330x** (35.2 s → 0.11 s) on the 9,186 node mesh, with identical iterations |
| **OpenMP** | **3.4x** speed-up on 4 threads for a 5,000 row matrix-vector product |
| **MPI** | **29.5x** speed-up on 32 cores (**92%** efficiency) for a 961 x 161 grid on ParamVidya |

---

## How it works

```mermaid
flowchart LR
    A[2D heat conduction] --> B[Finite differences: structured grid]
    A --> C[Gmsh quad mesh] --> D[FEM assembly: A x = b]
    B --> E[Jacobi, GS, SOR + spectral radius]
    D --> F[SOR, SD, MR, CG, BiCGSTAB: dense vs sparse]
    F --> G[OpenMP: mat-vec, Jacobi, CG in CSR]
    B --> H[MPI strip decomposition on ParamVidya]
```

| Part | What I do | Code |
|---|---|---|
| 1 | Solve $\nabla^2 u = \sin(xy)$ on three grids with Jacobi, Gauss-Seidel and SOR at four relaxation factors; compute the spectral radius of each iteration matrix | `01_finite_difference/solvers.cpp`, `spectral_radius.m` |
| 2 | Build three Gmsh quad meshes and their FEM systems, then solve each with five iterative solvers, in full and sparse storage, and on the symmetrised matrix | `02_fem_iterative_solvers/` |
| 3 | Parallelise a dense matrix-vector product, and Jacobi and CG on the FEM matrices, with OpenMP | `03_openmp_parallel/` |
| 4 | Adapt the course's MPI Jacobi solver to large grids, then run a strong-scaling study: 4 grids, 1 to 32 processes, 3 repeats each (72 runs) | `04_mpi_domain_decomposition/` |

### The physics

Steady heat conduction with no heat generation is the Laplace equation, $\nabla^2 T = 0$; with a source it becomes the Poisson equation, $\nabla^2 u = f$. Discretising either one gives a large sparse linear system $Au = b$, with one unknown per node. Solving that system is where almost all the computing time goes, so the choice of solver, storage and parallel strategy decides how large a problem is practical.

### Three decisions that matter

- **Spectral radius predicts the cost.** Every stationary method converges at the rate $-\ln\rho(G)$. Grid refinement pushes $\rho$ towards 1, which is why Jacobi slows down so sharply, and why the optimum $\omega$ for SOR matters more on fine grids.
- **The raw FEM matrix is not symmetric.** Applying Dirichlet conditions row by row breaks symmetry, so CG failed and BiCGSTAB broke down. Symmetrising, $\tfrac{1}{2}(A + A^T)$, let both converge. With $b$ unchanged this is a different problem, so I used it only to compare convergence behaviour.
- **Sparse storage changes nothing but the cost.** Iteration counts were identical in both storage modes. The 60x to 330x saving on the largest mesh came entirely from skipping zeros, since about 99.9% of the 9,186 node FEM matrix is zeros.

---

## Results

### Part 1: Finite differences

$\nabla^2 u = \sin(xy)$ on the unit square, $u = 1$ on the top edge and 0 elsewhere, stopping at relative residual $10^{-8}$.

| Grid (unknowns) | Jacobi | Gauss-Seidel | SOR 1.2 | SOR 1.5 | SOR 1.8 | SOR optimal | Jacobi / optimal |
|---|---|---|---|---|---|---|---|
| dx = dy = 0.1 (81) | 326 | 166 | 109 | 44 | 88 | **36** (ω = 1.528) | 9x |
| dx = 0.1, dy = 0.05 (171) | 772 | 392 | 260 | 125 | 93 | **55** (ω = 1.671) | 14x |
| dx = 0.025, dy = 0.1 (351) | 2,813 | 1,410 | 938 | 463 | 115 | **102** (ω = 1.806) | **28x** |

![Convergence](figures/a1_convergence.png)

The spectral radii match theory: $\rho_{GS} = \rho_J^2$ on every grid (for example 0.9511² = 0.9045), and at the optimum $\rho_{SOR} = \omega_{opt} - 1$.

### Part 2: Finite elements and iterative solvers

Laplace equation on the unit square (bottom and left at 0, top and right at 1), unstructured quadrilateral meshes from Gmsh 3.0.6, relative residual $10^{-5}$ from $x_0 = 0$. The FEM systems are assembled by the course programs (`mshtofem.c`, `fem.c`) with bilinear quadrilaterals and 2 x 2 Gauss points.

| Mesh | Size factor | Nodes | Quads | Jacobi $\rho$ | Optimum ω |
|---|---|---|---|---|---|
| 1 | 0.1 | 142 | 121 | 0.943625 | 1.502612 |
| 2 | 0.0312 | 1,340 | 1,275 | 0.994494 | 1.810297 |
| 3 | 0.012 | 9,186 | 9,017 | 0.999198 | 1.923022 |

**Iterations on mesh 3 (9,186 nodes)**

| Solver | Raw matrix | Symmetrised matrix |
|---|---|---|
| SOR (optimum ω) | 212 | 206 |
| Steepest descent | 8,563 | 9,170 |
| Minimal residual | 7,920 | 8,693 |
| CG | did not converge | **168** |
| BiCGSTAB | breakdown | 113.5 |

**Solve time on mesh 3, raw matrix**

| Solver | Full storage | Sparse storage | Speed-up |
|---|---|---|---|
| SOR (optimum ω) | 35.24 s | 0.107 s | **330x** |
| Steepest descent | 162.6 s | 2.56 s | 64x |
| Minimal residual | 152.8 s | 2.36 s | 65x |

![Dense vs sparse](figures/a2_dense_vs_sparse.png)

SOR iterations grow roughly with $\sqrt{N}$, while steepest descent and minimal residual grow roughly with $N$. On mesh 1, times are in milliseconds and dominated by overhead, so I compare by iterations there. The full tables for all three meshes are in [`results/a2_fem_solvers.csv`](results/a2_fem_solvers.csv).

### Part 3: OpenMP

| Dense mat-vec, N | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|
| 50 | 0.000007 s | 0.000358 s | 0.005371 s | 0.003890 s |
| 500 | 0.000212 s | 0.001813 s | 0.001585 s | 0.018617 s |
| 5,000 | 0.029773 s | 0.012876 s (2.31x) | 0.008736 s (**3.41x**) | 0.022476 s (1.32x) |

| FEM solvers, N = 9,186 | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|
| Jacobi | 7.688 s | 2.413 s (3.19x) | 1.177 s (6.53x) | 1.712 s (4.49x) |
| CG | 0.154 s | 0.081 s (1.90x) | 0.037 s (4.16x) | 0.055 s (2.80x) |

![OpenMP speed-up](figures/a3_openmp_speedup.png)

- For N = 50 and 500 the work takes microseconds, while starting and synchronising threads costs milliseconds, so one thread is fastest.
- Jacobi and CG went slightly above 4x on 4 threads. I attribute this to each thread's share of the matrix fitting in cache, and to boost clocks after the single-thread baseline, so I treat those two numbers with caution. The mat-vec result (3.41x) is the cleaner measure.
- Every case slowed down at 8 threads, because 8 threads exceed the cores given to the VM.
- CG scales less well than Jacobi because each iteration has two dot-product reductions, each a synchronisation point. It is still 30x faster in absolute time (0.037 s vs 1.18 s on 4 threads).

### Part 4: MPI on ParamVidya

Jacobi for the Laplace equation on a unit square, split into vertical strips with one per process. One exclusive node (2 x Intel Xeon Gold 6342, 48 cores), fastest of 3 runs. The raw log of all 72 runs, with SLURM job IDs, is in [`results/a4_mpi_timings.csv`](results/a4_mpi_timings.csv).

The course solver stored each process's matrix as a dense array, which would need about 190 GB on one process for 961 x 161. I replaced it with the 5-point stencil it encodes, keeping the same order of floating-point operations, so iterations and results are unchanged. I also read the grid size from the command line, removed the per-iteration print and fixed the 1-process case (an extra column and a wrong left boundary value).

| Processes | 41 x 41 | 161 x 81 | 961 x 41 | 961 x 161 |
|---|---|---|---|---|
| 1 | 0.0386 s | 2.364 s | 145.4 s | 603.7 s |
| 2 | 1.61x | 1.61x | 1.98x | 2.00x |
| 4 | 1.12x | 2.97x | 3.79x | 3.97x |
| 8 | 1.17x | 5.64x | 7.21x | 7.91x |
| 16 | 1.04x | 8.32x | 12.94x | 15.66x |
| 32 | 0.81x | 9.71x | 20.85x | **29.51x** (E = 0.92) |

![MPI speed-up](figures/a4_mpi_speedup.png)

- **Problem size decides the speed-up.** On 41 x 41 one iteration takes 11 to 18 µs whatever the number of processes, so it is almost pure communication. At 32 processes it is slower than serial.
- **Same messages, more work, higher efficiency.** 961 x 41 and 961 x 161 both have 30 columns per process at p = 32 and send the same number of messages, but 961 x 161 does 4x more work per message: efficiency 0.92 vs 0.65.
- **Iterations grow with p.** Within a strip the code updates in place, which is Gauss-Seidel-like, but values at strip edges lag by one iteration. At p = 32 iterations rise by 38.5% (41 x 41), 14.4% (161 x 81) and about 2.8% (961-wide grids), so part of the loss on small grids is numerical, not communication.
- **Same answer.** The centre temperature differs by less than $2 \times 10^{-5}$ between 1 and 32 processes on every grid.

---

## Project structure

```
parallel-heat-conduction-solvers/
│
├── 01_finite_difference/
│   ├── solvers.cpp               Jacobi, Gauss-Seidel and SOR for the Poisson problem
│   └── spectral_radius.m         spectral radius of each iteration matrix (Octave)
│
├── 02_fem_iterative_solvers/
│   ├── run_solvers.m             runs all five solvers in three storage / matrix modes
│   ├── load_fem_system.m         reads Kmat.txt and Fvec.txt
│   ├── jacobi_spectral_radius.m  Jacobi spectral radius and optimum omega
│   ├── sor_solve.m               SOR in matrix form
│   ├── steepest_descent.m
│   ├── minimal_residual.m
│   └── mesh/
│       ├── unit_square.geo       Gmsh geometry for the quad meshes
│       └── make_fem_systems.sh   mesh -> mshtofem.c -> fem.c -> Kmat.txt, Fvec.txt for all three meshes
│
├── 03_openmp_parallel/
│   ├── matvec_omp.cpp            dense matrix-vector product, 1 to 8 threads
│   ├── fem_solvers_omp.cpp       Jacobi and CG on the FEM matrices in CSR format
│   ├── fem_system.hpp            reads the FEM system and builds CSR storage
│   └── Makefile
│
├── 04_mpi_domain_decomposition/
│   ├── jacobi_mpi.c              MPI Jacobi solver (course code, adapted for large grids)
│   ├── speedup_job.sh            SLURM job: one grid on 1 to 32 processes, 3 repeats
│   └── submit_all.sh             compiles the solver and submits the four grids
│
├── results/                      measured results as CSV, one file per part
├── figures/                      charts used in this README
├── make_figures.py               makes the charts from results/
└── docs/methodology.md           detailed method and analysis
```

---

## Quick start

```bash
git clone https://github.com/Abhi27-27/parallel-heat-conduction-solvers.git
cd parallel-heat-conduction-solvers
```

| To... | Run |
|---|---|
| Part 1: run the solvers on one grid | `g++ -O2 -o solvers 01_finite_difference/solvers.cpp` then `./solvers 0.025 0.1` |
| Part 1: spectral radii | in `01_finite_difference/`: `octave --eval "spectral_radius(0.025, 0.1)"` |
| Part 2: build the FEM systems | in `02_fem_iterative_solvers/mesh/`, with `mshtofem.c` and `fem.c` copied there: `bash make_fem_systems.sh` |
| Part 2: compare the FEM solvers | in `02_fem_iterative_solvers/`: `octave --eval 'run_solvers("mesh/mesh3")'` |
| Part 3: OpenMP benchmarks | in `03_openmp_parallel/`: `make`, then `./matvec_omp` and `./fem_solvers_omp ../02_fem_iterative_solvers/mesh/mesh3` |
| Part 4: one run | `mpicc -O3 -o jacobi_mpi jacobi_mpi.c -lm` then `mpirun -np 4 ./jacobi_mpi 961 161` |
| Part 4: scaling study | on ParamVidya, in `04_mpi_domain_decomposition/`: `./submit_all.sh` |
| Remake the charts | `pip install -r requirements.txt` then `python make_figures.py` |

The FEM systems for Parts 2 and 3 are built by the course's mesh-to-FEM programs (`mshtofem.c`, `fem.c`), which were provided by the course and are not included here. I made the meshes in the Gmsh 3.0.6 GUI; `make_fem_systems.sh` builds them from the command line, which gives the same mesh 1 and nearly the same meshes 2 and 3.

---

## Limitations

- **Symmetrised FEM matrix.** Keeping $b$ unchanged makes it a different physical problem; it shows how the solvers behave on an SPD matrix, not the solution of the original problem.
- **Finding ω.** Optimal SOR needs the Jacobi spectral radius, which needs an eigenvalue solve. That cost is not included in the SOR times.
- **Small-case timings.** Times under a millisecond are dominated by overhead and vary between runs, so I compare iterations there.
- **OpenMP in a VM.** Part 3 ran in VirtualBox, so absolute times, the drop at 8 threads and the superlinear Jacobi speed-up partly reflect the VM, not the code alone.
- **Timings depend on the machine.** Rerunning on other hardware gives different times and speed-ups.
- **One-dimensional decomposition.** Strips favour wide grids. A 2D block decomposition would send shorter messages on grids like 161 x 81.
