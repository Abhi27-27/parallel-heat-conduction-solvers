"""Makes the README charts from the results in results/metrics/ and saves them to results/figures/.

    python make_figures.py
"""
import csv
from collections import defaultdict
from statistics import median
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS, FIGURES = ROOT / "results" / "metrics", ROOT / "results" / "figures"
BLUE, ORANGE, PURPLE, GREY, INK = "#257de0", "#f47230", "#8e5bd6", "#b5b5b5", "#191919"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
                     "axes.titlelocation": "left", "axes.titleweight": "bold", "text.color": INK, "axes.labelcolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666", "figure.dpi": 150, "savefig.bbox": "tight"})


def read(name):
    with open(RESULTS / name) as f:
        return list(csv.DictReader(f))


def tidy(ax):
    ax.grid(color="#ececec")
    ax.set_axisbelow(True)


def plot_fdm_convergence():
    """Residual history of every method on the finest grid (case iii, 351 unknowns)."""
    history = defaultdict(list)
    for r in read("fdm_residual_history.csv"):
        history[(r["method"], float(r["omega"]))].append(float(r["relative_residual"]))
    style = {"Jacobi": (GREY, "-"), "Gauss-Seidel": (INK, "-"), "SOR (optimal)": (ORANGE, "-")}
    sor_dashes = iter([":", "-.", "--"])          # fixed relaxation factors 1.2, 1.5, 1.8
    fig, ax = plt.subplots(figsize=(7, 4))
    for (method, omega), res in history.items():
        colour, ls = style.get(method) or (BLUE, next(sor_dashes))
        label = f"SOR, ω = {omega:.1f}" if method == "SOR" else (f"SOR, optimal ω = {omega:.3f}" if "optimal" in method else method)
        ax.semilogy(range(1, len(res) + 1), res, color=colour, ls=ls, lw=2 if ls == "-" else 1.5, label=f"{label} ({len(res)})")
    ax.axhline(1e-8, color="#999999", lw=1, ls="--")
    ax.set(title="Finite differences, dx = 0.025, dy = 0.1", xlabel="Iteration", ylabel="‖b − Au‖ / ‖b‖", xscale="log")
    ax.legend(frameon=False, fontsize=9, title="Method (iterations)", title_fontsize=9)
    tidy(ax)
    fig.savefig(FIGURES / "fdm_convergence.png")
    plt.close(fig)


def plot_dense_vs_sparse():
    """Solve time on the 9,186-node mesh, full vs sparse storage, for the three converging solvers."""
    rows = [r for r in read("fem_solver_comparison.csv") if r["mesh"] == "3" and r["matrix"] == "raw" and r["status"] == "converged"]
    solvers = ["SOR (optimum)", "Steepest descent", "Minimal residual"]
    t = {(r["storage"], r["solver"]): float(r["time_s"]) for r in rows}
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for k, (storage, colour) in enumerate((("dense", GREY), ("sparse", BLUE))):
        y = [i + (0.2 if k == 0 else -0.2) for i in range(len(solvers))]
        values = [t[(storage, s)] for s in solvers]
        ax.barh(y, values, height=0.38, color=colour, label="full storage" if storage == "dense" else "sparse storage")
        for yi, v in zip(y, values):
            ax.text(v * 1.15, yi, f"{v:.2f} s" if v < 10 else f"{v:.0f} s", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(solvers)), solvers)
    ax.invert_yaxis()
    ax.set(xscale="log", xlim=(0.05, 1000), xlabel="Solve time (s, log scale)", title="FEM mesh with 9,186 nodes, same iterations")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.08), ncol=2)
    tidy(ax)
    fig.savefig(FIGURES / "dense_vs_sparse.png")
    plt.close(fig)


def plot_openmp_speedup():
    """OpenMP speed-up vs threads for the largest case of each benchmark."""
    rows = read("openmp_speedup.csv")
    cases = (("matvec", "5000", "Dense mat-vec, N = 5,000", BLUE), ("jacobi", "9186", "Jacobi, N = 9,186", ORANGE),
             ("cg", "9186", "CG, N = 9,186", PURPLE))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    threads = [1, 2, 4, 8]
    ax.plot(threads, threads, "--", color="#999999", lw=1, label="ideal")
    for bench, n, label, colour in cases:
        runs = defaultdict(list)
        for r in rows:
            if r["benchmark"] == bench and r["N"] == n:
                runs[int(r["threads"])].append(float(r["speedup"]))
        s = [median(runs[p]) for p in threads]
        print(f"{label:<26} " + "  ".join(f"{p} threads: {v:.2f}x" for p, v in zip(threads, s)))
        ax.plot(threads, s, marker="o", ms=6, lw=2, color=colour, label=label)
    ax.set(xlabel="OpenMP threads", ylabel="Speed-up  T1 / Tp", title="OpenMP speed-up (Ubuntu VM on a Ryzen 7 laptop)")
    ax.set_xticks(threads)
    ax.legend(frameon=False, fontsize=9)
    tidy(ax)
    fig.savefig(FIGURES / "openmp_speedup.png")
    plt.close(fig)


def plot_mpi_scaling():
    """MPI speed-up and parallel efficiency vs processes, from the raw cluster log (3 repeats per case).
    I use the fastest repeat of each case to suppress timing noise."""
    times = defaultdict(lambda: defaultdict(list))
    for r in read("mpi_timings.csv"):
        times[f"{r['nx']}x{r['ny']}"][int(r["np"])].append(float(r["time_s"]))
    best = {g: {p: min(v) for p, v in t.items()} for g, t in times.items()}
    procs = sorted(best["41x41"])
    colours = {"961x161": BLUE, "961x41": PURPLE, "161x81": ORANGE, "41x41": GREY}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    a.plot(procs, procs, "--", color="#999999", lw=1, label="ideal")
    for grid, colour in colours.items():
        s = [best[grid][1] / best[grid][p] for p in procs]
        a.plot(procs, s, marker="o", ms=6, lw=2, color=colour, label=grid.replace("x", " × "))
        b.plot(procs, [si / p for si, p in zip(s, procs)], marker="o", ms=6, lw=2, color=colour)
        print(f"{grid:<8} " + "  ".join(f"p={p}: {si:.2f}x" for p, si in zip(procs, s)))
    a.set(xscale="log", yscale="log", xlabel="MPI processes", ylabel="Speed-up  T1 / Tp", title="Speed-up on ParamVidya")
    a.set_yticks([0.5, 1, 2, 4, 8, 16, 32], ["0.5", "1", "2", "4", "8", "16", "32"])
    b.set(xscale="log", ylim=(0, 1.05), xlabel="MPI processes", ylabel="Efficiency  S / p", title="Parallel efficiency")
    for ax in (a, b):
        ax.set_xticks(procs, [str(p) for p in procs])
        ax.minorticks_off()
        tidy(ax)
    a.legend(frameon=False, title="Grid", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "mpi_scaling.png")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_fdm_convergence()
    plot_dense_vs_sparse()
    plot_openmp_speedup()
    plot_mpi_scaling()
    print("saved results/figures/")
