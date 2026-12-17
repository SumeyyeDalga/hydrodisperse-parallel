# HydroDisperse: Parallel 2D Contaminant Dispersion

A 2D stencil simulation of how a contaminant spreads across a lake, written in C in three versions:

| File | Version |
|---|---|
| `sequential.c` | sequential reference |
| `mpi_dispersion.c` | distributed memory (MPI): 1D row-slab decomposition with halo exchange |
| `pthread_dispersion.c` | shared memory (POSIX threads): row partitioning with two barriers per time step |

All three versions produce the same result, and the repository also contains the benchmark script, the analysis script, the measured data and a technical report (`report.pdf`).

This was a homework project for CSE435 Parallel and Distributed Systems (Fall 2026).

## The model

The lake is an N × N grid of concentrations in ppm. In every time step each interior cell is updated from itself and its four neighbours:

```
C_new[i][j] = (1 − γ) · ( W0 · C[i][j] + W1 · (C[i−1][j] + C[i+1][j] + C[i][j−1] + C[i][j+1]) )
```

with `W0 = 0.40`, `W1 = 0.15` and decay `γ = 0.005`. Since `W0 + 4·W1 = 1`, the stencil is stable.

Boundaries are fixed (Dirichlet): the North shore is a source at 100 ppm, and the South, West and East shores are absorbing (0 ppm). The program reports the total mass `M_total`, the sum of all cells, which is used to check that the parallel versions agree with the sequential one.

## Implementation

**Common:** the grid is one contiguous row-major array, and two buffers are used (double buffering). Each step reads `grid_curr`, writes `grid_next` and then swaps the pointers.

**MPI:** each rank owns a contiguous block of rows plus two ghost rows. In every step it first exchanges its border rows with its neighbours using `MPI_Sendrecv` (with `MPI_PROC_NULL` at the edges), then updates its own rows. At the end the partial sums are combined with `MPI_Reduce`.

**Pthreads:** the grid is shared, and the interior rows are split among the threads. Every step is: compute, barrier, thread 0 swaps the pointers, barrier. Each thread sums its own rows into a local variable and adds it to the shared total once, under a mutex.

## Build and run

Requirements (Debian/Ubuntu):

```bash
sudo apt install build-essential openmpi-bin libopenmpi-dev
sudo apt install python3-pandas python3-matplotlib   # only for analyze.py
```

Build:

```bash
make            # builds all three programs
make clean
```

Run:

```bash
./sequential <N> <T>
mpirun -np <P> ./mpi_dispersion <N> <T>
./pthread_dispersion <N> <T> <num_threads>
```

Example (1024 × 1024 grid, 500 steps; times are from one run in the VM):

```
$ ./sequential 1024 500
=== Sequential ===
N = 1024, T = 500
Total mass M_total = 594986.213562
Execution time     = 0.755306 s

$ mpirun -np 4 ./mpi_dispersion 1024 500
=== MPI ===
N = 1024, T = 500, P = 4
Total mass M_total = 594986.213562
Execution time     = 0.401497 s

$ ./pthread_dispersion 1024 500 4
=== Pthreads ===
N = 1024, T = 500, threads = 4
Total mass M_total = 594986.213562
Execution time     = 0.717455 s
```

On a single machine, `export OMPI_MCA_btl=^tcp` silences Open MPI's TCP warnings.

## Benchmarks

```bash
bash run_benchmarks.sh 5                   # every configuration 5 times -> results.csv
python3 analyze.py results.csv 4        # summary.csv and the three plots
```

The measured data is in `results/`. It covers N = 512, 1024, 2048, T = 500, 1000 and P = 1, 2, 4, 8, 16, with every configuration run 5 times (330 runs in total). The reported time is the mean of the three middle values.

Environment: Intel Core i5-1030NG7 (4 physical cores, 6 MB L3), VirtualBox VM with 4 vCPUs, Debian 13, gcc 14.2 `-O3`, Open MPI 5.0.7.

![Speedup](results/plot_speedup.png)

Speedup with 4 processes / threads (T = 500):

| N | MPI | Pthreads |
|---|---|---|
| 512 | **3.19×** | 0.83× |
| 1024 | 1.98× | 1.24× |
| 2048 | 2.05× | **1.65×** |

The main findings:

- **MPI scaled best.** For N = 512 the whole grid fits in the L3 cache, and with 4 processes it reached 3.19×. For larger grids both versions are limited by memory bandwidth, and the speedup stays around 2×.
- **Pthreads was limited by synchronization.** Two barriers per step add up to 1000 barriers for T = 500. Waking up sleeping threads is expensive in a virtual machine (about 0.13 ms per barrier), so for N = 512 the threaded version was slower than the sequential one. MPI avoids this because each rank only waits for its two neighbours, and Open MPI busy-polls instead of sleeping.
- **More workers than cores always hurt.** Beyond P = 4 both versions slowed down.
- **The results agree.** The largest relative difference between the versions is 1.6 × 10⁻¹², caused only by the different order of the floating-point additions.

More details, including the communication volume, cache behaviour and an Amdahl / Karp–Flatt analysis, are in [`report.pdf`](report.pdf).
