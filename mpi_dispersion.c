#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define W0        0.40
#define W1        0.15
#define GAMMA     0.005
#define NORTH_VAL 100.0

/* local layout: row 0 = top ghost, rows 1..local_n = mine,
 * row local_n+1 = bottom ghost                                */
#define IDX(k, j, N) ((size_t)(k) * (N) + (j))

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    if (argc != 3) {
        if (rank == 0)
            fprintf(stderr, "Usage: mpirun -np <P> %s <N> <T>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    int N = atoi(argv[1]);
    int T = atoi(argv[2]);
    if (N < 3 || T < 0 || N < P) {
        if (rank == 0)
            fprintf(stderr, "Error: need N >= 3, T >= 0 and N >= P.\n");
        MPI_Finalize();
        return 1;
    }

    /* split N rows as evenly as possible: first (N % P) ranks get +1 row */
    int base    = N / P;
    int rem     = N % P;
    int local_n = base + (rank < rem ? 1 : 0);
    int r_start = rank * base + (rank < rem ? rank : rem);
    int r_end   = r_start + local_n - 1;

    /* MPI_PROC_NULL: send/recv with it does nothing */
    int up   = (rank == 0)     ? MPI_PROC_NULL : rank - 1;
    int down = (rank == P - 1) ? MPI_PROC_NULL : rank + 1;

    /* update only global rows 1..N-2 (skip North / South boundary rows) */
    int k_lo = (r_start == 0)     ? 2           : 1;
    int k_hi = (r_end   == N - 1) ? local_n - 1 : local_n;

    size_t local_size = (size_t)(local_n + 2) * N;
    double *grid_curr = malloc(local_size * sizeof(double));
    double *grid_next = malloc(local_size * sizeof(double));
    if (grid_curr == NULL || grid_next == NULL) {
        fprintf(stderr, "Rank %d: memory allocation failed.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    for (size_t x = 0; x < local_size; x++) {
        grid_curr[x] = 0.0;
        grid_next[x] = 0.0;
    }
    if (r_start == 0) {                     /* rank 0 owns the North row */
        for (int j = 0; j < N; j++) {
            grid_curr[IDX(1, j, N)] = NORTH_VAL;
            grid_next[IDX(1, j, N)] = NORTH_VAL;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    for (int t = 0; t < T; t++) {
        /* halo exchange:
         * send first row up,  receive bottom ghost from below
         * send last row down, receive top ghost from above     */
        MPI_Sendrecv(&grid_curr[IDX(1, 0, N)],           N, MPI_DOUBLE, up,   0,
                     &grid_curr[IDX(local_n + 1, 0, N)], N, MPI_DOUBLE, down, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&grid_curr[IDX(local_n, 0, N)],     N, MPI_DOUBLE, down, 1,
                     &grid_curr[IDX(0, 0, N)],           N, MPI_DOUBLE, up,   1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        for (int k = k_lo; k <= k_hi; k++) {
            for (int j = 1; j < N - 1; j++) {
                grid_next[IDX(k, j, N)] = (1.0 - GAMMA) * (
                    W0 * grid_curr[IDX(k, j, N)] +
                    W1 * (grid_curr[IDX(k - 1, j, N)] +
                          grid_curr[IDX(k + 1, j, N)] +
                          grid_curr[IDX(k, j - 1, N)] +
                          grid_curr[IDX(k, j + 1, N)])
                );
            }
        }

        double *tmp = grid_curr;
        grid_curr = grid_next;
        grid_next = tmp;
    }

    /* local sum over owned rows only (ghost rows excluded) */
    double local_mass = 0.0;
    for (int k = 1; k <= local_n; k++)
        for (int j = 0; j < N; j++)
            local_mass += grid_curr[IDX(k, j, N)];

    double total_mass = 0.0;
    MPI_Reduce(&local_mass, &total_mass, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    double elapsed = MPI_Wtime() - t_start;

    if (rank == 0) {
        printf("=== MPI ===\n");
        printf("N = %d, T = %d, P = %d\n", N, T, P);
        printf("Total mass M_total = %.6f\n", total_mass);
        printf("Execution time     = %.6f s\n", elapsed);
    }

    free(grid_curr);
    free(grid_next);
    MPI_Finalize();
    return 0;
}
