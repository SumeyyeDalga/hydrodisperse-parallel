#define _POSIX_C_SOURCE 200809L   /* for clock_gettime */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define W0        0.40
#define W1        0.15
#define GAMMA     0.005
#define NORTH_VAL 100.0

/* row-major index: (i, j) -> i*N + j */
#define IDX(i, j, N) ((size_t)(i) * (N) + (j))

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* t = 0: all cells 0, North row (corners included) = NORTH_VAL */
static void init_grid(double *g, int N)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            g[IDX(i, j, N)] = 0.0;

    for (int j = 0; j < N; j++)
        g[IDX(0, j, N)] = NORTH_VAL;
}

int main(int argc, char *argv[])
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <N> <T>\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]);
    int T = atoi(argv[2]);
    if (N < 3 || T < 0) {
        fprintf(stderr, "Error: N must be >= 3 and T must be >= 0.\n");
        return 1;
    }

    double *grid_curr = malloc((size_t)N * N * sizeof(double));
    double *grid_next = malloc((size_t)N * N * sizeof(double));
    if (grid_curr == NULL || grid_next == NULL) {
        fprintf(stderr, "Error: memory allocation failed.\n");
        return 1;
    }

    /* both buffers need correct boundaries: the loop never writes them */
    init_grid(grid_curr, N);
    init_grid(grid_next, N);

    double t_start = now_sec();

    for (int t = 0; t < T; t++) {
        for (int i = 1; i < N - 1; i++) {
            for (int j = 1; j < N - 1; j++) {
                grid_next[IDX(i, j, N)] = (1.0 - GAMMA) * (
                    W0 * grid_curr[IDX(i, j, N)] +
                    W1 * (grid_curr[IDX(i - 1, j, N)] +
                          grid_curr[IDX(i + 1, j, N)] +
                          grid_curr[IDX(i, j - 1, N)] +
                          grid_curr[IDX(i, j + 1, N)])
                );
            }
        }
        /* double buffering: swap pointers */
        double *tmp = grid_curr;
        grid_curr = grid_next;
        grid_next = tmp;
    }

    /* M_total: sum of all cells of the final state (in grid_curr) */
    double mass = 0.0;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            mass += grid_curr[IDX(i, j, N)];

    double elapsed = now_sec() - t_start;

    printf("=== Sequential ===\n");
    printf("N = %d, T = %d\n", N, T);
    printf("Total mass M_total = %.6f\n", mass);
    printf("Execution time     = %.6f s\n", elapsed);

    free(grid_curr);
    free(grid_next);
    return 0;
}
