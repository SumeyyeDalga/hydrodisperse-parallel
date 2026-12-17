#define _POSIX_C_SOURCE 200809L   /* for clock_gettime and pthread_barrier_t */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <pthread.h>

#define W0        0.40
#define W1        0.15
#define GAMMA     0.005
#define NORTH_VAL 100.0

#define IDX(i, j, N) ((size_t)(i) * (N) + (j))

/* shared by all threads */
static int N, T, K;
static double *grid_curr, *grid_next;
static pthread_barrier_t barrier;
static pthread_mutex_t   mass_lock = PTHREAD_MUTEX_INITIALIZER;
static double total_mass = 0.0;

/* private to each thread */
typedef struct {
    int id;
    int row_lo;
    int row_hi;
} thread_arg_t;

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void init_grid(double *g)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            g[IDX(i, j, N)] = 0.0;
    for (int j = 0; j < N; j++)
        g[IDX(0, j, N)] = NORTH_VAL;
}

static void *worker(void *p)
{
    thread_arg_t *a = (thread_arg_t *)p;

    for (int t = 0; t < T; t++) {
        for (int i = a->row_lo; i <= a->row_hi; i++) {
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

        /* barrier 1: everyone finished step t */
        pthread_barrier_wait(&barrier);

        if (a->id == 0) {
            double *tmp = grid_curr;
            grid_curr = grid_next;
            grid_next = tmp;
        }

        /* barrier 2: everyone sees the swapped pointers */
        pthread_barrier_wait(&barrier);
    }

    /* partial sum; thread 0 adds the North row, last thread the South row */
    double my_mass = 0.0;
    int lo = (a->id == 0)     ? 0     : a->row_lo;
    int hi = (a->id == K - 1) ? N - 1 : a->row_hi;
    for (int i = lo; i <= hi; i++)
        for (int j = 0; j < N; j++)
            my_mass += grid_curr[IDX(i, j, N)];

    pthread_mutex_lock(&mass_lock);
    total_mass += my_mass;
    pthread_mutex_unlock(&mass_lock);

    return NULL;
}

int main(int argc, char *argv[])
{
    if (argc != 4) {
        fprintf(stderr, "Usage: %s <N> <T> <num_threads>\n", argv[0]);
        return 1;
    }
    N = atoi(argv[1]);
    T = atoi(argv[2]);
    K = atoi(argv[3]);
    if (N < 3 || T < 0 || K < 1 || K > N - 2) {
        fprintf(stderr, "Error: need N >= 3, T >= 0 and 1 <= num_threads <= N-2.\n");
        return 1;
    }

    grid_curr = malloc((size_t)N * N * sizeof(double));
    grid_next = malloc((size_t)N * N * sizeof(double));
    if (grid_curr == NULL || grid_next == NULL) {
        fprintf(stderr, "Error: memory allocation failed.\n");
        return 1;
    }
    init_grid(grid_curr);
    init_grid(grid_next);

    /* split interior rows 1..N-2 as evenly as possible */
    int M    = N - 2;
    int base = M / K;
    int rem  = M % K;

    pthread_t    *threads = malloc(K * sizeof(pthread_t));
    thread_arg_t *args    = malloc(K * sizeof(thread_arg_t));
    if (threads == NULL || args == NULL) {
        fprintf(stderr, "Error: memory allocation failed.\n");
        return 1;
    }
    for (int k = 0; k < K; k++) {
        int count = base + (k < rem ? 1 : 0);
        int start = 1 + k * base + (k < rem ? k : rem);
        args[k].id     = k;
        args[k].row_lo = start;
        args[k].row_hi = start + count - 1;
    }

    pthread_barrier_init(&barrier, NULL, K);

    double t_start = now_sec();

    for (int k = 0; k < K; k++)
        pthread_create(&threads[k], NULL, worker, &args[k]);
    for (int k = 0; k < K; k++)
        pthread_join(threads[k], NULL);

    double elapsed = now_sec() - t_start;

    printf("=== Pthreads ===\n");
    printf("N = %d, T = %d, threads = %d\n", N, T, K);
    printf("Total mass M_total = %.6f\n", total_mass);
    printf("Execution time     = %.6f s\n", elapsed);

    pthread_barrier_destroy(&barrier);
    pthread_mutex_destroy(&mass_lock);
    free(threads);
    free(args);
    free(grid_curr);
    free(grid_next);
    return 0;
}
