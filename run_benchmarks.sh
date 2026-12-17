#!/bin/bash
# Usage: ./run_benchmarks.sh [RUNS]      (default RUNS = 5)

RUNS=${1:-5}
NS=${NS:-"512 1024 2048"}
TS=${TS:-"500 1000"}
PS=${PS:-"1 2 4 8 16"}
OUT=${OUT:-results.csv}

export OMPI_MCA_btl=^tcp          # same machine: use shared memory, not TCP

make all > /dev/null || { echo "Build failed"; exit 1; }

# extract "mass,time" from a program's output
parse() {
    awk '/M_total/ {m = $NF} /Execution time/ {t = $(NF-1)} END {print m "," t}'
}

echo "impl,N,T,P,run,mass,time" > "$OUT"
echo "Started: $(date)   (nproc = $(nproc), RUNS = $RUNS)"
SECONDS=0

# the repetition loop is outermost, so OS noise is spread over all configs
for r in $(seq 1 "$RUNS"); do
    for N in $NS; do
        for T in $TS; do
            echo "seq,$N,$T,1,$r,$(./sequential "$N" "$T" | parse)" >> "$OUT"
            for P in $PS; do
                echo "mpi,$N,$T,$P,$r,$(mpirun --oversubscribe -np "$P" ./mpi_dispersion "$N" "$T" | parse)" >> "$OUT"
                echo "pthread,$N,$T,$P,$r,$(./pthread_dispersion "$N" "$T" "$P" | parse)" >> "$OUT"
            done
            echo "  run $r/$RUNS  N=$N T=$T done   (elapsed ${SECONDS}s)"
        done
    done
done

echo "Finished: $(date)   total ${SECONDS}s  ->  $OUT"
