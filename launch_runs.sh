#!/bin/sh
# Start every run of one experiment in the background, N at a time (default 6),
# one thread each. Run from lop/permuted_mnist:  sh repro/launch_runs.sh s10 6
# Each run logs to runs/<tag>_<variant>/<i>.json.log. Survives closing the
# terminal (nohup), but not sleep or shutdown: keep the machine awake.
TAG="$1"
N="${2:-6}"
[ -n "$TAG" ] || { echo "usage: sh repro/launch_runs.sh <tag> [parallel]"; exit 1; }
ls runs/${TAG}_*/*.json > /dev/null 2>&1 || { echo "no run files: run sh repro/prepare_runs.sh $TAG first"; exit 1; }
nohup sh -c "ls runs/${TAG}_*/*.json | xargs -P $N -I{} sh -c 'OMP_NUM_THREADS=1 python online_expr.py -c {} > {}.log 2>&1'" > "runs/launch_${TAG}.log" 2>&1 &
echo "launched $(ls runs/${TAG}_*/*.json | wc -l) runs, $N at a time (background PID $!)"
