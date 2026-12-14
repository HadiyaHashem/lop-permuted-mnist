#!/bin/sh
# Show progress of one experiment. Run from lop/permuted_mnist:  sh repro/check_runs.sh s10
TAG="$1"
[ -n "$TAG" ] || { echo "usage: sh repro/check_runs.sh <tag>"; exit 1; }
for f in runs/${TAG}_*/*.json.log; do
  [ -e "$f" ] || { echo "no logs yet"; break; }
  echo "$f: $(grep -c 'recent accuracy' "$f") tasks done"
done
crashed=$(grep -l Traceback runs/${TAG}_*/*.json.log 2>/dev/null)
[ -z "$crashed" ] && echo "tracebacks: none" || echo "tracebacks in: $crashed"
echo "training processes running: $(ps -axo comm,args | awk '$1 ~ /python/ && /online_expr/' | wc -l)"
