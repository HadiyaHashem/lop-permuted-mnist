#!/bin/sh
# Turn the configs of one experiment into seeded run files.
# Run from lop/permuted_mnist:  sh repro/prepare_runs.sh s10
# Creates runs/<tag>_<variant>/<i>.json (one per seed) and data/<tag>/<variant>/0/.
set -e
TAG="$1"
[ -n "$TAG" ] || { echo "usage: sh repro/prepare_runs.sh <tag>   (s10, abl4 or abl6)"; exit 1; }
ls repro/configs/${TAG}_*.json > /dev/null 2>&1 || { echo "no configs for $TAG: run python repro/make_configs.py first"; exit 1; }
[ ! -e temp_cfg ] || { echo "temp_cfg/ exists: move or delete it first"; exit 1; }
mkdir -p runs
for f in repro/configs/${TAG}_*.json; do
  name=$(basename "$f" .json)
  variant=${name#${TAG}_}
  [ ! -e "runs/$name" ] || { echo "runs/$name exists: delete it to regenerate"; exit 1; }
  python multi_param_expr.py -c "$f" > /dev/null 2>&1 || true
  sleep 1
  [ -d temp_cfg ] || { echo "multi_param_expr.py produced no temp_cfg for $f"; exit 1; }
  mv temp_cfg "runs/$name"
  mkdir -p "data/$TAG/$variant/0"
  python repro/add_seeds.py "runs/$name"
done
echo "run files: $(ls runs/${TAG}_*/*.json | wc -l)"
