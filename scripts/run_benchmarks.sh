#!/usr/bin/env bash
# Benchmark sweep (spec §8): every benchmark x {prompt alone (baseline), sampler checkpoint} x {yolo, owlv2}.
# The YOLO pass also saves the images (manifest.jsonl, for CountGD or a look by eye) and the CLIP score.
# Results: runs/bench/<benchmark>_<row>_<counter>/metrics.json + records.csv; summarise with
#   python scripts/summarize_benchmarks.py runs/bench
#   CKPT=runs/m_long_rmsprop_sdxl/sampler_step001208.pt bash scripts/run_benchmarks.sh      (from the repo root)
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1
PY=.venv/Scripts/python.exe
CKPT=${CKPT:-runs/m_long_rmsprop_sdxl/sampler_step001208.pt}
OUT=${OUT:-runs/bench}
BENCHES=${BENCHES:-"cococount d2d_small d2d_multi d2d_large"}
COUNTERS=${COUNTERS:-"yolo owlv2"}
SEEDS=${SEEDS:-4}
mkdir -p "$OUT"
LOG=$OUT/driver.log
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
say "start: ckpt $CKPT, benchmarks [$BENCHES], counters [$COUNTERS], $SEEDS seeds"

for b in $BENCHES; do
  for c in $COUNTERS; do
    extra=(); [ "$c" = yolo ] && extra=(--save-images --clip)
    for row in baseline sampler; do
      dir=$OUT/${b}_${row}_$c
      [ -f "$dir/metrics.json" ] && { say "skip $dir (done)"; continue; }
      if [ $row = baseline ]; then src=(--baseline --config "$(dirname "$CKPT")/config.yaml")
      else src=(--ckpt "$CKPT"); fi
      t0=$(date +%s)
      if $PY scripts/evaluate.py "${src[@]}" --benchmark "$b" --seeds "$SEEDS" --counter "$c" "${extra[@]}" \
           --out-dir "$dir" > "$dir.log" 2>&1; then
        acc=$(grep -m1 "image_exact_acc:" "$dir.log" | awk '{print $2}')
        say "done $b $row $c in $(( $(date +%s) - t0 )) s: exact acc $acc"
      else
        say "FAILED $b $row $c (see $dir.log)"
      fi
    done
  done
done
say "all done"
