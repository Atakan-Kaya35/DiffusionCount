#!/usr/bin/env bash
# Long run driver: train in blocks of BLOCK_HOURS, then pause (PAUSE file -> clean stop), score every new checkpoint on
# the selection seeds 200-207 for 2 trained (apple, dog) and 2 held-out (cup, sheep) objects, and resume.
# Stops when training reaches train.steps, or when <run>/STOP exists at the end of a block.
#   bash scripts/long_run.sh            (from the repo root)
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1 HF_HUB_OFFLINE=1
PY=.venv/Scripts/python.exe
NAME=${NAME:-m_long_rmsprop_sdxl}
RUN=runs/$NAME
BLOCK_HOURS=${BLOCK_HOURS:-6}
LOG=${LOG:-runs/long_run.log}
CONFIGS=${CONFIGS:-"--config runs/m_overfit_8seeds_apple_sdxl/config.yaml --config configs/experiments/m_long_rmsprop.yaml"}
say() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }
mkdir -p "$RUN/scored" "${EVAL_DIR:-runs/eval_long}"

block=0
while true; do
  block=$((block + 1))
  resume=(); [ -f "$RUN/sampler_last.pt" ] && resume=(--set "train.resume=$RUN/sampler_last.pt")
  say "block $block: start training ${resume[*]:+(resume)}"
  $PY scripts/train_sampler.py $CONFIGS "${resume[@]}" >> "$RUN.console.log" 2>&1 &
  pid=$!
  end=$(( $(date +%s) + BLOCK_HOURS * 3600 ))
  while kill -0 $pid 2>/dev/null && [ "$(date +%s)" -lt "$end" ]; do sleep 60; done
  if kill -0 $pid 2>/dev/null; then
    say "block $block: pausing"
    touch "$RUN/PAUSE"
  fi
  wait $pid; rc=$?
  last=$(grep -oE "\[ *[0-9]+\]" "$RUN.console.log" | tail -1 | tr -dc 0-9)
  say "block $block: training stopped (exit $rc, last logged step $last)"
  [ $rc -ne 0 ] && { say "training FAILED, see $RUN.console.log"; exit 1; }

  new=()
  for f in "$RUN"/sampler_step*.pt; do
    [ -f "$f" ] || continue
    stem=$(basename "$f" .pt)
    [ -f "$RUN/scored/$stem" ] || new+=("$f")
  done
  if [ ${#new[@]} -gt 0 ]; then
    for obj in ${EVAL_OBJECTS:-apple dog cup sheep}; do
      out=${EVAL_DIR:-runs/eval_long}/block${block}_$obj
      if $PY scripts/eval_counts.py --ckpt "${new[@]}" --object $obj --seeds 200 201 202 203 204 205 206 207 \
           --out $out > $out.log 2>&1; then say "block $block: scored $obj (${#new[@]} checkpoints)"
      else say "block $block: scoring $obj FAILED"; fi
    done
    for f in "${new[@]}"; do touch "$RUN/scored/$(basename "$f" .pt)"; done
  fi

  if grep -q "paused at step" <(tail -5 "$RUN.console.log"); then
    [ -f "$RUN/STOP" ] && { say "STOP file found: not resuming"; exit 0; }
    continue
  fi
  say "training finished"; exit 0
done
