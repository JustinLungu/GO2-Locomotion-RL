#!/usr/bin/env bash
# Queue of stairs experiments, in three stages. Every job is its own Python process, so GPU memory is freed in between.
#   1) train every run (~11 min each)   2) videos of every run   3) evaluation at 0.5 / 0.75 / 1.0 m/s   + summary table
# Usage (from the repo root):
#   bash notebooks/stairs_tools/run_experiments.sh E_speed0510+pose375+track175   # some runs
#   bash notebooks/stairs_tools/run_experiments.sh                                # whole queue (experiments.py --list)
set -u
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
NIGHT=notebooks/stairs_tools/experiments.py
TOOLS=notebooks/stairs_tools
EXP=${NIGHT_EXPERIMENT:-stairs_night}
DIR=$PWD/logs/$EXP

names=("$@")
[ ${#names[@]} -eq 0 ] && mapfile -t names < <($PY $NIGHT --names)
mkdir -p "$DIR"
LOG=$DIR/queue_$(date +%F_%H-%M)_full.log
# Base config of every experiment = this frozen notebook copy. Made once; never overwritten, because every
# existing run in logs/stairs_night was trained on it (overwriting would change their configs).
[ -f "$DIR/notebook_snapshot.ipynb" ] || cp notebooks/03_stairs.ipynb "$DIR/notebook_snapshot.ipynb"
echo "[queue] ${#names[@]} runs, full output in $LOG"

run_dir() { ls -d "$DIR"/*_"$1" 2>/dev/null | tail -1; }      # newest folder of this run
trained() { local d; d=$(run_dir "$1"); [ -n "$d" ] && ls "$d"/model_*.pt 2>/dev/null | grep -qv '/model_0.pt$'; }

echo "== 1/3 training"
k=0; fails=0
for n in "${names[@]}"; do
  k=$((k + 1))
  $PY $NIGHT --train "$LOG" $k ${#names[@]} --only "$n" 2>>"$LOG"
  if trained "$n"; then fails=0; else
    fails=$((fails + 1)); echo "!! $n: training failed (see $LOG)"
    [ $fails -ge 2 ] && { echo "!! 2 failures in a row: stopping the training stage"; break; }
  fi
done

echo "== 2/3 videos (up/down, levels 3 6 9, 0.6 m/s)"
for n in "${names[@]}"; do
  trained "$n" || continue
  $PY $TOOLS/record_stairs.py --run "$(run_dir "$n")" --config "night:$n" \
      --levels 3 6 9 --seconds 6 --speed 0.6 >>"$LOG" 2>&1 && echo "   $n ok" || echo "!! $n: videos failed"
done

echo "== 3/3 evaluation (0.5 / 0.75 / 1.0 m/s)"
for n in "${names[@]}"; do
  trained "$n" || continue
  for v in 0.5 0.75 1.0; do
    $PY $TOOLS/eval_stairs.py --run "$(run_dir "$n")" --config "night:$n" --speed $v >>"$LOG" 2>&1 \
      || echo "!! $n: eval at $v failed"
  done
  echo "   $n ok"
done

$PY $NIGHT --summary
echo "[queue] all done $(date +%H:%M)"
