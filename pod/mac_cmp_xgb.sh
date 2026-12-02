#!/bin/bash
# S15 comparability (R12) on the Mac: XGBoost full stack (the trees expert) under 10 folds of 5 km blocks, outer + 9
# inner parts x 10 members, fixed stage-3 settings (src.tune.run --tag cmp). From pod/mac_cells.sh: one job at a time,
# done markers in logs/cmp_xgb/, a job that dies while the external drive is away is set aside and rerun.
# The cell cache is read from SSD Ex (30 Oct: the internal disk has < 3 GB free, too little for the 2.9 GB copy).
#   bash pod/mac_cmp_xgb.sh <xgb best.json>
R="/Volumes/SSD Ex/landslide-hybrid"
C="$R/logs/cmp_xgb"
P=$1
export PYTENSOR_FLAGS='cxx='
export PYTHONWARNINGS='ignore::UserWarning'
mkdir -p "$C"
up() { until [ -d "$C" ]; do sleep 60; done; cd "$R"; }
for u in blk0 blk1 blk2 blk3 blk4 blk5 blk6 blk7 blk8 blk9; do
  k=xgb_full_$u
  for try in 1 2 3 4 5; do
    up
    [ -f "$C/$k.done" ] && break
    ~/.venvs/lhybrid/bin/python -u -m src.tune.run --model xgb --inputs full --outer $u --members 10 --params "$P" --tag cmp \
      > "$C/$k.log" 2>&1 && { touch "$C/$k.done"; break; }
    rc=$?
    if [ -d "$C" ] && [ "$rc" -lt 128 ] && ! grep -qE "OSError|Errno|No such file" "$C/$k.log" 2>/dev/null; then
      touch "$C/$k.failed"; break  # a real failure, drive present
    fi
    up; mkdir -p runs_aborted; for d in runs/*_S15_tune_${k}_woa_cmp; do [ -d "$d" ] && mv "$d" runs_aborted/; done
    echo "- $(date '+%Y-%m-%d %H:%M') | S15 | R12 | - | $k died (exit $rc) while the drive was away; rerun (try $try)" >> logs/progress.md
  done
  find runs -name '._*' -delete 2>/dev/null
done
echo FINISHED > "$C/FINISHED"
