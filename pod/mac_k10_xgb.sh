#!/bin/bash
# S17 check 10 on the Mac: XGBoost full stack, WOA seeds 1-4, TPE and random search seeds 0-4, on cv0 and cv1
# (28 searches at the full budget + 10 members each; the stage-3 run is WOA seed 0). From pod/mac_cmp_xgb.sh: one
# job at a time, done markers in logs/k10_xgb/, a job that dies while the external drive is away is set aside and rerun.
#   bash pod/mac_k10_xgb.sh
R="/Volumes/SSD Ex/landslide-hybrid"
C="$R/logs/k10_xgb"
export PYTENSOR_FLAGS='cxx='
export PYTHONWARNINGS='ignore::UserWarning'
mkdir -p "$C"
up() { until [ -d "$C" ]; do sleep 60; done; cd "$R"; }
for u in cv0 cv1; do for ms in "woa 1" "woa 2" "woa 3" "woa 4" "tpe 0" "tpe 1" "tpe 2" "tpe 3" "tpe 4" "random 0" "random 1" "random 2" "random 3" "random 4"; do
  set -- $ms; m=$1; s=$2; k=xgb_full_${u}_${m}_s$s
  for try in 1 2 3 4 5; do
    up
    [ -f "$C/$k.done" ] && break
    ~/.venvs/lhybrid/bin/python -u -m src.tune.run --model xgb --inputs full --outer $u --method $m --seed $s --members 10 \
      --tag k10s$s > "$C/$k.log" 2>&1 && { touch "$C/$k.done"; break; }
    rc=$?
    if [ -d "$C" ] && [ "$rc" -lt 128 ] && ! grep -qE "OSError|Errno|No such file" "$C/$k.log" 2>/dev/null; then
      touch "$C/$k.failed"; break  # a real failure, drive present
    fi
    up; mkdir -p runs_aborted; for d in runs/*_S17_tune_xgb_full_${u}_${m}_k10s$s; do [ -d "$d" ] && mv "$d" runs_aborted/; done
    echo "- $(date '+%Y-%m-%d %H:%M') | S17 | K10 | - | $k died (exit $rc) while the drive was away; rerun (try $try)" >> logs/progress.md
  done
  find runs -name '._*' -delete 2>/dev/null
done; done
echo FINISHED > "$C/FINISHED"
