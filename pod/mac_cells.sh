#!/bin/bash
# Stage 3 cell models on the Mac (S11): LR, RF, XGB x full / b16 x 10 outer units, one at a time (8 GB RAM);
# xgb full first (the hybrid's trees expert). Resumable: logs/cells/<job>.done markers. The external drive has
# dropped off USB three times (28-29 Oct): before each job wait for it, and a job that dies while it is gone (or is
# killed by a signal, e.g. a bus error when its open files vanish) is set aside and rerun, not marked failed.
#   bash pod/mac_cells.sh
R="/Volumes/SSD Ex/landslide-hybrid"
C="$R/logs/cells"
export PYTENSOR_FLAGS='cxx='
export PYTHONWARNINGS='ignore::UserWarning'  # sklearn delayed/Parallel warning, once per RF tree: 300 MB logs
export CELLS_CACHE="$HOME/lhybrid_cache"  # internal-disk copy of data/interim/cells_r1: a drive drop SIGBUSes a memmap on SSD Ex
UNITS="cv0 cv1 cv2 cv3 cv4 lodo0 lodo1 lodo2 lodo3 lodo4"
up() { until [ -d "$C" ]; do sleep 60; done; cd "$R"; }
for mi in "xgb full" "xgb b16" "rf full" "rf b16" "logreg full" "logreg b16"; do
  for u in $UNITS; do
    set -- $mi; k=${1}_${2}_${u}
    for try in 1 2 3 4 5; do
      up
      [ -f "$C/$k.done" ] && break
      ~/.venvs/lhybrid/bin/python -u -m src.tune.run --model $1 --inputs $2 --outer $u --members 10 > "$C/$k.log" 2>&1 \
        && { touch "$C/$k.done"; break; }
      rc=$?
      if [ -d "$C" ] && [ "$rc" -lt 128 ] && ! grep -qE "OSError|Errno|No such file" "$C/$k.log" 2>/dev/null; then
        touch "$C/$k.failed"; break  # a real failure, drive present
      fi
      up; mkdir -p runs_aborted; for d in runs/*_${k}_woa; do [ -d "$d" ] && mv "$d" runs_aborted/; done
      echo "- $(date '+%Y-%m-%d %H:%M') | S11 | W01 | - | $k died (exit $rc) while the drive was away; rerun (try $try)" >> logs/progress.md
    done
    find runs -name '._*' -delete 2>/dev/null
  done
done
echo FINISHED > "$C/FINISHED"
