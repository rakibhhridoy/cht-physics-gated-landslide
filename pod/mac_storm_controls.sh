#!/bin/bash
# Physics-free graph controls on 'all' for the 2023 storm test, Mac only, no search: 10 final members with the parameters
# of the catchment fold with the highest inner AUC (stage 3), a rule fixed before any control saw the storm. The full
# 60-evaluation search on 'all' does not fit the RunPod balance (3 Nov review of the draft). Next-best fold on failure
# (memory: GAT and wide R-GCN fits took ~10 GB on the pod; this Mac has 8 GB).
cd "/Volumes/SSD Ex/landslide-hybrid" || exit 1
export PYTENSOR_FLAGS='cxx=' PYTHONWARNINGS=ignore
PY=~/.venvs/lhybrid/bin/python
for m in sage gcn rgcn gat; do
  ls runs/*_S16_tune_${m}_full_all_woa_stormctl/predictions.parquet >/dev/null 2>&1 && { echo "$m done, skipped"; continue; }
  for f in $($PY - "$m" <<'P'
import glob, json, sys
fs = glob.glob(f"runs/*S13_tune_{sys.argv[1]}_full_cv?_woa/best.json")
print(" ".join(sorted(fs, key=lambda f: -json.load(open(f))["best_inner_auc"])))
P
  ); do
    echo "$(date '+%F %T') $m from $f"
    $PY -m src.tune.run --model $m --outer all --members 10 --params "$f" --tag stormctl && break
    echo "$(date '+%F %T') $m FAILED with $f"
  done
done
echo FINISHED
