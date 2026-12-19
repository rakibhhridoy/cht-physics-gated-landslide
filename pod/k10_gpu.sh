#!/bin/bash
# S17 check 10 on a GPU pod: physics GNN, WOA seeds 1-4, TPE and random search seeds 0-4, on cv0 and cv1 (28 searches,
# full budget, 10 members). Setup as pod/s16_gpu.sh (code.tgz with the bundle and edges_adj.parquet, calib.tgz with
# the cv0 and cv1 calibrations AND their inner cvXiY draws, needed by the final members, E.tgz). Resumable: done markers in /workspace/jobs/. Status: /workspace/status.txt.
#   bash pod/k10_gpu.sh [W=3]
cd /workspace
W=${1:-3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -d p2/src ] || (mkdir -p p2 && tar -xzf code.tgz --no-same-owner -C p2)
tar -xzf calib.tgz --no-same-owner -C p2
mkdir -p "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data" && tar -xzf E.tgz -C /tmp \
  && cp -r /tmp/E/processed "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data/"
python -c "import torch_geometric, numpyro, optuna" 2>/dev/null || { pip install -q -r p2/pod/requirements.txt > pip.log 2>&1; pip install -q "numpy==1.26.4" >> pip.log 2>&1; }
mkdir -p jobs p2/logs && touch p2/logs/progress.md
: > joblist.txt
for u in cv0 cv1; do for ms in "woa 1" "woa 2" "woa 3" "woa 4" "tpe 0" "tpe 1" "tpe 2" "tpe 3" "tpe 4" "random 0" "random 1" "random 2" "random 3" "random 4"; do
  echo "$u $ms" >> joblist.txt; done; done
cat > job.sh <<'EOS'
#!/bin/bash
u=$1; m=$2; s=$3; k=physics_gnn_${u}_${m}_s$s
[ -f /workspace/jobs/$k.done ] && exit 0
cd /workspace/p2
PGNN_BUNDLE=data/processed/graph_r1/pgnn_bundle_completeness.npz python -u -m src.tune.run --model physics_gnn --inputs full \
  --outer $u --method $m --seed $s --members 10 --threads 2 --tag k10s$s > /workspace/jobs/$k.log 2>&1 \
  && touch /workspace/jobs/$k.done || touch /workspace/jobs/$k.failed
EOS
chmod +x job.sh
( while true; do echo "done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total $(wc -l < joblist.txt)" > status.txt; sleep 30; done ) &
SP=$!
for pass in 1 2 3; do
  rm -f jobs/*.failed
  xargs -P "$W" -L 1 ./job.sh < joblist.txt
  [ -z "$(ls jobs/*.failed 2>/dev/null)" ] && break
done
kill $SP
echo "FINISHED done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total $(wc -l < joblist.txt)" > status.txt
