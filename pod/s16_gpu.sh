#!/bin/bash
# S16 on a GPU pod: the all-data unit ('all': every node trains, inner = 5 catchment folds) for the physics GNN (with
# inner out-of-fold members for the hybrid gate) and the two MLP rungs; one WOA search + 10 final members each.
# Setup as pod/stage3.sh (code.tgz with the bundle and edges_adj.parquet, calib.tgz with the 'all' and cv0-4
# calibrations, E.tgz in /workspace). Resumable: done markers in /workspace/jobs/. Status: /workspace/status.txt.
#   bash pod/s16_gpu.sh [W=3]
cd /workspace
W=${1:-3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -d p2/src ] || (mkdir -p p2 && tar -xzf code.tgz --no-same-owner -C p2)
tar -xzf calib.tgz --no-same-owner -C p2
mkdir -p "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data" && tar -xzf E.tgz -C /tmp \
  && cp -r /tmp/E/processed "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data/"
python -c "import torch_geometric, numpyro" 2>/dev/null || pip install -q -r p2/pod/requirements.txt > pip.log 2>&1
mkdir -p jobs p2/logs && touch p2/logs/progress.md
printf "%s\n" "physics_gnn full all" "mlp full all" "mlp b16 all" > joblist.txt
cat > job.sh <<'EOS'
#!/bin/bash
m=$1; i=$2; u=$3; k=${m}_${i}_${u}
[ -f /workspace/jobs/$k.done ] && exit 0
cd /workspace/p2
PGNN_BUNDLE=data/processed/graph_r1/pgnn_bundle_completeness.npz python -u -m src.tune.run --model $m --inputs $i \
  --outer $u --members 10 --threads 2 > /workspace/jobs/$k.log 2>&1 && touch /workspace/jobs/$k.done || touch /workspace/jobs/$k.failed
EOS
chmod +x job.sh
( while true; do echo "done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total $(wc -l < joblist.txt)" > status.txt; sleep 30; done ) &
SP=$!
for pass in 1 2 3; do  # later passes retry failed jobs (CUDA out of memory when wide fits coincide)
  rm -f jobs/*.failed
  xargs -P "$W" -L 1 ./job.sh < joblist.txt
  [ -z "$(ls jobs/*.failed 2>/dev/null)" ] && break
done
kill $SP
echo "FINISHED done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total $(wc -l < joblist.txt)" > status.txt
