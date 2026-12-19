#!/bin/bash
# S25b (Dec 2026, credit freed by the fast R3/R5 session): the storm controls with the framework's full search on the
# all-data unit ('all': every node trains, inner = 5 catchment folds), replacing the no-search controls of S23
# (pod/mac_storm_controls.sh), plus the unbounded physics GNN, which was never scored on the storm. WOA, 60
# evaluations, 10 final members, tag stormfull. Setup as s25_gpu.sh (code.tgz with grid.json, calib.tgz, E.tgz).
#   bash pod/s25b_gpu.sh [W=2]
cd /workspace
W=${1:-2}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -d p2/src ] || (mkdir -p p2 && tar -xzf code.tgz --no-same-owner -C p2)
[ -d p2/data/processed/graph_r1/calib/completeness ] || tar -xzf calib.tgz --no-same-owner -C p2
mkdir -p "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data" && tar -xzf E.tgz -C /tmp \
  && cp -r /tmp/E/processed "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data/"
python -c "import torch_geometric" 2>/dev/null || pip install -q -r p2/pod/requirements.txt > pip.log 2>&1
mkdir -p jobs p2/logs && touch p2/logs/progress.md
printf "%s\n" "physics_gnn_unbounded" "sage" "gcn" "rgcn" "gat" > joblist.txt
cat > job.sh <<'EOF'
#!/bin/bash
m=$1; k=${m}_all_stormfull
[ -f /workspace/jobs/$k.done ] && exit 0
cd /workspace/p2
PGNN_BUNDLE=data/processed/graph_r1/pgnn_bundle_completeness.npz python -u -m src.tune.run --model $m --inputs full \
  --outer all --members 10 --threads 2 --tag stormfull > /workspace/jobs/$k.log 2>&1 && touch /workspace/jobs/$k.done || touch /workspace/jobs/$k.failed
EOF
chmod +x job.sh
( while true; do echo "done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total $(wc -l < joblist.txt)" > status.txt; sleep 30; done ) &
SP=$!
for pass in 1 2 3; do  # later passes retry jobs that failed (e.g. CUDA out of memory when wide fits coincide)
  rm -f jobs/*.failed
  xargs -P "$W" -L 1 ./job.sh < joblist.txt
  [ -z "$(ls jobs/*.failed 2>/dev/null)" ] && break
done
kill $SP
echo "FINISHED done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total $(wc -l < joblist.txt)" > status.txt
