#!/bin/bash
# Stage 3 on a GPU pod (S12, S13 and the MLP rungs of S11): one WOA search + 10 final members per model and outer
# unit (5 catchment folds + 5 withheld districts), W searches in parallel on the one GPU. Resumable: a job with a
# done marker in /workspace/jobs/ is skipped. Status: /workspace/status.txt (done / failed / total).
# Setup as pod/run_gnn_pilot.sh (code.tgz with the bundle and edges_adj.parquet, calib.tgz, E.tgz in /workspace).
#   bash pod/stage3.sh [W=3]   (6 ran out of GPU memory on a 24 GB RTX 4090)
cd /workspace
W=${1:-3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -d p2/src ] || (mkdir -p p2 && tar -xzf code.tgz -C p2)
[ -d p2/data/processed/graph_r1/calib/completeness ] || tar -xzf calib.tgz -C p2
mkdir -p "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data" && tar -xzf E.tgz -C /tmp \
  && cp -r /tmp/E/processed "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data/"
python -c "import torch_geometric, numpyro" 2>/dev/null || pip install -q -r p2/pod/requirements.txt > pip.log 2>&1
mkdir -p jobs p2/logs && touch p2/logs/progress.md
UNITS="cv0 cv1 cv2 cv3 cv4 lodo0 lodo1 lodo2 lodo3 lodo4"
: > joblist.txt
for m in physics_gnn physics_gnn_unbounded; do for u in $UNITS; do echo "$m full $u" >> joblist.txt; done; done
for mi in "mlp full" "mlp b16" "gcn full" "sage full" "gat full" "rgcn full"; do for u in $UNITS; do echo "$mi $u" >> joblist.txt; done; done
cat > job.sh <<'EOF'
#!/bin/bash
m=$1; i=$2; u=$3; k=${m}_${i}_${u}
[ -f /workspace/jobs/$k.done ] && exit 0
cd /workspace/p2
PGNN_BUNDLE=data/processed/graph_r1/pgnn_bundle_completeness.npz python -u -m src.tune.run --model $m --inputs $i \
  --outer $u --members 10 --threads 2 > /workspace/jobs/$k.log 2>&1 && touch /workspace/jobs/$k.done || touch /workspace/jobs/$k.failed
EOF
chmod +x job.sh
echo "running W=$W" > status.txt
( while true; do echo "done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total $(wc -l < joblist.txt)" > status.txt; sleep 30; done ) &
SP=$!
for pass in 1 2 3; do  # later passes retry failed jobs (CUDA out of memory when wide fits coincide)
  rm -f jobs/*.failed
  xargs -P "$W" -L 1 ./job.sh < joblist.txt
  [ -z "$(ls jobs/*.failed 2>/dev/null)" ] && break
done
kill $SP
echo "FINISHED done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total $(wc -l < joblist.txt)" > status.txt
