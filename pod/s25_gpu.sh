#!/bin/bash
# S25 reruns on one GPU pod (Dec 2026, workbook R3 + the GNN half of R5): physics-guided GNN, tuned settings (no
# search), 10 outer members, no inner parts or variants (RERUN_OUTER_ONLY=1), on the five catchment folds and the
# all-data unit (storm test).
#   R3  physics-loss weights set to 0 (pod/r3_params/<unit>.json)            tag r3nophys
#   R5  random negatives 1:2 from the training pool (NEG_MODE=random), tuned settings (pod/r5_params)  tag r5rand
# Setup: code.tgz, calib.tgz, E.tgz in /workspace. Resumable via /workspace/jobs/*.done. Status: /workspace/status.txt.
#   bash pod/s25_gpu.sh [W=3]
cd /workspace
W=${1:-3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -d p2/src ] || (mkdir -p p2 && tar -xzf code.tgz --no-same-owner -C p2)
[ -d p2/data/processed/graph_r1/calib/completeness ] || tar -xzf calib.tgz --no-same-owner -C p2
mkdir -p "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data" && tar -xzf E.tgz -C /tmp \
  && cp -r /tmp/E/processed "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data/"
python -c "import torch_geometric" 2>/dev/null || pip install -q -r p2/pod/requirements.txt > pip.log 2>&1
mkdir -p jobs p2/logs && touch p2/logs/progress.md
: > joblist.txt
for u in all cv0 cv1 cv2 cv3 cv4; do echo "r3nophys $u" >> joblist.txt; echo "r5rand $u" >> joblist.txt; done
cat > job.sh <<'EOF'
#!/bin/bash
t=$1; u=$2; k=${t}_${u}
[ -f /workspace/jobs/$k.done ] && exit 0
cd /workspace/p2
if [ "$t" = "r5rand" ]; then export NEG_MODE=random; P=pod/r5_params/$u.json; else P=pod/r3_params/$u.json; fi
RERUN_OUTER_ONLY=1 PGNN_BUNDLE=data/processed/graph_r1/pgnn_bundle_completeness.npz python -u -m src.tune.run \
  --model physics_gnn --inputs full --outer $u --members 10 --threads 2 --params $P --tag $t \
  > /workspace/jobs/$k.log 2>&1 && touch /workspace/jobs/$k.done || touch /workspace/jobs/$k.failed
EOF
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
