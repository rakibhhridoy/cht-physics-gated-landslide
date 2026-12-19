#!/bin/bash
# S14 on a GPU pod: refit the physics GNN's inner out-of-fold members with the inner calibrations (src/models/pgnn_oof.py),
# W units at a time on the one GPU. Resumable: a unit with a done marker in /workspace/jobs/ is skipped.
# Setup as pod/stage3.sh: code.tgz (with the bundle, edges_adj.parquet and the stage-3 physics GNN best.json files),
# calib.tgz (completeness calibrations incl. the inner splits), E.tgz in /workspace. Status: /workspace/status.txt.
#   bash pod/pgnn_oof_pod.sh [W=3]
cd /workspace
W=${1:-3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -d p2/src ] || (mkdir -p p2 && tar -xzf code.tgz -C p2)
tar -xzf calib.tgz -C p2
mkdir -p "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data" && tar -xzf E.tgz -C /tmp \
  && cp -r /tmp/E/processed "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data/"
python -c "import torch_geometric, numpyro" 2>/dev/null || pip install -q -r p2/pod/requirements.txt > pip.log 2>&1
mkdir -p jobs p2/logs && touch p2/logs/progress.md
cat > job.sh <<'EOF'
#!/bin/bash
u=$1
[ -f /workspace/jobs/$u.done ] && exit 0
cd /workspace/p2
PGNN_BUNDLE=data/processed/graph_r1/pgnn_bundle_completeness.npz python -u -m src.models.pgnn_oof --units $u \
  > /workspace/jobs/$u.log 2>&1 && touch /workspace/jobs/$u.done || touch /workspace/jobs/$u.failed
EOF
chmod +x job.sh
printf "%s\n" cv0 cv1 cv2 cv3 cv4 lodo0 lodo1 lodo2 lodo3 lodo4 > joblist.txt
( while true; do echo "done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total 10" > status.txt; sleep 30; done ) &
SP=$!
for pass in 1 2 3; do  # later passes retry failed units (CUDA out of memory when wide fits coincide)
  rm -f jobs/*.failed
  xargs -P "$W" -L 1 ./job.sh < joblist.txt
  [ -z "$(ls jobs/*.failed 2>/dev/null)" ] && break
done
kill $SP
echo "FINISHED done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total 10" > status.txt
