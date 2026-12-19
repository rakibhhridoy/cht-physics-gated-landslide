#!/bin/bash
# S15 on a GPU pod: (1) the physics GNN under 10 folds of 5 km blocks, outer + 9 inner parts x 10 members with the block
# calibrations, fixed stage-3 settings (src.tune.run --tag cmp; R12); (2) the learned c'/phi'/z refit on cv0-cv4
# (src.models.pgnn_params; R10). W jobs at a time on the one GPU. Resumable: done markers in /workspace/jobs/.
# Setup as pod/pgnn_oof_pod.sh: code.tgz (with the bundle, edges_adj.parquet, stage-3 physics GNN best.json files),
# calib.tgz (completeness calibrations incl. the block splits), E.tgz in /workspace. Status: /workspace/status.txt.
#   bash pod/cmp_pod.sh <gnn best.json> [W=3]
cd /workspace
GB=$1; W=${2:-3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -d p2/src ] || (mkdir -p p2 && tar -xzf code.tgz -C p2)
tar -xzf calib.tgz -C p2
mkdir -p "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data" && tar -xzf E.tgz -C /tmp \
  && cp -r /tmp/E/processed "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data/"
python -c "import torch_geometric, numpyro" 2>/dev/null || pip install -q -r p2/pod/requirements.txt > pip.log 2>&1
mkdir -p jobs p2/logs && touch p2/logs/progress.md
cat > job.sh <<EOF
#!/bin/bash
j=\$1
[ -f /workspace/jobs/\$j.done ] && exit 0
cd /workspace/p2
export PGNN_BUNDLE=data/processed/graph_r1/pgnn_bundle_completeness.npz
case \$j in
  blk*) cmd="python -u -m src.tune.run --model physics_gnn --outer \$j --members 10 --params $GB --tag cmp" ;;
  cv*)  cmd="python -u -m src.models.pgnn_params --units \$j" ;;
esac
\$cmd > /workspace/jobs/\$j.log 2>&1 && touch /workspace/jobs/\$j.done || touch /workspace/jobs/\$j.failed
EOF
chmod +x job.sh
printf "%s\n" blk0 blk1 blk2 blk3 blk4 blk5 blk6 blk7 blk8 blk9 cv0 cv1 cv2 cv3 cv4 > joblist.txt
N=$(wc -l < joblist.txt)
( while true; do echo "done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total $N" > status.txt; sleep 30; done ) &
SP=$!
for pass in 1 2 3; do  # later passes retry failed jobs (CUDA out of memory when wide fits coincide)
  rm -f jobs/*.failed
  xargs -P "$W" -L 1 ./job.sh < joblist.txt
  [ -z "$(ls jobs/*.failed 2>/dev/null)" ] && break
done
kill $SP
echo "FINISHED done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total $N" > status.txt
