#!/bin/bash
# On the pod: unpack code + bundle, install deps, run one physics-GNN WOA search. Status in /workspace/status.txt.
# Upload code.tgz (incl. data/processed/graph_r1/edges_adj.parquet, read by data.negatives) and E.tgz (strength and Ksat tables, at the earlier project's absolute path) to /workspace first.
#   bash pod/run_gnn_pilot.sh <outer> <tag>
set -e
cd /workspace
OUTER=${1:-0}; TAG=${2:-pilot}
[ -d p2/src ] || (mkdir -p p2 && tar -xzf code.tgz -C p2)  # rerun: keep patched files
mkdir -p "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data" && tar -xzf E.tgz -C /tmp \
  && cp -r /tmp/E/processed "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data/"
echo "installing" > status.txt
pip install -q -r p2/pod/requirements.txt > pip.log 2>&1
cd p2
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))" >> ../status.txt
echo "running outer $OUTER $TAG" >> ../status.txt
PGNN_BUNDLE=data/processed/graph_r1/pgnn_bundle_completeness.npz python -u -m src.tune.run --model physics_gnn \
  --outer "$OUTER" --tag "$TAG" > ../gnn_$TAG.log 2>&1 && echo "DONE" >> ../status.txt || echo "FAILED" >> ../status.txt
