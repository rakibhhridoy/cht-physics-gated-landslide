#!/bin/bash
# Stage 3 cell models (S11: RF, LR x full / b16 x 10 outer units) on a CPU pod, the jobs the Mac had not finished
# (8 GB RAM + an external drive that drops off USB made RF take 3-4 h a job). W jobs in parallel, CELLS_NJOBS tree
# threads each. Resumable: a job with a done marker in /workspace/jobs/ is skipped. Status: /workspace/status.txt.
# Upload cells.tar (code, data/interim/cells_r1, graph_r1 tables, inventory, E rasters) and joblist.txt first.
#   bash pod/cells_pod.sh [W=4]
cd /workspace
W=${1:-4}
export CELLS_NJOBS=$(( $(nproc) / W )) PYTHONWARNINGS='ignore::UserWarning' OMP_NUM_THREADS=1
[ -d p2/src ] || (mkdir -p p2 && tar -xf cells.tar -C p2)
mkdir -p "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data/interim" \
  && cp -rn p2/E/graph "/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data/interim/"
export PATH=/opt/venv/bin:$PATH  # runpod/base CPU image has Python 3.8: Python 3.11 venv via uv, Mac versions
[ -x /opt/venv/bin/python ] || { curl -LsSf https://astral.sh/uv/install.sh | sh; ~/.local/bin/uv venv -p 3.11 /opt/venv \
  && ~/.local/bin/uv pip install -p /opt/venv/bin/python pandas==2.2.3 pyarrow pyyaml scipy scikit-learn==1.8.0 \
  xgboost==2.1.3 geopandas rasterio earthengine-api; } > pip.log 2>&1
mkdir -p jobs p2/logs && touch p2/logs/progress.md
cat > job.sh <<'EOF'
#!/bin/bash
m=$1; i=$2; u=$3; k=${m}_${i}_${u}
[ -f /workspace/jobs/$k.done ] && exit 0
cd /workspace/p2
python -u -m src.tune.run --model $m --inputs $i --outer $u --members 10 > /workspace/jobs/$k.log 2>&1 \
  && touch /workspace/jobs/$k.done || touch /workspace/jobs/$k.failed
EOF
chmod +x job.sh
( while true; do echo "done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total $(wc -l < joblist.txt)" > status.txt; sleep 30; done ) &
SP=$!
for pass in 1 2; do
  rm -f jobs/*.failed
  xargs -P "$W" -L 1 ./job.sh < joblist.txt
  [ -z "$(ls jobs/*.failed 2>/dev/null)" ] && break
done
kill $SP
echo "FINISHED done $(ls jobs/*.done 2>/dev/null | wc -l) failed $(ls jobs/*.failed 2>/dev/null | wc -l) total $(wc -l < joblist.txt)" > status.txt
