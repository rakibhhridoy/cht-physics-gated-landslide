#!/bin/bash
# Watch the stage-3 pod every 30 min; when status.txt says FINISHED, pull back runs/, job logs and the pod's
# progress lines, verify (md5 of the archive + file count), merge into the repo and delete the pod. The pod is
# deleted only after a verified pull; failed jobs are rerun later on a fresh pod (decision 28 Oct).
#   bash pod/finish_stage3.sh <pod_id> <host> <port>     log: logs/pod_watch.log
ID=$1; HOST=$2; PORT=$3
REPO="/Volumes/SSD Ex/landslide-hybrid"
DL="$REPO/logs/pod_stage3"
LOG="$REPO/logs/pod_watch.log"
K=~/.runpod/ssh/RunPod-Key-Go
r() { ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $K -p $PORT root@$HOST "$@" </dev/null; }
up() { until [ -d "$REPO/logs" ]; do sleep 60; done; }  # the external drive has dropped off USB (28 Oct)
say() { up; echo "$(date '+%Y-%m-%d %H:%M') $*" | tee -a "$LOG"; }

FLOOR=${4:-25.19}  # spend cap (28 Oct): stop at USD 25 spent from the 50.19 balance; unfinished jobs rerun later
while true; do
  s=$(r 'cat /workspace/status.txt' 2>/dev/null)
  b=$(runpodctl me 2>/dev/null | grep -o '"clientBalance": [0-9.]*' | grep -o '[0-9.]*$')
  say "${s:-pod unreachable}; balance ${b:-?}"
  echo "$s" | grep -q FINISHED && break
  if [ -n "$b" ] && awk "BEGIN{exit !($b < $FLOOR)}"; then
    say "ALERT spend cap reached (balance $b < $FLOOR): stopping the batch, pulling what is done"
    r 'cd /workspace; pkill -f "[s]tage3.sh"; pkill -f "[x]args -P"; pkill -f "[s]rc.tune.run"; sleep 5;
       echo "CAPPED done $(ls jobs/*.done | wc -l) total $(wc -l < joblist.txt)" > status.txt'
    break
  fi
  sleep 1800
done

up; mkdir -p "$DL"
ok=0
for try in 1 2 3; do
  r 'cd /workspace && tar -czf stage3_out.tgz p2/runs jobs p2/logs/progress.md status.txt joblist.txt \
     && md5sum stage3_out.tgz | cut -d" " -f1 > stage3_out.md5 && tar -tzf stage3_out.tgz | grep -vc "/$" > stage3_out.n' \
    || { say "pack failed (try $try)"; continue; }
  scp -o StrictHostKeyChecking=no -i $K -P $PORT root@$HOST:/workspace/stage3_out.{tgz,md5,n} "$DL/" \
    || { say "scp failed (try $try)"; continue; }
  want=$(cat "$DL/stage3_out.md5"); got=$(md5 -q "$DL/stage3_out.tgz")
  rm -rf "$DL/x" && mkdir -p "$DL/x" && tar -xzf "$DL/stage3_out.tgz" -C "$DL/x" 2>/dev/null
  n=$(find "$DL/x" -type f ! -name "._*" | wc -l | tr -d ' ')  # exFAT adds ._ sidecars
  if [ "$want" = "$got" ] && [ "$n" = "$(cat "$DL/stage3_out.n")" ]; then ok=1; break; fi
  say "verify failed (try $try): md5 $want vs $got, files $n vs $(cat "$DL/stage3_out.n")"
done
if [ $ok != 1 ]; then say "ALERT pull not verified; pod $ID left running"; exit 1; fi
say "pulled and verified: $n files, md5 $got"

up
# merge: runs into the repo, job logs + status beside them, pod progress lines appended (pod clock is UTC)
cp -Rn "$DL/x/p2/runs/"* "$REPO/runs/"
rm -rf "$DL/jobs" && mv "$DL/x/jobs" "$DL/" && cp "$DL/x/status.txt" "$DL/x/joblist.txt" "$DL/"
new=$(grep -vxF -f "$REPO/logs/progress.md" "$DL/x/p2/logs/progress.md")
[ -n "$new" ] && { echo "- $(date '+%Y-%m-%d %H:%M') | S11-S13 | W01 | - | stage-3 pod lines merged below (pod clock UTC)"; echo "$new"; } >> "$REPO/logs/progress.md"
nr=$(ls -d "$DL"/x/p2/runs/* | wc -l | tr -d ' '); nm=$(ls -d "$REPO"/runs/* | wc -l | tr -d ' ')
say "merged $nr pod runs (repo now $nm runs); $(cat "$DL/status.txt")"
find "$REPO/runs" "$DL" -name '._*' -delete 2>/dev/null

runpodctl pod delete "$ID" >> "$LOG" 2>&1
sleep 20
if runpodctl pod list 2>/dev/null | grep -q "$ID"; then say "ALERT pod $ID still listed after delete"; exit 2; fi
say "pod $ID deleted"
rm -rf "$DL/x"
echo DONE > "$DL/FINISHED"
