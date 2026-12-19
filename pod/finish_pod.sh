#!/bin/bash
# Generic pod finisher (from finish_cells.sh, 30 Oct): watch every 30 min, pull back and verify when FINISHED, delete
# the pod, merge. Spend cap by pod time, not balance (another project's pod shares the account): at CAP_USD / USD_PER_H
# hours after START the batch is stopped and what is done is pulled. NAME names logs/pod_<NAME>/ and the archive;
# RUNNER is the pod script to stop at the cap.
#   bash pod/finish_pod.sh <pod_id> <host> <port> <start_epoch> <CAP_USD> <USD_PER_H> <NAME> <RUNNER>
ID=$1; HOST=$2; PORT=$3
REPO="/Volumes/SSD Ex/landslide-hybrid"
START=$4; CAP=$5; RATE=$6; NAME=$7; RUNNER=$8
DL="$REPO/logs/pod_$NAME"
LOG="$REPO/logs/pod_watch.log"
K=~/.runpod/ssh/RunPod-Key-Go
r() { ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $K -p $PORT root@$HOST "$@" </dev/null; }
up() { until [ -d "$REPO/logs" ]; do sleep 60; done; }  # the external drive has dropped off USB (28 Oct)
# never wait for the drive while the pod bills (30 Oct: SSD Ex away 05:55-12:35 held an idle pod ~6.7 h past FINISHED)
say() { L="$LOG"; [ -d "$REPO/logs" ] || L=~/pod_watch.log; echo "$(date '+%Y-%m-%d %H:%M') $*" | tee -a "$L"; }

STOP=$(awk "BEGIN{printf \"%d\", $START + $CAP / $RATE * 3600}")
while true; do
  s=$(r 'cat /workspace/status.txt' 2>/dev/null)
  spent=$(awk "BEGIN{printf \"%.2f\", ($(date +%s) - $START) / 3600 * $RATE}")
  say "${s:-pod unreachable}; spent ~USD $spent of $CAP"
  echo "$s" | grep -q FINISHED && break
  if [ "$(date +%s)" -ge "$STOP" ]; then
    say "ALERT spend cap reached (~USD $spent): stopping the batch, pulling what is done"
    r 'cd /workspace; pkill -f "'"$RUNNER"'"; pkill -f "[x]args -P"; pkill -f "[s]rc\.(tune|models)"; sleep 5;
       echo "CAPPED done $(ls jobs/*.done | wc -l) total $(wc -l < joblist.txt)" > status.txt'
    break
  fi
  # wake by the wall clock in 60 s steps: one long sleep stalls while the Mac sleeps (1 Nov: a pod idled ~20 min)
  next=$(( $(date +%s) + 1800 < STOP ? $(date +%s) + 1800 : STOP ))
  while [ "$(date +%s)" -lt "$next" ]; do sleep 60; done
done

[ -d "$REPO/logs" ] || DL=~/pod_pull_$ID  # drive away: pull to the internal disk, merge once it is back
mkdir -p "$DL"
ok=0
for try in 1 2 3; do
  r "cd /workspace && tar -czf ${NAME}_out.tgz p2/runs jobs p2/logs/progress.md status.txt joblist.txt \
     && md5sum ${NAME}_out.tgz | cut -d' ' -f1 > ${NAME}_out.md5 && tar -tzf ${NAME}_out.tgz | grep -vc '/\$' > ${NAME}_out.n" \
    || { say "pack failed (try $try)"; continue; }
  scp -o StrictHostKeyChecking=no -i $K -P $PORT root@$HOST:/workspace/${NAME}_out.{tgz,md5,n} "$DL/" \
    || { say "scp failed (try $try)"; continue; }
  want=$(cat "$DL/${NAME}_out.md5"); got=$(md5 -q "$DL/${NAME}_out.tgz")
  rm -rf "$DL/x" && mkdir -p "$DL/x" && tar -xzf "$DL/${NAME}_out.tgz" -C "$DL/x" 2>/dev/null
  n=$(find "$DL/x" -type f ! -name "._*" | wc -l | tr -d ' ')  # exFAT adds ._ sidecars
  if [ "$want" = "$got" ] && [ "$n" = "$(cat "$DL/${NAME}_out.n")" ]; then ok=1; break; fi
  say "verify failed (try $try): md5 $want vs $got, files $n vs $(cat "$DL/${NAME}_out.n")"
done
if [ $ok != 1 ]; then say "ALERT pull not verified; pod $ID left running"; exit 1; fi
say "pulled and verified: $n files, md5 $got"

# GraphQL, not runpodctl: rest.runpod.io does not resolve on this network (Dec 2026)
if ! python3 "$REPO/pod/rp_terminate.py" "$ID" > /dev/null 2>&1; then say "ALERT pod $ID still listed after delete"; exit 2; fi
say "pod $ID deleted"
up
# merge: runs into the repo, job logs + status beside them, pod progress lines appended (pod clock is UTC)
cp -Rn "$DL/x/p2/runs/"* "$REPO/runs/"
rm -rf "$DL/jobs" && mv "$DL/x/jobs" "$DL/" && cp "$DL/x/status.txt" "$DL/x/joblist.txt" "$DL/"
new=$(grep -vxF -f "$REPO/logs/progress.md" "$DL/x/p2/logs/progress.md")
[ -n "$new" ] && { echo "- $(date '+%Y-%m-%d %H:%M') | pod | - | - | $NAME pod lines merged below (pod clock UTC)"; echo "$new"; } >> "$REPO/logs/progress.md"
nr=$(ls -d "$DL"/x/p2/runs/* | wc -l | tr -d ' '); nm=$(ls -d "$REPO"/runs/* | wc -l | tr -d ' ')
say "merged $nr pod runs (repo now $nm runs); $(cat "$DL/status.txt")"
find "$REPO/runs" "$DL" -name '._*' -delete 2>/dev/null

rm -rf "$DL/x"
echo DONE > "$DL/FINISHED"
