"""Terminate a RunPod pod through the GraphQL API (rest.runpod.io / runpodctl fail on this network) and exit 0 only
if the pod is no longer listed. The key is read from ~/.runpod/config.toml and never printed.
  python3 pod/rp_terminate.py <pod_id>"""
import json, pathlib, re, sys, time, urllib.request
key = re.search(r"api_?key\s*=\s*['\"]([^'\"]+)['\"]", (pathlib.Path.home() / ".runpod/config.toml").read_text(), re.I).group(1)
def gql(q):
    r = urllib.request.Request("https://api.runpod.io/graphql?api_key=" + key, data=json.dumps({"query": q}).encode(),
                               headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    return json.load(urllib.request.urlopen(r, timeout=60))
pid = sys.argv[1]
for _ in range(3):
    try:
        gql('mutation { podTerminate(input:{podId:"%s"}) }' % pid)
    except Exception as e:
        print("terminate error", type(e).__name__)
    time.sleep(15)
    pods = [p["id"] for p in gql("query { myself { pods { id } } }")["data"]["myself"]["pods"]]
    if pid not in pods:
        print("terminated"); sys.exit(0)
sys.exit(1)
