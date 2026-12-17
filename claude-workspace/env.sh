# Source me:  . claude-workspace/env.sh
# Wires the OpenVINO / ONNX Runtime build + runtime env for every linking cargo command.
# RV_VENV = a Python venv with openvino, openvino-genai, openvino-tokenizers, onnxruntime
# (create one with claude-workspace/setup-venv.sh). Default: the session scratchpad venv if it
# still exists, else ~/.rv-venv.
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${RV_VENV:-}" ]; then
  if [ -d /tmp/claude-0/s/776547701081/scratchpad/venv ]; then RV_VENV=/tmp/claude-0/s/776547701081/scratchpad/venv
  else RV_VENV="$HOME/.rv-venv"; fi
fi
export RV_VENV
_V="$(echo "$RV_VENV"/lib/python3.*/site-packages)"
export PATH="$RV_VENV/bin:$PATH"
# ORT: use the system-style linking path with the pip wheel's libonnxruntime (no download).
# ortlib = dir of libonnxruntime.so{,.1} links: inside the venv (setup-venv.sh) or next to it (the
# session scratchpad's layout).
if [ -d "$RV_VENV/ortlib" ]; then _ORT="$RV_VENV/ortlib"; else _ORT="$(dirname "$RV_VENV")/ortlib"; fi
export ORT_STRATEGY=system ORT_LIB_LOCATION="$_ORT" ORT_PREFER_DYNAMIC_LINK=1 ORT_SKIP_DOWNLOAD=1
export LD_LIBRARY_PATH="$_ORT:$_V/openvino/libs:$_V/openvino_genai:$_V/openvino_tokenizers/lib"
# Path of the lib unit-test binary (asks cargo, so it is never a stale or wrong binary):
#   B=$(rvbin); (timeout --foreground -s KILL 300 $B <filter> > /tmp/x.log 2>&1)
rvbin() {
  cargo test --lib --no-run --message-format=json 2>/dev/null | python3 -c '
import sys, json
for l in sys.stdin:
    try: m = json.loads(l)
    except ValueError: continue
    if m.get("reason") == "compiler-artifact" and m.get("executable") and m["profile"]["test"] and "lib" in m["target"]["kind"]:
        print(m["executable"])'
}
# Where throwaway logs go (the session scratchpad if it exists, else /tmp).
SCRATCH="${SCRATCH:-/tmp/claude-0/s/776547701081/scratchpad}"; [ -d "$SCRATCH" ] || SCRATCH=/tmp; export SCRATCH
