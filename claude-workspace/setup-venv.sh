#!/usr/bin/env bash
# Build the venv env.sh expects: OpenVINO GenAI 2026.5.1 + ONNX Runtime, plus the ortlib links.
# Network: needs pypi.org (allowed in the session proxy). Takes a few minutes.
set -euo pipefail
RV_VENV="${RV_VENV:-$HOME/.rv-venv}"
python3 -m venv "$RV_VENV"
"$RV_VENV/bin/pip" install -q openvino==2026.5.1 openvino-genai==2026.5.1.0 \
  openvino-tokenizers==2026.5.1.0 onnxruntime==1.32.0
SP="$(echo "$RV_VENV"/lib/python3.*/site-packages)"
mkdir -p "$RV_VENV/ortlib"
ln -sf "$SP"/onnxruntime/capi/libonnxruntime.so.1.32.0 "$RV_VENV/ortlib/libonnxruntime.so"
ln -sf "$SP"/onnxruntime/capi/libonnxruntime.so.1.32.0 "$RV_VENV/ortlib/libonnxruntime.so.1"
echo "venv ready: $RV_VENV  (now: . claude-workspace/env.sh)"
