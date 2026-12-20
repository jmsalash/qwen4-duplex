#!/usr/bin/env bash
# For running the server outside Docker: fetch the in-page speech detector into qwen4_duplex/static/vad/
# (the Docker image does this itself).
set -euo pipefail
cd "$(dirname "$0")/../qwen4_duplex/static"; mkdir -p vad; cd vad
curl -sfLO https://raw.githubusercontent.com/SYSTRAN/faster-whisper/v1.2.1/faster_whisper/assets/silero_vad_v6.onnx
echo "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2  silero_vad_v6.onnx" | sha256sum -c -
for f in ort.wasm.min.js ort-wasm-simd-threaded.wasm ort-wasm-simd-threaded.mjs; do
  curl -sfLO https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/$f; done
