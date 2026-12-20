#!/usr/bin/env bash
# After the v1 Colab run: put out/mouth_v1_rows.safetensors and out/voice.wav into models/, then run this from the
# repository root. Builds qwen4-mouth GGUFs (v0, v1) and compares them with the original Qwen3-TTS (eval_mouth.py).
set -euo pipefail
cd "$(dirname "$0")/../../.."
for f in models/mouth_v1_rows.safetensors models/voice.wav; do [ -f $f ] || { echo "missing $f"; exit 1; }; done
docker run --rm -u $(id -u):$(id -g) -v $PWD/build/llama.cpp:/llama.cpp:ro -v $PWD/research/mouth:/mouth -v $PWD/models:/models \
  qwen4-duplex-tools python /mouth/tools/build_mouth_gguf.py \
  --tts-gguf /models/qwen3tts-0.6b-base-f16.gguf --qwen4-gguf /models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --rows /models/mouth_v1_rows.safetensors --out /models/qwen4-mouth-v1-f16.gguf
i=0
for m in qwen3tts-0.6b-base-f16.gguf qwen4-mouth-v0-f16.gguf qwen4-mouth-v1-f16.gguf; do
  docker rm -f mouth-eval-$i >/dev/null 2>&1 || true
  docker run -d --name mouth-eval-$i -p 127.0.0.1:$((8091 + i)):8080 -v $PWD/models:/m:ro --entrypoint /app/llama-server \
    qwen4-duplex-llama:cuda -m /m/$m --mmproj /m/mmproj-qwen3tts-0.6b-base-f16.gguf --host 0.0.0.0 --port 8080 -t 8 --tts-lang en >/dev/null
  i=$((i + 1))
done
sleep 30
pip install -q faster-whisper requests
python eval/eval_mouth.py --server base=http://127.0.0.1:8091 --server v0=http://127.0.0.1:8092 \
  --server v1=http://127.0.0.1:8093 --speaker models/voice.wav --out research/mouth/results/cpu-v1
docker rm -f mouth-eval-0 mouth-eval-1 mouth-eval-2 >/dev/null
