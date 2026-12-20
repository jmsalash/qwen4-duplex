#!/bin/bash
for f in /models/qwen3tts-0.6b-base-f16.gguf /models/mmproj-qwen3tts-0.6b-base-f16.gguf; do
  [ -r "$f" ] || { echo "missing $f (run ./duplex.sh models)"; exit 1; }
done
# The mouth: Qwen3-TTS-12Hz-0.6B-Base on llama-server /tts. A small context (one sentence per request) saves
# about 3.7 GB of VRAM compared with the default 32k, which goes to the brain instead.
exec /app/llama-server -m /models/qwen3tts-0.6b-base-f16.gguf --mmproj /models/mmproj-qwen3tts-0.6b-base-f16.gguf \
  --host 127.0.0.1 --port 8091 --tts-lang en -ngl 99 -c 4096
