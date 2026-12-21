#!/usr/bin/env bash
# Downloads and prepares every model file into models/ (about 42 GB). Safe to re-run: finished steps are skipped.
#   Qwen4-35B-A3B UD-Q4_K_XL GGUF (unsloth)          brain
#   qwen4 vision mmproj (unsloth) + Ultravox audio   merged into one mmproj, so one server sees and hears
#   mmproj (ianblenke)
#   Qwen3-TTS-12Hz-0.6B-Base (Qwen)                  converted to GGUF (talker + codec) for llama.cpp /tts
#   a default voice: one LibriTTS-R clip (CC BY 4.0), unless models/voice.wav exists
# Needs Docker and build/llama.cpp (scripts/build_llama.sh). Everything runs in a small CPU container.
set -euo pipefail
cd "$(dirname "$0")/.."
M=$PWD/models; mkdir -p $M/hf
[ -d build/llama.cpp ] || { echo "run scripts/build_llama.sh first (it fetches llama.cpp)"; exit 1; }
docker build -q -t qwen4-duplex-tools -f scripts/Dockerfile.tools scripts >/dev/null
run() { docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e USER=duplex -e LOGNAME=duplex -e HF_HOME=/models/hf/.cache \
          -v $PWD/build/llama.cpp:/llama.cpp:ro -v $PWD/scripts:/scripts:ro -v $M:/models qwen4-duplex-tools "$@"; }

if [ ! -s $M/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf ] || [ ! -s $M/qwen4/mmproj-F16.gguf ]; then
  echo "== brain: Qwen4-35B-A3B (36 GB)"
  # (patterns only: given a file name, hf download ignores --include)
  run hf download unsloth/Qwen4-35B-A3B-GGUF --include 'UD-Q4_K_XL/*' --include mmproj-F16.gguf --local-dir /models/qwen4
fi
if [ ! -f $M/mmproj-qwen4-vision-ultravox-f16.gguf ]; then
  echo "== ears: Ultravox projector"
  run hf download ianblenke/qwen4-35b-a3b-ultravox-0.6 mmproj-qwen4-35b-a3b-ultravox-0.6-f16.gguf SHA256SUMS --local-dir /models/ultravox
  (cd $M/ultravox && grep mmproj SHA256SUMS | sha256sum -c -)
  echo "== one mmproj for vision + audio"
  run python /scripts/merge_mmproj.py /models/qwen4/mmproj-F16.gguf \
      /models/ultravox/mmproj-qwen4-35b-a3b-ultravox-0.6-f16.gguf /models/mmproj-qwen4-vision-ultravox-f16.gguf
fi
if [ ! -f $M/qwen3tts-0.6b-base-f16.gguf ] || [ ! -f $M/mmproj-qwen3tts-0.6b-base-f16.gguf ]; then
  echo "== mouth: Qwen3-TTS-12Hz-0.6B-Base"
  run hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir /models/hf/Qwen3-TTS-12Hz-0.6B-Base
fi
[ -f $M/qwen3tts-0.6b-base-f16.gguf ] || run python convert_hf_to_gguf.py /models/hf/Qwen3-TTS-12Hz-0.6B-Base \
  --outtype f16 --outfile /models/qwen3tts-0.6b-base-f16.gguf
[ -f $M/mmproj-qwen3tts-0.6b-base-f16.gguf ] || run python convert_hf_to_gguf.py /models/hf/Qwen3-TTS-12Hz-0.6B-Base \
  --mmproj --outtype f16 --outfile /models/mmproj-qwen3tts-0.6b-base-f16.gguf
if [ ! -f $M/voice.wav ]; then
  echo "== default voice: one LibriTTS-R clip (CC BY 4.0); put your own models/voice.wav to change it"
  run python /scripts/get_voice.py /models/voice.wav
fi
for f in qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
         mmproj-qwen4-vision-ultravox-f16.gguf qwen3tts-0.6b-base-f16.gguf mmproj-qwen3tts-0.6b-base-f16.gguf voice.wav; do
  [ -s "$M/$f" ] || { echo "!! models/$f is missing after the download: check the messages above"; exit 1; }
done
echo "done: $(du -shL $M | cut -f1) in models/"
