#!/usr/bin/env bash
# qwen4-duplex
#   ./duplex.sh up         start it at http://localhost:8443 (https://<this-pc>:8443 with certs/). The first time it
#                          also builds the image and downloads the models (~42 GB), unattended: leave it running.
#   ./duplex.sh down | logs | status
#   ./duplex.sh build      rebuild the image          ./duplex.sh models   fetch/prepare models again if missing
set -euo pipefail
cd "$(dirname "$0")"
NAME=qwen4-duplex
MODELS=(qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
        mmproj-qwen4-vision-ultravox-f16.gguf qwen3tts-0.6b-base-f16.gguf mmproj-qwen3tts-0.6b-base-f16.gguf voice.wav)
case "${1:-}" in
  build)  scripts/build_llama.sh && docker build -f docker/Dockerfile -t $NAME . ;;
  models) scripts/get_models.sh ;;
  up)
    command -v docker >/dev/null || { echo "Docker is needed: https://docs.docker.com/engine/install/"; exit 1; }
    docker info 2>/dev/null | grep -qi nvidia || echo "note: the NVIDIA Container Toolkit doesn't seem to be set up" \
      "(https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)"
    docker image inspect $NAME >/dev/null 2>&1 || { echo "== building the image (first time only)"; $0 build; }
    ready=1; for f in "${MODELS[@]}"; do [ -f "models/$f" ] || ready=0; done
    [ $ready = 1 ] || { echo "== downloading and preparing the models (first time only)"; scripts/get_models.sh; }
    for f in "${MODELS[@]}"; do [ -s "models/$f" ] || { echo "models/$f is missing: ./duplex.sh models"; exit 1; }; done
    TLS=(); [ -f certs/cert.pem ] && TLS=(-v "$PWD/certs:/certs:ro" -e DUPLEX_CERT=/certs/cert.pem -e DUPLEX_KEY=/certs/key.pem)
    docker rm -f $NAME >/dev/null 2>&1 || true
    docker run -d --name $NAME --gpus all --restart unless-stopped -p 8443:8443 \
      -e LLM_CTX -e CACHE_RAM -e DUPLEX_VOICE=/models/voice.wav "${TLS[@]}" -v "$PWD/models:/models:ro" $NAME >/dev/null
    echo -n "loading the models"
    for i in $(seq 400); do                       # up to 20 min (the first load reads 36 GB from disk)
      docker exec $NAME curl -sf 127.0.0.1:8090/health >/dev/null 2>&1 && break
      # a part that can't start stops the container; don't let Docker's restart policy loop on it
      if [ "$(docker inspect -f '{{.RestartCount}} {{.State.Running}}' $NAME)" != "0 true" ]; then
        echo; docker logs --tail 40 $NAME; docker rm -f $NAME >/dev/null; echo "failed to start (log above)"; exit 1; fi
      [ $i = 400 ] && { echo; echo "not ready after 20 min: ./duplex.sh logs"; exit 1; }
      echo -n .; sleep 3; done
    echo; if [ -f certs/cert.pem ]; then echo "ready: https://$(hostname -I | awk '{print $1}'):8443"
    else echo "ready: http://localhost:8443  (from another device: scripts/make_cert.sh, then ./duplex.sh up again)"; fi ;;
  down)   docker rm -f $NAME ;;
  logs)   docker logs -f --tail 100 $NAME ;;
  status) docker ps -a -f name=^$NAME$; docker exec $NAME supervisorctl status 2>/dev/null || true ;;
  *) sed -n 2,6p "$0"; exit 1 ;;
esac
