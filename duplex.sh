#!/usr/bin/env bash
# qwen4-duplex: build, start, stop.
#   ./duplex.sh build      patched llama.cpp image + the qwen4-duplex image
#   ./duplex.sh models     download and prepare models/ (~42 GB)
#   ./duplex.sh up         start it: https://<this-pc>:8443 (or http://localhost:8443 without certs/)
#   ./duplex.sh down | logs | status
set -euo pipefail
cd "$(dirname "$0")"
NAME=qwen4-duplex
case "${1:-}" in
  build)  scripts/build_llama.sh && docker build -f docker/Dockerfile -t $NAME . ;;
  models) scripts/get_models.sh ;;
  up)
    [ -f models/voice.wav ] || { echo "models/voice.wav is missing (see 'The voice' in README.md)"; exit 1; }
    TLS=(); [ -f certs/cert.pem ] && TLS=(-v "$PWD/certs:/certs:ro" -e DUPLEX_CERT=/certs/cert.pem -e DUPLEX_KEY=/certs/key.pem)
    docker rm -f $NAME >/dev/null 2>&1 || true
    docker run -d --name $NAME --gpus all --restart unless-stopped -p 8443:8443 \
      -e LLM_CTX -e CACHE_RAM -e DUPLEX_VOICE=/models/voice.wav "${TLS[@]}" -v "$PWD/models:/models:ro" $NAME >/dev/null
    echo -n "loading the models"
    for i in $(seq 400); do                       # up to 20 min (the first load reads 36 GB from disk)
      docker exec $NAME curl -sf 127.0.0.1:8090/health >/dev/null 2>&1 && break
      docker ps -q -f name=^$NAME$ | grep -q . || { echo; docker logs --tail 40 $NAME; exit 1; }
      [ $i = 400 ] && { echo; echo "not ready after 20 min: ./duplex.sh logs"; exit 1; }
      echo -n .; sleep 3; done
    echo; echo "ready: $([ -f certs/cert.pem ] && echo https || echo http)://$(hostname -I | awk '{print $1}'):8443" ;;
  down)   docker rm -f $NAME ;;
  logs)   docker logs -f --tail 100 $NAME ;;
  status) docker ps -a -f name=^$NAME$; docker exec $NAME supervisorctl status 2>/dev/null || true ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
