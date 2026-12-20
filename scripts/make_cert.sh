#!/usr/bin/env bash
# A self-signed certificate, so phones and other PCs on your network get the microphone (browsers allow it only
# on https or localhost). Your browser will warn once; accept it for this address.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p certs
IP=${1:-$(hostname -I | awk '{print $1}')}
openssl req -x509 -newkey rsa:2048 -nodes -days 825 -subj "/CN=qwen4-duplex" \
  -addext "subjectAltName=IP:$IP,DNS:localhost,IP:127.0.0.1" -keyout certs/key.pem -out certs/cert.pem 2>/dev/null
echo "certs/cert.pem for https://$IP:8443"
