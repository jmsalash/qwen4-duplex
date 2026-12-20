#!/usr/bin/env bash
# Builds llama.cpp (CUDA, server) at a pinned commit with this project's patches, as the Docker image
# qwen4-duplex-llama:cuda. Uses llama.cpp's own .devops/cuda.Dockerfile.
#   CUDA_ARCH=120 scripts/build_llama.sh     # optional: build only for your GPU (here: RTX 50xx) to save time
set -euo pipefail
cd "$(dirname "$0")/.."
LLAMA_COMMIT=3be4d10d9b05bdd1ba0141400b40c03b48be4889
SRC=build/llama.cpp
if [ ! -d $SRC/.git ]; then
  mkdir -p build && git clone https://github.com/ggml-org/llama.cpp $SRC
fi
git -C $SRC fetch -q origin $LLAMA_COMMIT 2>/dev/null || true
git -C $SRC checkout -q -f $LLAMA_COMMIT
git -C $SRC reset -q --hard && git -C $SRC clean -qfd
for p in patches/*.patch; do echo "applying $p"; git -C $SRC apply "$PWD/$p"; done
if [ "${RESEARCH_PATCHES:-}" = 1 ]; then          # only for research/mouth (hidden-state export)
  for p in research/mouth/patches/*.patch; do echo "applying $p"; git -C $SRC apply "$PWD/$p"; done
fi
docker build -f $SRC/.devops/cuda.Dockerfile --target server \
  ${CUDA_ARCH:+--build-arg CUDA_DOCKER_ARCH=$CUDA_ARCH} -t qwen4-duplex-llama:cuda $SRC
