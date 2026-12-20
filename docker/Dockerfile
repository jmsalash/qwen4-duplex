# qwen4-duplex in one container: the brain (Qwen4 + vision/audio mmproj), the mouth (Qwen3-TTS), both on the
# patched llama-server, and the web server. Build context: the repository root.
#   docker build -f docker/Dockerfile -t qwen4-duplex .
FROM qwen4-duplex-llama:cuda

ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends supervisor curl ca-certificates python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir "aiohttp>=3.9"

# speech detection in the page: Silero VAD v6 (MIT) and onnxruntime-web 1.22.0 (MIT), checked by hash
ADD --checksum=sha256:4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2 \
    https://raw.githubusercontent.com/SYSTRAN/faster-whisper/v1.2.1/faster_whisper/assets/silero_vad_v6.onnx /opt/vad/
ADD https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.wasm.min.js \
    https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort-wasm-simd-threaded.wasm \
    https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort-wasm-simd-threaded.mjs /opt/vad/

COPY pyproject.toml README.md LICENSE /src/
COPY qwen4_duplex /src/qwen4_duplex
RUN /opt/venv/bin/pip install --no-cache-dir /src && rm -rf /src \
    && ln -s /opt/vad "$(/opt/venv/bin/python -c 'import qwen4_duplex,os;print(os.path.dirname(qwen4_duplex.__file__))')/static/vad" \
    && chmod -R a+rX /opt/vad
COPY docker/supervisord.conf /etc/supervisor/conf.d/duplex.conf
COPY docker/run-llm.sh docker/run-mouth.sh /opt/duplex/

RUN useradd -r -m -s /usr/sbin/nologin duplex          # a system account: leaves uids 1000+ free for images built on this one
EXPOSE 8443
ENTRYPOINT ["/usr/bin/supervisord", "-n", "-c", "/etc/supervisor/supervisord.conf"]
