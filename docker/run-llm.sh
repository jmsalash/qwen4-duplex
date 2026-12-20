#!/bin/bash
for f in /models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf /models/mmproj-qwen4-vision-ultravox-f16.gguf; do
  [ -r "$f" ] || { echo "missing $f (run ./duplex.sh models)"; exit 1; }
done
# The brain: Qwen4-35B-A3B with the merged vision + Ultravox mmproj (sees and hears in the same pass).
# The mouth loads first so --fit sees how much GPU memory is really left; the rest of the experts go to RAM.
#   --checkpoint-min-step 256 / --cache-ram: Qwen4 is hybrid recurrent, so a reused prompt needs saved state
#     checkpoints; a big host cache keeps long conversations from being re-read every turn.
#   --spec-type draft-mtp: Qwen4's own multi-token-prediction head drafts 2 tokens ahead.
until curl -sf 127.0.0.1:8091/health >/dev/null; do sleep 2; done
exec /app/llama-server -m /models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --mmproj /models/mmproj-qwen4-vision-ultravox-f16.gguf \
  --jinja --ctx-size ${LLM_CTX:-32768} --parallel 1 --flash-attn on --fit on --checkpoint-min-step 256 \
  --cache-ram ${CACHE_RAM:-8192} --spec-type draft-mtp --spec-draft-n-max 2 \
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 --host 127.0.0.1 --port 8090
