# Research: can Qwen4 drive the mouth directly?

The released system speaks with the **original Qwen3-TTS-12Hz-0.6B-Base**, fed with Qwen4's text one sentence at a
time. Before settling on that, three ways of tying the mouth more closely to Qwen4 were tried. None of them beat the
original in listening tests, so none is used. The code and the numbers are kept here because the negative results are
useful, and two findings about Qwen3-TTS training (below) apply to anyone fine-tuning it.

Everything here keeps Qwen4 frozen. Training ran on Colab with public data only.

## v0 and v1: the talker reads Qwen4's tokens

Idea: skip the Qwen3 tokenizer and feed the Qwen3-TTS talker **one row per Qwen4 token**. The rows come from a small
adapter: Qwen4 input embedding → Qwen3 text-embedding space → Qwen3-TTS's own frozen `text_projection`. The adapter
depends only on the token, so it folds into a lookup table. `tools/build_mouth_gguf.py` writes a normal GGUF
(Qwen4 vocabulary + 3,072 codec tokens) that stock llama.cpp serves through `/tts`, with no PyTorch at runtime.

| Mouth | What | WER (Whisper small.en, 10 sentences) |
|---|---|---|
| base | original Qwen3-TTS-0.6B, Qwen3 tokenizer (reference) | 5.8% |
| v0 | Qwen4 tokens, rows from an affine warm-start map only (`tools/warmstart_map.py`, no training) | 9.7% |
| v1 | trained adapter (`v1/colab`, 24k texts), all rows from the adapter | 20.6% (mangles names: "Telegram" → "Timmermole") |
| v1h | v1, but the exact original rows for the 131,586 token strings Qwen4 and Qwen3 share | 12.3% |

v0 already speaks intelligibly, but every variant is worse than simply detokenizing Qwen4's text and using the
original tokenizer. Runaway takes (no end-of-speech token, 40 s of babble) also showed up; the runtime now caps the
frames per sentence and retries once with another seed.

Two things found while building v1, both checked on real data:

- **Code-predictor alignment.** The code predictor for frame *k* must get the talker hidden state of the row *before*
  frame *k*, as in inference. On real codes the oracle cross-entropy is 4.58 that way, against 7.48 (about uniform)
  with the frame's own row, which is what Qwen's official `finetuning/sft_12hz.py` uses.
- **Losses are computed explicitly.** The models' `loss_function` is transformers' `ForCausalLMLoss`, which shifts
  labels itself, and the official SFT script passes labels that are already shifted.

## v2: the talker also listens to Qwen4's hidden state

Idea: speech should carry meaning (questions, emphasis, "read" vs "read"). The talker's input row becomes
*original text row + a small projection of Qwen4's hidden state* for that token, aligned through character offsets.
The projection starts at zero, so v2 starts exactly as good as the original.

- Hidden states: Qwen4 reads each transcript as one of the assistant's replies inside a conversation
  (`tools/dump_hidden.py`), through llama.cpp with the two patches in `patches/` (the full-width hyper-connection
  residual as the embeddings output, and base64 F16 output, about 10× faster than JSON floats). PCA to 1024 dims.
- Data: LibriTTS-R transcripts (about 106 h, 2,000+ speakers); audio encoded to 12 Hz codes on Colab.
- Training (`v2/colab`, H100, 2 epochs): only the projection.

Validation loss (teacher forcing, lower is better):

| | code 0 | codebooks 1–15 |
|---|---|---|
| base (original Qwen3-TTS) | 1.012 | 5.596 |
| v2 (real Qwen4 hidden states) | **0.860** (−15%) | **5.377** (−4%) |
| control (another utterance's hidden states) | 1.261 (+25%) | 5.506 |

The control shows the bridge really uses the hidden states. Generation (`v2/eval/eval_v2.py`, 20 sentences × 2
seeds, same seeds for both):

| | WER | speaker similarity mean / min | runaways | total speech |
|---|---|---|---|---|
| base | 4.2% | 0.978 / 0.963 | 0 | 171 s |
| v2 | 4.6% | 0.974 / 0.944 | 0 | 162 s |
| v2 at half strength | 4.6% | 0.977 | 0 | about 7% shorter than base |

**Blind A/B listening tests:** full strength, original preferred 15 to 5. Half strength, 7 to 4 for v2 with 9 ties,
not a clear win. v2 was shelved.

Likely cause: a lower loss on LibriTTS-R means a better prediction of audiobook narration by 535 book readers, not a
more natural assistant delivery, and it doesn't carry over to a different target voice. A next attempt would need
conversational, expressive speech in (or close to) the target voice, and a listening test before any runtime work.

## Also measured here: everything on one 16 GB GPU

Mouth v0 + Qwen4 Q4 + ears, all on one RTX 5080 (`results/gpu-20261216-2353/`):

| Measure | Result |
|---|---|
| VRAM | the mouth took 7.4 GB with the default 32k context; with `-c 4096` its KV cache is about 0.5 GB (mouth + Qwen4 + ears: 14.6 GB) |
| spoken question → first Qwen4 token (including the Whisper encoder) | 0.39 s average, 0.44 s max |
| Qwen4 decode | 45–60 tokens/s on short answers (speech needs about 5) |
| mouth speed | 5× faster than real time, 0.4–1.5 s per sentence |

## Files

| Path | What |
|---|---|
| `patches/` | llama.cpp patches for hidden-state export (`RESEARCH_PATCHES=1 scripts/build_llama.sh`) |
| `tools/fetch_qwen4_embed.py` | downloads only Qwen4's bf16 `embed_tokens` (1 GB) with an HTTP range request |
| `tools/warmstart_map.py` | affine map Qwen4 → Qwen3 embeddings over the shared token strings → v0 rows and the adapter's starting point |
| `tools/build_mouth_gguf.py` | Qwen3-TTS GGUF + Qwen4 tokenizer + rows → `qwen4-mouth-*.gguf` |
| `tools/prepare_texts.py` | v1 training texts: UltraChat 200k assistant turns, tokenized by Qwen4 |
| `tools/prepare_libritts.py`, `tools/dump_hidden.py` | v2 transcripts and Qwen4 hidden states |
| `v1/colab/`, `v2/colab/` | training notebooks and scripts (upload the folder to Drive, open the notebook) |
| `v1/run_after_colab.sh` | build v1 from the Colab rows and compare it with base and v0 |
| `v2/eval/eval_v2.py` | WER, speaker similarity and runaways for base vs v2 |
| `results/` | the raw numbers above (the sentences were written for an earlier assistant prototype, hence its name in them) |
