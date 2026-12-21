# qwen4-duplex

Talk to **Qwen4-35B-A3B** with your voice and hear it answer, on one 16 GB GPU, with nothing leaving your machine.
You can interrupt it at any time.

- **No speech recognizer in between.** Your audio goes straight into Qwen4 through an Ultravox audio projector, so the
  model that answers is the one that heard you. It still sees images, and it can call tools from a spoken request.
- **Speaks while it thinks.** Each finished sentence of Qwen4's reply is spoken by Qwen3-TTS while Qwen4 keeps
  writing. The first sound comes 0.8–1.9 s after the end of your sentence is detected.
- **Barge-in.** Speech detection runs in the browser. When you talk over the assistant, its voice is lowered at once
  and stops if you keep going. Qwen4 learns that it was cut off, and where.
- **Plain llama.cpp underneath.** Brain and mouth are both `llama-server` processes. The only changes are two small
  patches for the audio projector, and there is no PyTorch at runtime.

```
 browser                                    one container (llama.cpp + Python)
┌──────────────────────┐   WAV (16 kHz)   ┌────────────────────────────────────────────────────────────────┐
│ mic → Silero VAD     │ ───────────────▶ │ qwen4_duplex.server                                            │
│ (start/end of speech,│                  │   │ audio + image + history                                    │
│  barge-in)           │                  │   ▼                                                            │
│                      │                  │ llama-server :8090  Qwen4-35B-A3B Q4                           │
│                      │                  │   whisper-large-v3-turbo encoder → Ultravox projector → Qwen4  │
│                      │                  │   (+ Qwen4's own vision projector, merged into one mmproj)     │
│                      │                  │   │ streamed text, sentence by sentence                        │
│                      │  NDJSON events   │   ▼                                                            │
│ gapless playback  ◀──│ ◀─────────────── │ llama-server :8091  Qwen3-TTS-12Hz-0.6B-Base (/tts)            │
└──────────────────────┘ text, audio, ... │   cloned voice from a short reference WAV                      │
                                          └────────────────────────────────────────────────────────────────┘
```

## How it was built

### Ears: audio straight into Qwen4

Qwen4-35B-A3B is a text and vision model. To make it hear, we use the
[Ultravox](https://github.com/fixie-ai/ultravox) v0.6 projector that
[ianblenke/qwen4-35b-a3b-ultravox-0.6](https://huggingface.co/ianblenke/qwen4-35b-a3b-ultravox-0.6) trained for
it: a frozen Whisper-large-v3-turbo encoder, a 46M-parameter projector, and frozen Qwen4. That project publishes the
projector as a llama.cpp mmproj and two llama.cpp patches. We rebuilt them against a newer llama.cpp
(`patches/`; the first applied as is, the second had to be ported by hand):

1. `0001`: llama.cpp padded the stacked audio frames with a bit mask that only works for power-of-two strides
   (Whisper-large stacks 8 × 1280).
2. `0002`: llama.cpp encodes a full 30-second Whisper window, but the projector was trained on embeddings trimmed to
   the real clip length, so the silent padding is dropped.

Qwen4 also keeps its eyes. llama.cpp loads one mmproj per model, so `scripts/merge_mmproj.py` merges Qwen4's vision
projector and the Ultravox audio projector into one file with both modalities (tensor names don't overlap; the script
checks). One `llama-server` then takes audio, images and text in the same request.

Two settings matter:
- **Thinking off** (`chat_template_kwargs: {"enable_thinking": false}`). The projector was trained that way. With
  thinking on, the model tends to describe what it heard instead of answering it.
- **Tools work from speech.** A spoken "What's the weather in Paris tomorrow?" with a `get_weather` tool produces
  the right tool call.

### Brain: the stock Qwen4 GGUF

The [unsloth UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (36 GB), unchanged. With
`--fit on`, llama.cpp keeps what fits on the GPU and runs the rest of the experts from system RAM. Qwen4's own
multi-token-prediction head drafts 2 tokens ahead (`--spec-type draft-mtp`). Since only ~3B parameters are active,
it decodes at 34–51 tokens/s on an RTX 5080 while the mouth is speaking, and speech needs about 5.

Qwen4 is a hybrid recurrent model, which matters for latency. llama.cpp can only reuse a cached prompt from a saved
state checkpoint, so any change early in the conversation means re-reading all of it. The server keeps the prefix
stable:
- The system prompt never changes between turns. The time goes into each user message, not the system prompt.
- Old turns are dropped rarely and many at once (`trim_history`), not one by one every turn.
- A conversation is pinned to one server slot (`id_slot`).
- With `--checkpoint-min-step 256` and a large `--cache-ram`, a follow-up turn re-reads only the new audio, not the
  history.

### Mouth: Qwen3-TTS on llama.cpp

[Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) converted with llama.cpp's own
`convert_hf_to_gguf.py` (the talker, and the speech tokenizer as an mmproj) and served by `llama-server --tts-lang en`.
The voice is cloned from a few seconds of reference audio sent with each request. On the GPU it runs about 5× faster
than real time, 0.4–1.5 s per sentence. A small context (`-c 4096`, one sentence per request) saves about 3.7 GB of
VRAM compared with the default, and that memory goes to Qwen4.

Getting from text to sound quickly (`qwen4_duplex/speech.py`, `engine.py`):
- **Sentence streaming.** Finished sentences are cut off Qwen4's token stream and spoken while it keeps generating.
  The first chunk is cut at a comma or dash once it has 4 words, so speech starts sooner.
- **Cleanup.** Markdown, links and symbols the voice can't say are removed, and accented letters keep their base
  letter.
- **Runaway guard.** Now and then Qwen3-TTS doesn't emit its end-of-speech token and keeps babbling. Each sentence
  gets a frame budget based on its word count, and a take that hits it is redone once with another seed.
- **Noise trim.** It sometimes adds up to ~1.5 s of low hiss before the first word. Frames quieter than 12% of the
  loudest are cut from both ends. Whisper confirmed that no words were lost.

We also tried to make Qwen4 drive the mouth more directly: Qwen3-TTS reading Qwen4's tokens, and a version
conditioned on Qwen4's hidden states. None of them beat the original in blind listening tests, so the original is
used. The code, the numbers, and two findings about fine-tuning Qwen3-TTS are in
[`research/mouth`](research/mouth/README.md).

### Duplex: turn-taking and interruptions

- **Speech detection in the browser.** [Silero VAD](https://github.com/snakers4/silero-vad) v6 runs in the page
  through onnxruntime-web (about 1 ms per 32 ms chunk), so typing, coughs and fans don't start a turn. One second of
  silence ends a message, because people pause in the middle of a request. If the model can't load, a loudness and
  zero-crossing filter takes over.
- **Barge-in without false alarms.** While the assistant talks, your voice must also be clearly louder than the room,
  so its own voice leaking into the mic doesn't count. A possible interruption first lowers the assistant to 20%
  volume. Only after about 0.4 s of real speech is playback stopped and the request cancelled.
- **Interruptions are remembered.** A cancelled turn keeps the text already spoken, marked `[interrupted]`, and
  unanswered tool calls get an "interrupted" result. Qwen4 knows what you heard, and the next prompt still matches the
  cache.
- **Gapless playback.** Each sentence's audio is scheduled right after the previous one on the Web Audio clock.

## Results

RTX 5080 (16 GB), Qwen4 UD-Q4_K_XL with the rest of the experts in system RAM:

| | |
|---|---|
| Ears: LibriSpeech test-clean, first 10 utterances | WER 3.14% (Whisper normalizer), matching the projector's published figure |
| Spoken question → first Qwen4 token (including the Whisper encoder), in a conversation | 0.44–0.46 s |
| Qwen4 decode while the mouth speaks | 34–51 tokens/s |
| Mouth speed | 5× faster than real time |
| End of speech detected → first sound | 0.84–1.87 s (the first turn after a start: 2.7 s; detection itself waits for 1 s of silence) |
| Prompt per follow-up turn | about 31 tokens: only the new audio is read, the history comes from the cache |
| VRAM, everything | 14.7 GB |

The WER sample is small: it checks that the ported patches reproduce the published numbers, not the projector's
accuracy. The [projector's model card](https://huggingface.co/ianblenke/qwen4-35b-a3b-ultravox-0.6) has the full
evaluation.

## Limitations

- **Turn-based full duplex.** You can interrupt at any time, but the model doesn't listen while it speaks, and it
  doesn't backchannel ("mm-hm") the way end-to-end models such as Moshi do.
- **English voice.** Qwen4 understands other languages through the ears (the projector was trained on English, so
  accuracy varies), but it always answers in English because the voice is set to English.
- **Ears trained on read speech** (LibriSpeech and Common Voice). Noisy rooms and far-field microphones are harder.
- **Needs 16 GB of VRAM and 64 GB of system RAM** (tested) for the Q4 brain. A smaller quant needs less.

## Quick start

You need Linux, an NVIDIA GPU with 16 GB, Docker with the NVIDIA container toolkit, 64 GB of system RAM and about
60 GB of disk.

```bash
git clone https://github.com/jmsalash/qwen4-duplex && cd qwen4-duplex
./duplex.sh up           # → http://localhost:8443
```

The first `up` does everything else unattended:
1. It builds llama.cpp at a pinned commit with `patches/`, then the qwen4-duplex image (15–40 min, depending on the CPU).
2. It downloads the models from their original repositories and prepares them in `models/` (about 42 GB): the merged
   vision and audio projector, and Qwen3-TTS converted to GGUF. All of this runs in Docker, so nothing else is
   installed.

On our 24-core PC that took about 45 minutes, 30 of them for the 36 GB download, so it depends mostly on your
connection. Later `up`s take between 20 seconds and a few minutes, while the models load.

**The voice.** By default the assistant speaks with the voice of one
[LibriTTS-R](https://www.openslr.org/141/) recording (CC BY 4.0, speaker 84), fetched during setup. To use another
voice, replace `models/voice.wav` with a clean recording of one person, a few seconds long, at any sample rate, and run
`./duplex.sh up` again. Only use a voice you have the right to use, such as your own or one from a TTS model whose
licence allows it.

**From another device.** Browsers only give a page the microphone on `https://` or on `localhost`. Run
`scripts/make_cert.sh` (self-signed, for this PC's address) before `./duplex.sh up`, open `https://<this-pc>:8443`,
and accept the warning once.

`./duplex.sh logs | status | down`. Set `LLM_CTX` (default 32768) or `CACHE_RAM` (MB, default 8192) for longer
conversations.

## Use it from your own code

`qwen4_duplex` is a small Python package (only dependency: aiohttp). `run_turn` takes one user turn (audio, image or
text) and streams events back while it calls your tools:

```python
from qwen4_duplex import LLM, Mouth, run_turn

llm = LLM("http://127.0.0.1:8090")
mouth = Mouth("http://127.0.0.1:8091", open("voice.wav", "rb").read())

async def run_tool(name, args_json):          # your tools
    return {"temp_c": 18} if name == "get_weather" else {"error": "unknown tool"}

new_msgs = await run_turn(http, llm=llm, mouth=mouth, system=SYSTEM, history=history,
                          content=[{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}],
                          send=send_event, tools=TOOLS, run_tool=run_tool,
                          on_finish=lambda msgs, said, interrupted, first_audio: history.extend(msgs))
```

Events: `first_token`, `text`, `audio` (a base64 WAV per sentence), `tool`, `tool_result`, `done` and `error`, one JSON
object per line. `qwen4_duplex/server.py` is the complete example, and `qwen4_duplex/static/duplex.js` is the
browser side (VAD, barge-in, playback) for your own page.

## Evaluate

| | |
|---|---|
| `eval/gpu_bench.py` | time to first token and decode speed for spoken questions (`--llm http://127.0.0.1:8090 --clips DIR`) |
| `eval/eval_mouth.py` | intelligibility of the mouth: fixed sentences → `/tts` → faster-whisper → WER |
| Ears WER | `scripts/lcpp_wer.py` from the [projector's repository](https://github.com/ianblenke/qwen4-35b-a3b-ultravox-0.6), pointed at port 8090 |

## Repository

| Path | What |
|---|---|
| `patches/` | the two llama.cpp patches, for commit `3be4d10d9` |
| `scripts/` | `build_llama.sh`, `get_models.sh`, `merge_mmproj.py`, `make_cert.sh` |
| `docker/` | the single container: brain, mouth, server (supervisord) |
| `qwen4_duplex/` | the turn engine, the demo server, and the browser client |
| `eval/` | latency and mouth benchmarks |
| `tests/` | the turn engine against fake llama-servers, no GPU needed (`python -m pytest tests/`) |
| `research/mouth/` | experiments to drive the mouth from Qwen4 directly (not used) |

## Credits

This project's own code is Apache-2.0 (`LICENSE`). It builds on:

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT): runs both models. This repository only carries
  patches.
- **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** and
  **[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)** by the Qwen team (Apache-2.0). The GGUF of Qwen4 is by
  [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
- **[qwen4-35b-a3b-ultravox-0.6](https://github.com/ianblenke/qwen4-35b-a3b-ultravox-0.6)** by Ian Blenke
  (Apache-2.0, per its model card): the audio projector and the original versions of both llama.cpp patches. It is built on
  [Ultravox](https://github.com/fixie-ai/ultravox) by Fixie.ai (MIT) and the Whisper encoder by OpenAI (MIT).
- **[Silero VAD](https://github.com/snakers4/silero-vad)** (MIT) and
  **[onnxruntime-web](https://github.com/microsoft/onnxruntime)** (MIT), downloaded when the image is built.
- **[LibriTTS-R](https://www.openslr.org/141/)** (CC BY 4.0): the default voice is one of its recordings (speaker
  84, utterance 84_121550_000064_000000), fetched during setup.

See `NOTICE` for details. The research experiments also used LibriTTS-R,
[UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (MIT) and
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT).

### References

- Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper), 2022.
- Panayotov et al., *LibriSpeech: an ASR corpus based on public domain audio books*, ICASSP 2015.
- Koizumi et al., *LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus*, Interspeech 2023.
- Hu et al. (Qwen Team), *Qwen3-TTS Technical Report*, arXiv:2601.15621, 2026.
