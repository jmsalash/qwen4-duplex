#!/usr/bin/env python3
"""Step 2: teacher data. The ORIGINAL Qwen3-TTS-0.6B-Base (its own Qwen3 text path) speaks every
training text in the assistant's voice (speaker embedding only = x_vector_only_mode, the same conditioning
llama.cpp uses at runtime when no reference transcript is given). The audio is re-encoded with the
12 Hz speech tokenizer into codes [frames, 16]. Bad takes (runaway/truncated, or ASR mismatch) are
dropped. Resumable: appends to OUT and skips texts already done.

Output JSONL lines: {"text", "q4_ids", "codes": [[16 ints] per frame], "asr_wer"}
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse, json, os, re

import librosa
import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--texts", required=True)
ap.add_argument("--voice", required=True, help="voice.wav")
ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=24)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--asr", default="distil-large-v3", help="faster-whisper model for filtering ('' = off)")
ap.add_argument("--max-wer", type=float, default=0.15)
ap.add_argument("--tmp", default="/content/tmp_teacher")
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()
os.makedirs(a.tmp, exist_ok=True)

items = [json.loads(l) for l in open(a.texts)]
if a.limit:
    items = items[: a.limit]
# every line records which voice made it; lines from another voice (or older lines without the tag) are dropped
import hashlib
voice_id = hashlib.sha1(open(a.voice, "rb").read()).hexdigest()[:12]
done = set()
if os.path.exists(a.out):
    lines = [json.loads(l) for l in open(a.out) if l.strip()]
    keep = [d for d in lines if d.get("voice") == voice_id]
    if len(keep) != len(lines):
        print(f"dropping {len(lines) - len(keep)} lines made with a different voice")
        with open(a.out, "w") as f:
            f.writelines(json.dumps(d) + "\n" for d in keep)
    done = {d["text"] for d in keep}
todo = [it for it in items if it["text"] not in done]
print(f"{len(items)} texts, {len(done)} done, {len(todo)} to go")
todo.sort(key=lambda it: len(it["text"].split()))

tts = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", device_map=a.device,
                                    dtype=torch.bfloat16 if a.device.startswith("cuda") else torch.float32, attn_implementation="sdpa")
codec = Qwen3TTSTokenizer.from_pretrained("Qwen/Qwen3-TTS-Tokenizer-12Hz", device_map=a.device)
prompt = tts.create_voice_clone_prompt(ref_audio=a.voice, x_vector_only_mode=True)
asr = None
if a.asr:
    from asr_util import load_whisper
    asr = load_whisper(a.asr, a.device)

def norm(s):
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower().replace("'", "")).split()

def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))

kept = dropped = 0
with open(a.out, "a") as fo:
    def synth(chunk):
        """generate with a frame cap; on CUDA OOM free memory and do the batch in halves"""
        max_words = max(len(it["text"].split()) for it in chunk)
        cap = int(12.5 * (max_words / 1.2 + 1.5)) + 12   # longer than this would be dropped by the rate filter anyway
        try:
            return tts.generate_voice_clone(text=[it["text"] for it in chunk], language=["English"] * len(chunk),
                                            voice_clone_prompt=prompt, max_new_tokens=cap)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(chunk) == 1:
                raise
            h = len(chunk) // 2
            print(f"OOM at batch {len(chunk)}, splitting", flush=True)
            w1, sr = synth(chunk[:h]); w2, _ = synth(chunk[h:])
            return list(w1) + list(w2), sr

    for s in range(0, len(todo), a.batch):
        chunk = todo[s:s + a.batch]
        wavs, sr = synth(chunk)
        paths = []
        for j, w in enumerate(wavs):
            p = f"{a.tmp}/{j}.wav"; sf.write(p, w, sr); paths.append(p)
        audio_codes = []
        for k in range(0, len(paths), 16):
            audio_codes += list(codec.encode(paths[k:k + 16]).audio_codes)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        for it, w, p, codes in zip(chunk, wavs, paths, audio_codes):
            codes = codes.cpu().numpy()
            n_words = len(it["text"].split())
            sec = len(w) / sr
            # speaking-rate sanity: ~1.2-5 words/s; outside that the take ran away or was cut short
            if not (0.6 * n_words / 5 <= sec <= n_words / 1.2 + 1.5) or codes.shape[0] < 5:
                dropped += 1; continue
            e = None
            if asr is not None:
                # pass audio as 16 kHz numpy: avoids faster-whisper's PyAV decoder (version clashes)
                a16 = librosa.resample(np.asarray(w, dtype=np.float32), orig_sr=sr, target_sr=16000)
                segs, _ = asr.transcribe(a16, language="en", beam_size=1)
                e = wer(it["text"], " ".join(x.text for x in segs))
                if e > a.max_wer:
                    dropped += 1; continue
            fo.write(json.dumps({"voice": voice_id, "text": it["text"], "q4_ids": it["q4_ids"],
                                 "codes": codes.astype(int).tolist(), "asr_wer": e}) + "\n")
            kept += 1
        fo.flush()
        print(f"{s + len(chunk)}/{len(todo)}  kept {kept}  dropped {dropped}", flush=True)
print("done", a.out)
