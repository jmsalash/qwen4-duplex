#!/usr/bin/env python3
"""Intelligibility check for a mouth served by llama-server (/tts): synthesize fixed sentences,
transcribe them with faster-whisper, report WER and timing. Same voice reference + seed for all
servers, so the baseline (original Qwen3-TTS) and qwen4-mouth variants are comparable.

Needs: pip install faster-whisper requests soundfile numpy torch
Usage: eval_mouth.py --server base=http://127.0.0.1:8091 --server v0=http://127.0.0.1:8092 \
                     --speaker ref.wav --speaker-text "..." --out DIR
"""
import argparse, base64, json, os, re, time

import requests

SENTENCES = [
    "Hi! I'm your local assistant. What can I do for you today?",
    "Sure, I've added the dentist appointment to your calendar for Thursday at ten thirty.",
    "The weather in Paris tomorrow looks mild, around eighteen degrees with a chance of rain in the afternoon.",
    "I found three flights under two hundred euros. The cheapest one leaves at seven fifteen in the morning.",
    "Give me a second while I check your email for anything from the university.",
    "Done! The report is saved as a PDF, and I've sent you a copy.",
    "Hmm, that website is asking for a payment, so I'll stop here and let you confirm it yourself.",
    "By the way, the price of the headphones you were watching dropped to seventy nine euros.",
    "Quantum computers use qubits, which can be in a superposition of zero and one at the same time.",
    "Sorry, I didn't catch that. Could you say it again?",
]

def norm(s):
    s = s.lower().replace("'", "")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return s.split()

def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)

ap = argparse.ArgumentParser()
ap.add_argument("--server", action="append", required=True, help="name=url")
ap.add_argument("--speaker")
ap.add_argument("--speaker-text")
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--whisper", default="small.en")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

from faster_whisper import WhisperModel  # noqa: E402
import numpy as np, soundfile as sf, torch  # noqa: E402

def load16k(path):  # avoid faster-whisper's PyAV decoder (version mismatch); linear resample is fine for ASR
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(x.mean(1))[None, None]
    n = int(round(x.shape[-1] * 16000 / sr))
    return torch.nn.functional.interpolate(x, size=n, mode="linear", align_corners=False)[0, 0].numpy()
asr = WhisperModel(a.whisper, device="cpu", compute_type="int8")

ref_b64 = base64.b64encode(open(a.speaker, "rb").read()).decode() if a.speaker else None
summary = {}
for spec in a.server:
    name, url = spec.split("=", 1)
    errs = words = 0
    t_total = audio_total = 0.0
    rows = []
    for i, text in enumerate(SENTENCES):
        body = {"input": text, "lang": "en", "seed": a.seed}
        if ref_b64:
            body["speaker_ref_b64"] = ref_b64
            if a.speaker_text:
                body["speaker_ref_text"] = a.speaker_text
        t0 = time.time()
        r = requests.post(url + "/tts", json=body, timeout=900)
        dt = time.time() - t0
        r.raise_for_status()
        path = f"{a.out}/{name}_{i:02d}.wav"
        open(path, "wb").write(r.content)
        segs, info = asr.transcribe(load16k(path), language="en", beam_size=5)
        hyp = " ".join(s.text.strip() for s in segs)
        e, n = wer(text, hyp)
        errs += e; words += n; t_total += dt; audio_total += info.duration
        rows.append({"i": i, "ref": text, "hyp": hyp, "wer": round(e / n, 3), "gen_s": round(dt, 2), "audio_s": round(info.duration, 2)})
        print(f"[{name}] {i}: WER {e}/{n}  gen {dt:.1f}s audio {info.duration:.1f}s | {hyp}", flush=True)
    summary[name] = {"wer": round(errs / words, 4), "errors": errs, "words": words,
                     "rtf": round(t_total / max(audio_total, 1e-6), 3), "audio_s": round(audio_total, 1)}
    json.dump(rows, open(f"{a.out}/{name}.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
