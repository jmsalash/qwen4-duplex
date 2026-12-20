#!/usr/bin/env python3
"""Unattended voice choice: pick the VoiceDesign candidate that Whisper transcribes best (clearest
articulation), ties -> lowest index, and copy it to OUT/voice.wav. The candidates are kept, so a
different one can be chosen later by listening (notebook section 2) and re-running steps 3-5."""
import argparse, glob, re, shutil

import librosa
from faster_whisper import WhisperModel

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--asr", default="distil-large-v3")
a = ap.parse_args()

import os
from make_voice_text import DEFAULT_TEXT
tf = f"{a.out}/voice_text.txt"
text = open(tf).read() if os.path.exists(tf) else DEFAULT_TEXT
norm = lambda s: re.sub(r"[^a-z0-9 ]+", " ", s.lower().replace("'", "")).split()

def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))

from asr_util import load_whisper
asr = load_whisper(a.asr)
scores = []
for p in sorted(glob.glob(f"{a.out}/voice_candidate_*.wav")):
    x, _ = librosa.load(p, sr=16000)
    segs, _ = asr.transcribe(x, language="en", beam_size=5)
    w = wer(text, " ".join(s.text for s in segs))
    scores.append((w, p))
    print(f"{p}: WER {w:.3f}  ({len(x) / 16000:.1f}s)")
best = min(scores)[1]
shutil.copy(best, f"{a.out}/voice.wav")
print("picked", best)
