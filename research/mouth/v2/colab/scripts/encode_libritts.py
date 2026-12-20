#!/usr/bin/env python3
"""Mouth v2 data, audio side (Colab): download the LibriTTS-R parquet files the dump used, encode each utterance to
Qwen3-TTS 12 Hz codes, and compute one speaker embedding per speaker (mean over up to 6 of its utterances, with the
same speaker encoder llama.cpp/qwen-tts use for the reference clip at runtime).
Resumable per parquet file; each file is deleted after encoding.
Output: OUT/codes/<file>.pt {id: int16 [F, 16]}, OUT/speakers.pt {speaker: float [D]}
Usage: encode_libritts.py --meta hidden/train/meta.jsonl --meta hidden/val/meta.jsonl --out OUT"""
import argparse, glob, io, json, os, time
from collections import defaultdict

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer
from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

ap = argparse.ArgumentParser()
ap.add_argument("--meta", action="append", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--max-sec", type=float, default=20.0)
ap.add_argument("--tmp", default="/content/libritts_tmp")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--only-files", type=int, default=0, help="smoke tests: first N parquet files")
a = ap.parse_args()
os.makedirs(f"{a.out}/codes", exist_ok=True); os.makedirs(a.tmp, exist_ok=True)

want = defaultdict(dict)       # file -> {id: speaker}
for m in a.meta:
    for l in open(m):
        d = json.loads(l)
        want[d["file"]][d["id"]] = d["speaker"]
print(f"{sum(map(len, want.values()))} utterances in {len(want)} parquet files", flush=True)

codec = Qwen3TTSTokenizer.from_pretrained("Qwen/Qwen3-TTS-Tokenizer-12Hz", device_map=a.device)
tts = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", device_map=a.device, dtype=torch.bfloat16 if a.device.startswith("cuda") else torch.float32).model

spk_path = f"{a.out}/speakers.pt"
spk_wavs = defaultdict(list)    # speaker -> up to 6 waveforms (24 kHz)
spk = torch.load(spk_path) if os.path.exists(spk_path) else {}

def speaker_embedding(wavs):
    es = []
    for w in wavs:
        mel = mel_spectrogram(torch.from_numpy(w).unsqueeze(0), n_fft=1024, num_mels=128, sampling_rate=24000,
                              hop_size=256, win_size=1024, fmin=0, fmax=12000).transpose(1, 2)
        with torch.no_grad():
            es.append(tts.speaker_encoder(mel.to(a.device, tts.dtype))[0].float().cpu())
    return torch.stack(es).mean(0)

t0 = time.time()
files = sorted(want.items())[: a.only_files or None]
for n_done, (fn, ids) in enumerate(files):
    out_f = f"{a.out}/codes/{fn.replace('/', '__')}.pt"
    if os.path.exists(out_f) and all(s in spk for s in set(ids.values())):
        continue
    local = hf_hub_download("mythicinfinity/libritts_r", "data/" + fn, repo_type="dataset", local_dir=a.tmp)
    rows = [r for r in pq.read_table(local, columns=["id", "audio"]).to_pylist() if r["id"] in ids]
    codes = {}
    for s in range(0, len(rows), a.batch):
        chunk, wavs = rows[s:s + a.batch], []
        for r in chunk:
            w, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            if w.ndim > 1:
                w = w.mean(1)
            if sr != 24000:
                w = librosa.resample(w, orig_sr=sr, target_sr=24000)
            wavs.append(w[: int(a.max_sec * 24000)])
            sp = ids[r["id"]]
            if sp not in spk and len(spk_wavs[sp]) < 6 and len(w) > 2 * 24000:
                spk_wavs[sp].append(w)
        with torch.no_grad():
            enc = codec.encode(wavs, sr=24000)
        for r, c in zip(chunk, enc.audio_codes):
            codes[r["id"]] = c.to(torch.int16).cpu()
    torch.save(codes, out_f)
    for sp in set(ids.values()):
        if sp not in spk and spk_wavs[sp]:
            spk[sp] = speaker_embedding(spk_wavs[sp]); del spk_wavs[sp]
    torch.save(spk, spk_path)
    os.remove(local)
    print(f"[{n_done + 1}/{len(want)}] {fn}: {len(codes)} utterances, {len(spk)} speakers, {time.time() - t0:.0f}s", flush=True)
print("done")
