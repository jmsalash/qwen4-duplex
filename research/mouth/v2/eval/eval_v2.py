#!/usr/bin/env python3
"""Mouth v2 listening test: the same sentences spoken by the original Qwen3-TTS (base) and by v2 (bridge on qwen4's
hidden states), same voice, same seeds. Generation uses the exact input layout v2 was trained on (LayoutV2: all text
rows first, then audio frames; Qwen3-TTS's own non-streaming mode) and the library's own sampling loop.

Scores: WER (faster-whisper small.en), speaker similarity to the voice reference (Qwen3-TTS speaker encoder, cosine),
duration. Writes OUT/<mode>_<id>_<seed>.wav, OUT/results.jsonl, OUT/summary.json.
Usage: eval_v2.py --hidden DIR --bridge FILE --voice WAV --out DIR [--seeds 2] [--device cpu]"""
import argparse, json, os, re, sys, time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "colab", "scripts"))
from common_v2 import Bridge, LayoutV2, align  # noqa: E402
from qwen_tts import Qwen3TTSModel  # noqa: E402
from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hidden", required=True)
ap.add_argument("--bridge", required=True)
ap.add_argument("--voice", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--device", default="cpu")
ap.add_argument("--whisper", default="small.en")
ap.add_argument("--scale", type=float, default=1.0, help="bridge strength (1 = as trained)")
ap.add_argument("--modes", default="base,v2", help="comma list of base, v2")
ap.add_argument("--tag", default="v2", help="file/summary name for the v2 mode")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_num_threads(os.cpu_count())

tts = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", device_map=a.device, dtype=torch.float32)
model = tts.model
model.eval()
L = LayoutV2(model, tts.processor, a.device)
bridge = Bridge(d_out=model.config.talker_config.hidden_size)
bridge.load_state_dict(load_file(a.bridge))
bridge.eval()


def load_wav(p):
    w, sr = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w.mean(1)
    if sr != 24000:
        import librosa
        w = librosa.resample(w, orig_sr=sr, target_sr=24000)
    return w


@torch.no_grad()
def spk_embed(w):
    mel = mel_spectrogram(torch.from_numpy(w).unsqueeze(0), n_fft=1024, num_mels=128, sampling_rate=24000,
                          hop_size=256, win_size=1024, fmin=0, fmax=12000).transpose(1, 2)
    return model.speaker_encoder(mel.to(a.device, model.dtype))[0].float()


voice = spk_embed(load_wav(a.voice))

# test items with their aligned qwen4 hidden states (same procedure as train_v2.load)
shards = {}
items = []
for l in open(f"{a.hidden}/meta.jsonl"):
    m = json.loads(l)
    if m["shard"] not in shards:
        shards[m["shard"]] = load_file(f"{a.hidden}/hidden_{m['shard']:04d}.safetensors")
    sh = shards[m["shard"]]
    q3, offs = L.tokenize(m["text"])
    idx = align(m["text"], m["pieces"], offs)
    assert idx is not None, m["text"]
    s, e = sh["starts"][m["index"]].item(), sh["starts"][m["index"] + 1].item()
    items.append({"id": m["id"], "text": m["text"], "q3_ids": q3, "h": sh["h"][s:e][idx]})


@torch.no_grad()
def prefix(it, use_bridge):
    role = L.text_rows(torch.tensor(L.role_ids, device=a.device))
    body = L.text_rows(torch.tensor(it["q3_ids"], device=a.device))
    if use_bridge:
        body = body + a.scale * bridge(it["h"].to(a.device)).to(body.dtype)
    head = torch.stack([L.tts_pad + L.c_think, L.tts_pad + L.c_think_b, L.tts_pad + L.c_lang, L.tts_pad + L.c_think_e,
                        L.tts_pad + voice, L.tts_bos + L.c_pad])
    tail = torch.stack([L.tts_eos + L.c_pad, L.tts_pad + L.c_bos])
    return torch.cat([role, head, body + L.c_pad, tail], 0).unsqueeze(0)


@torch.no_grad()
def speak(it, use_bridge, seed):
    x = prefix(it, use_bridge)
    pad = L.tts_pad.view(1, 1, -1)
    words = len(it["text"].split())
    tcfg = model.config.talker_config
    cap = int(12.5 * (words / 1.2 + 1.5)) + 12   # same frame cap as the runtime
    torch.manual_seed(seed)
    r = model.talker.generate(
        inputs_embeds=x, attention_mask=torch.ones(1, x.shape[1], dtype=torch.long, device=a.device),
        trailing_text_hidden=pad, tts_pad_embed=pad,
        max_new_tokens=cap, min_new_tokens=2, do_sample=True, top_k=50, top_p=1.0,
        temperature=0.9, subtalker_dosample=True, subtalker_top_k=50, subtalker_top_p=1.0, subtalker_temperature=0.9,
        eos_token_id=tcfg.codec_eos_token_id, repetition_penalty=1.05,
        suppress_tokens=[i for i in range(tcfg.vocab_size - 1024, tcfg.vocab_size) if i != tcfg.codec_eos_token_id],
        output_hidden_states=True, return_dict_in_generate=True)
    codes = torch.stack([h[-1] for h in r.hidden_states if h[-1] is not None], dim=1)[0]   # [F, 16]
    stop = (codes[:, 0] == tcfg.codec_eos_token_id).nonzero()
    if len(stop):
        codes = codes[: stop[0, 0]]
    runaway = codes.shape[0] >= cap - 1          # hit the length cap instead of ending by itself
    wavs, fs = model.speech_tokenizer.decode([{"audio_codes": codes}])
    return np.asarray(wavs[0], dtype=np.float32), fs, runaway


def norm(s):
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower().replace("'", "")).split()


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


from faster_whisper import WhisperModel  # noqa: E402
asr = WhisperModel(a.whisper, device="cpu", compute_type="int8")
res_f = open(f"{a.out}/results_{a.tag if a.modes == 'v2' else 'all'}.jsonl", "w")
rows, t0 = [], time.time()
for it in items:
    for seed in range(1, a.seeds + 1):
        for mode in a.modes.split(","):
            w, fs, runaway = speak(it, mode == "v2", 1000 * seed + int(it["id"][1:]))
            name = a.tag if mode == "v2" else "base"
            path = f"{a.out}/{name}_{it['id']}_{seed}.wav"
            sf.write(path, w, fs)
            import librosa
            w16 = librosa.resample(w, orig_sr=fs, target_sr=16000).astype(np.float32)
            hyp = " ".join(s.text for s in asr.transcribe(w16, language="en", beam_size=5)[0]).strip()
            err, n = wer(it["text"], hyp)
            sim = F.cosine_similarity(spk_embed(load_wav(path)), voice, dim=0).item()
            row = {"mode": name, "id": it["id"], "seed": seed, "text": it["text"], "asr": hyp, "err": err, "n": n,
                   "sim": round(sim, 4), "sec": round(len(w) / fs, 2), "runaway": runaway}
            rows.append(row); res_f.write(json.dumps(row) + "\n"); res_f.flush()
            print(f"{time.time() - t0:5.0f}s {mode:4s} {it['id']} s{seed} WER {err}/{n} sim {sim:.3f} {row['sec']}s"
                  f"{' RUNAWAY' if runaway else ''}", flush=True)

summary = {}
for mode in sorted({x["mode"] for x in rows}):
    r = [x for x in rows if x["mode"] == mode]
    summary[mode] = {"WER_%": round(100 * sum(x["err"] for x in r) / sum(x["n"] for x in r), 2),
                     "sim_mean": round(float(np.mean([x["sim"] for x in r])), 4),
                     "sim_min": round(float(np.min([x["sim"] for x in r])), 4),
                     "runaways": sum(x["runaway"] for x in r), "sec_total": round(sum(x["sec"] for x in r), 1)}
print("SUMMARY", json.dumps(summary, indent=1))
json.dump(summary, open(f"{a.out}/summary_{a.tag if a.modes == 'v2' else 'all'}.json", "w"), indent=1)
