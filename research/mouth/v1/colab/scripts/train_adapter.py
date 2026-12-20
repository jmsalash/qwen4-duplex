#!/usr/bin/env python3
"""Step 3: train the mouth adapter. Qwen3-TTS-0.6B-Base is FROZEN (talker, code predictor,
text_projection); only the adapter (qwen4 embedding -> Qwen3 text-embedding space) learns.
The student reads qwen4 token ids; the targets are the teacher's codes for the same text.

Also reports the "oracle" loss on validation: the frozen model with its ORIGINAL Qwen3 text path
on the same teacher codes. The student cannot beat it by design, so student_val -> oracle_val
measures how much of the original quality the adapter recovers.
"""
import argparse, json, math, os, random, time

import librosa
import torch
from safetensors.torch import load_file, save_file
from qwen_tts import Qwen3TTSModel
from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

from common import Adapter, MouthLayout, mouth_loss

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--val", required=True)
ap.add_argument("--voice", required=True)
ap.add_argument("--qwen4-embed", required=True)
ap.add_argument("--warmstart", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr-lin", type=float, default=2e-4)
ap.add_argument("--lr-mlp", type=float, default=1e-3)
ap.add_argument("--max-frames", type=int, default=400)
ap.add_argument("--eval-every", type=int, default=500)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(0); random.seed(0)
dev = a.device

tts = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", device_map=dev,
                                    dtype=torch.bfloat16 if dev.startswith("cuda") else torch.float32,
                                    attn_implementation="sdpa")
model = tts.model
model.requires_grad_(False)
model.eval()
layout = MouthLayout(model, dev)

# speaker embedding of the assistant's voice (frozen), same encoder llama.cpp's mmproj runs at inference
wav, _ = librosa.load(a.voice, sr=24000)
mel = mel_spectrogram(torch.from_numpy(wav).unsqueeze(0), n_fft=1024, num_mels=128, sampling_rate=24000,
                      hop_size=256, win_size=1024, fmin=0, fmax=12000).transpose(1, 2)
with torch.no_grad():
    spk = model.speaker_encoder(mel.to(dev, model.dtype))[0]

E4 = load_file(a.qwen4_embed)["embed"].to(dev)                       # bf16 [248320, 2048]
ws = load_file(a.warmstart)
adapter = Adapter(W=ws["W"], b=ws["b"]).to(dev)

def student_rows(ids):
    return model.talker.text_projection(adapter(E4[ids]).to(model.dtype))

def load(path):
    out = []
    for l in open(path):
        d = json.loads(l)
        c = torch.tensor(d["codes"], dtype=torch.long)
        if c.shape[0] <= a.max_frames:
            out.append({"text": d["text"], "q4_ids": d["q4_ids"], "codes": c})
    return out

train, val = load(a.train), load(a.val)
print(f"train {len(train)}  val {len(val)}")

# oracle (original Qwen3 text path) for the val set
proc = tts.processor
def oracle_rows_factory(text):
    full = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
    ids3 = proc(text=full, return_tensors="pt")["input_ids"][0].tolist()
    ids3 = ids3[:3] + ids3[3:-5]
    def fn(_ids):
        return model.talker.text_projection(model.talker.model.text_embedding(torch.tensor(ids3, device=dev)))
    return fn, len(ids3) - 3

@torch.no_grad()
def evaluate(oracle=False):
    tot0 = tots = n = 0
    for s in range(0, len(val), a.batch):
        batch = val[s:s + a.batch]
        if oracle:
            # build per item with its own Qwen3 ids (lengths differ from qwen4), batch of 1 for simplicity
            for it in batch:
                fn, nb = oracle_rows_factory(it["text"])
                it2 = dict(it, q4_ids=[0] * nb)
                emb, att, lab, fr = layout.build(fn, [it2], spk)
                _, l0, ls = mouth_loss(layout, emb, att, lab, fr, [it2])
                tot0 += l0.item(); tots += ls.item(); n += 1
        else:
            emb, att, lab, fr = layout.build(student_rows, batch, spk)
            _, l0, ls = mouth_loss(layout, emb, att, lab, fr, batch)
            tot0 += l0.item() * len(batch); tots += ls.item() * len(batch); n += len(batch)
    return tot0 / n, tots / n

oracle = evaluate(oracle=True)
print(f"oracle val (original Qwen3 text path): code0 {oracle[0]:.4f}  sub {oracle[1]:.4f}")
start = evaluate()
print(f"student val at warm start:             code0 {start[0]:.4f}  sub {start[1]:.4f}")

opt = torch.optim.AdamW([
    {"params": adapter.lin.parameters(), "lr": a.lr_lin},
    {"params": list(adapter.norm.parameters()) + list(adapter.fc1.parameters()) + list(adapter.fc2.parameters()),
     "lr": a.lr_mlp},
], weight_decay=0.01)
steps = a.epochs * math.ceil(len(train) / a.batch)
if a.max_steps:
    steps = min(steps, a.max_steps)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))

log = open(f"{a.out}/train_log.jsonl", "a")
step, best = 0, float("inf")
t0 = time.time()
for ep in range(a.epochs):
    order = sorted(range(len(train)), key=lambda i: train[i]["codes"].shape[0] + random.random() * 30)
    batches = [order[i:i + a.batch] for i in range(0, len(order), a.batch)]
    random.shuffle(batches)
    for bidx in batches:
        if step >= steps:
            break
        batch = [train[i] for i in bidx]
        emb, att, lab, fr = layout.build(student_rows, batch, spk)
        loss, l0, ls = mouth_loss(layout, emb, att, lab, fr, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if step % 50 == 0:
            print(f"ep {ep} step {step}/{steps}  loss {loss.item():.4f} (code0 {l0.item():.4f} sub {ls.item():.4f})  "
                  f"{(time.time() - t0) / step:.2f}s/step", flush=True)
        if step % a.eval_every == 0 or step == steps:
            v = evaluate()
            rec = {"step": step, "val_code0": v[0], "val_sub": v[1], "oracle_code0": oracle[0], "oracle_sub": oracle[1]}
            print("VAL", rec, flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            if v[0] + 0.3 * v[1] < best:
                best = v[0] + 0.3 * v[1]
                save_file({k: t.detach().cpu().contiguous() for k, t in adapter.state_dict().items()},
                          f"{a.out}/adapter_best.safetensors")
save_file({k: t.detach().cpu().contiguous() for k, t in adapter.state_dict().items()}, f"{a.out}/adapter_last.safetensors")
print("done; best val", best)
