#!/usr/bin/env python3
"""Train the mouth v2 bridge (qwen4 hidden state -> talker text rows). Talker, code predictor, codec: frozen.
Reports on the validation set:
  base      : no bridge = the original Qwen3-TTS (the bar to beat)
  v2        : bridge with the real qwen4 hidden states
  shuffled  : bridge with hidden states of ANOTHER utterance (control: gains must come from meaning, not from
              the bridge acting as a generic bias)
Usage: train_v2.py --data DIR (hidden/, audio/) --out DIR"""
import argparse, glob, json, math, os, random, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from safetensors.torch import load_file, save_file
from qwen_tts import Qwen3TTSModel

from common_v2 import Bridge, LayoutV2, align, loss_v2

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--batch", type=int, default=24)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--max-frames", type=int, default=250)
ap.add_argument("--n-val", type=int, default=800)
ap.add_argument("--eval-every", type=int, default=1000)
ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--only-files", type=int, default=0, help="smoke tests: first N parquet files")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(0); random.seed(0)
dev = a.device

tts = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", device_map=dev, dtype=torch.bfloat16 if a.device.startswith("cuda") else torch.float32,
                                    attn_implementation="sdpa")
model = tts.model
model.requires_grad_(False); model.eval()
L = LayoutV2(model, tts.processor, dev)

codes = {}
for f in glob.glob(f"{a.data}/audio/codes/*.pt"):
    codes.update(torch.load(f))
spk = torch.load(f"{a.data}/audio/speakers.pt")
print(f"{len(codes)} encoded utterances, {len(spk)} speakers", flush=True)

def load(split):
    d = f"{a.data}/hidden/{split}"
    shards = {int(os.path.basename(p)[7:11]): load_file(p) for p in glob.glob(f"{d}/hidden_*.safetensors")}
    items, skipped = [], 0
    for l in open(f"{d}/meta.jsonl"):
        m = json.loads(l)
        c = codes.get(m["id"])
        if c is None or m["speaker"] not in spk or c.shape[0] > a.max_frames or c.shape[0] < 5:
            skipped += 1; continue
        q3, offs = L.tokenize(m["text"])
        idx = align(m["text"], m["pieces"], offs)
        if idx is None:
            skipped += 1; continue
        sh = shards[m["shard"]]
        s, e = sh["starts"][m["index"]].item(), sh["starts"][m["index"] + 1].item()
        h = sh["h"][s:e][idx]                     # [n_q3, d] f16 on CPU
        items.append({"q3_ids": q3, "h": h, "codes": c.long(), "speaker": m["speaker"]})
    print(f"{split}: {len(items)} items ({skipped} skipped)", flush=True)
    return items

train, val = load("train"), load("val")
val = random.Random(0).sample(val, min(a.n_val, len(val)))
d_in = train[0]["h"].shape[1]
bridge = Bridge(d_in=d_in, d_out=model.config.talker_config.hidden_size).to(dev)

def batches(items, bs, shuffle=True):
    idx = sorted(range(len(items)), key=lambda i: items[i]["codes"].shape[0])
    bl = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    if shuffle:
        random.shuffle(bl)
    return bl

@torch.no_grad()
def evaluate(mode):
    bridge.eval(); tot = [0.0, 0.0]; n = 0
    perm = list(range(len(val))); random.Random(1).shuffle(perm)
    for bidx in batches(val, 16, shuffle=False):
        batch = [dict(val[i]) for i in bidx]
        if mode == "shuffled":      # hidden states from another utterance, cropped/repeated to this length
            for it, j in zip(batch, bidx):
                o = val[perm[j]]["h"]
                it["h"] = o[torch.arange(len(it["q3_ids"])) % o.shape[0]]
        emb, att, lab, fr = L.build(batch, spk, bridge=None if mode == "base" else bridge)
        _, l0, ls = loss_v2(L, emb, att, lab, fr, batch)
        tot[0] += l0.item() * len(batch); tot[1] += ls.item() * len(batch); n += len(batch)
    bridge.train()
    return tot[0] / n, tot[1] / n

base = evaluate("base")
print(f"VAL base (original Qwen3-TTS): code0 {base[0]:.4f}  sub {base[1]:.4f}", flush=True)
steps = a.epochs * math.ceil(len(train) / a.batch)
if a.max_steps:
    steps = min(steps, a.max_steps)
opt = torch.optim.AdamW(bridge.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
def backward(items, scale):
    """loss.backward on items; if the GPU runs out of memory, split in halves (gradients accumulate, same result)"""
    try:
        emb, att, lab, fr = L.build(items, spk, bridge=bridge)
        loss, l0, ls = loss_v2(L, emb, att, lab, fr, items)
        (loss * scale).backward()
        return l0.item(), ls.item()
    except torch.OutOfMemoryError:
        if len(items) == 1:
            raise
        emb = att = lab = fr = loss = None
        torch.cuda.empty_cache()
        h = len(items) // 2
        r1 = backward(items[:h], scale * h / len(items))
        r2 = backward(items[h:], scale * (len(items) - h) / len(items))
        return (r1[0] + r2[0]) / 2, (r1[1] + r2[1]) / 2

n_split = 0
log = open(f"{a.out}/train_log.jsonl", "a")
best, step, t0 = float("inf"), 0, time.time()
for ep in range(a.epochs):
    for bidx in batches(train, a.batch):
        if step >= steps:
            break
        batch = [train[i] for i in bidx]
        opt.zero_grad(set_to_none=True)
        l0, ls = backward(batch, 1.0)
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if step % 100 == 0:
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev.startswith("cuda") else 0
            print(f"step {step}/{steps}  code0 {l0:.4f}  sub {ls:.4f}  {time.time() - t0:.0f}s  peak {mem:.1f} GiB", flush=True)
        if step % a.eval_every == 0 or step == steps:
            v = evaluate("v2")
            rec = {"step": step, "val_code0": v[0], "val_sub": v[1], "base_code0": base[0], "base_sub": base[1]}
            print("VAL", rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            sd = {k: t.contiguous() for k, t in bridge.state_dict().items()}
            save_file(sd, f"{a.out}/bridge_last.safetensors")
            if v[0] < best:
                best = v[0]; save_file(sd, f"{a.out}/bridge_best.safetensors")
bridge.load_state_dict(load_file(f"{a.out}/bridge_best.safetensors"))
final = {"base": base, "v2": evaluate("v2"), "shuffled_control": evaluate("shuffled")}
print("FINAL", json.dumps(final), flush=True)
json.dump(final, open(f"{a.out}/final.json", "w"), indent=1)
