#!/usr/bin/env python3
"""GPU benchmark of qwen4 + ears (Ultravox mmproj) on llama-server, with the mouth loaded alongside.
Measures, per spoken clip: time to first token, prefill (audio encode + prompt) and decode speed, plus a
long text generation for steady decode tok/s. Writes JSON to --out.
Usage: gpu_bench.py --llm http://127.0.0.1:8094 --clips DIR_WITH_WAVS --out results.json
"""
import argparse, base64, glob, json, time

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--llm", required=True)
ap.add_argument("--clips", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

def chat(content, max_tokens=200, stream=True):
    body = {"messages": [{"role": "system", "content": "You are a concise, friendly voice assistant. "
                                                       "Answer in one or two short spoken sentences."},
                         {"role": "user", "content": content}],
            "temperature": 0.7, "max_tokens": max_tokens, "stream": stream,
            "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time(); ttft = None; text = ""; timings = None
    with requests.post(a.llm + "/v1/chat/completions", json=body, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("timings"):
                timings = d["timings"]
            for c in d.get("choices", []):
                piece = (c.get("delta") or {}).get("content") or ""
                if piece and ttft is None:
                    ttft = time.time() - t0
                text += piece
    return {"ttft_s": round(ttft or -1, 3), "total_s": round(time.time() - t0, 3), "text": text, "timings": timings}

res = {"clips": [], "long": None}
# warm-up (loads caches, first CUDA graphs)
chat("Say hi.", max_tokens=8)
for wav in sorted(glob.glob(f"{a.clips}/*.wav")):
    audio = base64.b64encode(open(wav, "rb").read()).decode()
    r = chat([{"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}}], max_tokens=80)
    r["clip"] = wav.split("/")[-1]
    res["clips"].append(r)
    t = r["timings"] or {}
    print(f"{r['clip']}: TTFT {r['ttft_s']}s  prefill {t.get('prompt_n')} tok @ {t.get('prompt_per_second', 0):.0f}/s  "
          f"decode {t.get('predicted_per_second', 0):.1f} tok/s | {r['text'][:90]}", flush=True)
r = chat("Explain in about 200 words how a bicycle gear system works.", max_tokens=300)
res["long"] = r
print(f"long text: decode {r['timings'].get('predicted_per_second', 0):.1f} tok/s over {r['timings'].get('predicted_n')} tokens")
ttfts = [c["ttft_s"] for c in res["clips"]]
res["summary"] = {"ttft_mean_s": round(sum(ttfts) / len(ttfts), 3), "ttft_max_s": max(ttfts),
                  "decode_tok_s_long": r["timings"].get("predicted_per_second")}
print(json.dumps(res["summary"]))
json.dump(res, open(a.out, "w"), indent=1)
