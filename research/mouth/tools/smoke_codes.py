#!/usr/bin/env python3
"""Local smoke-test data: encode the baseline TTS outputs written by eval_mouth.py into 12 Hz codes,
pair them with their text and qwen4 ids (llama.cpp /tokenize), and write JSONL in make_teacher.py's
format. Usage: smoke_codes.py RESULTS_DIR OUT.jsonl [tokenize_url]"""
import json, sys
import requests
from qwen_tts import Qwen3TTSTokenizer

res, out = sys.argv[1], sys.argv[2]
url = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8092"
rows = json.load(open(f"{res}/base.json"))
codec = Qwen3TTSTokenizer.from_pretrained("Qwen/Qwen3-TTS-Tokenizer-12Hz", device_map="cpu")
enc = codec.encode([f"{res}/base_{r['i']:02d}.wav" for r in rows])
with open(out, "w") as f:
    for r, c in zip(rows, enc.audio_codes):
        ids = requests.post(url + "/tokenize", json={"content": r["ref"], "add_special": False}).json()["tokens"]
        f.write(json.dumps({"text": r["ref"], "q4_ids": ids, "codes": c.cpu().tolist()}) + "\n")
        print(r["i"], tuple(c.shape), len(ids))
