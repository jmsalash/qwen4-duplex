#!/usr/bin/env python3
"""Build the "qwen4-mouth" GGUF: a Qwen3-TTS backbone that reads qwen4 token ids.

llama.cpp's qwen3tts stores the text side as one talker-space row per text token
(text_projection(text_embedding) folded at conversion), followed by the 3072 codec rows, and
pads the 3072-wide codec head on the LEFT, so the codec block must be the last 3072 ids.
New vocabulary layout:

  [ qwen4 vocab (248320, already holding <tts_pad> <tts_text_bos> <tts_text_eod> <tts_text_bos_single>) | codec (3072) ]

  - qwen4 rows   : --rows (warm start from warmstart_map.py, or the trained adapter from Colab)
  - tts specials : copied from the original Qwen3-TTS GGUF (frozen, as in the original model)
  - codec rows   : copied from the original Qwen3-TTS GGUF
  - tokenizer    : qwen4's (from its GGUF), so llama.cpp tokenizes the text exactly as qwen4 does
All other tensors and keys are copied unchanged. The matching mmproj (code predictor, code2wav,
speaker encoder) is the original Qwen3-TTS mmproj: it does not depend on the text vocabulary.
"""
import argparse, sys

import numpy as np
from safetensors.numpy import load_file

ap = argparse.ArgumentParser()
ap.add_argument("--tts-gguf", required=True)
ap.add_argument("--qwen4-gguf", required=True)
ap.add_argument("--rows", required=True, help="safetensors with 'rows' [n_qwen4_vocab, n_embd]")
ap.add_argument("--out", required=True)
ap.add_argument("--name", default="Qwen4 Mouth (Qwen3-TTS 0.6B talker, qwen4 text rows)")
ap.add_argument("--gguf-py", default="/llama.cpp/gguf-py")
a = ap.parse_args()
sys.path.insert(0, a.gguf_py)
import gguf  # noqa: E402

N_CODEC = 3072
TTS_SPECIALS = ["<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>"]

rt = gguf.GGUFReader(a.tts_gguf)
r4 = gguf.GGUFReader(a.qwen4_gguf)
arch = rt.fields["general.architecture"].contents()
assert arch == "qwen3tts", arch

tok_t = rt.fields["tokenizer.ggml.tokens"].contents()
typ_t = rt.fields["tokenizer.ggml.token_type"].contents()
tok4 = r4.fields["tokenizer.ggml.tokens"].contents()
typ4 = r4.fields["tokenizer.ggml.token_type"].contents()
n_t, n4 = len(tok_t), len(tok4)
codec_start_old = n_t - N_CODEC
assert tok_t[codec_start_old] == "<|codec_0|>", tok_t[codec_start_old]
special_old = [tok_t.index(s) for s in TTS_SPECIALS]

rows4 = load_file(a.rows)["rows"].astype(np.float32)
assert rows4.shape[0] == n4, (rows4.shape, n4)

tensors = {t.name: t for t in rt.tensors}
emb_old = np.asarray(tensors["token_embd.weight"].data)
if emb_old.dtype != np.float32:
    emb_old = emb_old.astype(np.float32)
assert emb_old.shape[0] == n_t and rows4.shape[1] == emb_old.shape[1], (emb_old.shape, rows4.shape)

# qwen4's vocabulary already contains the TTS specials (same names as Qwen3-TTS): reuse those ids
# and give them the original Qwen3-TTS rows; append only the ones it lacks.
rows4 = rows4.copy()
appended, appended_rows = [], []
for name, old_id in zip(TTS_SPECIALS, special_old):
    if name in tok4:
        rows4[tok4.index(name)] = emb_old[old_id]
    else:
        appended.append(name)
        appended_rows.append(emb_old[old_id])
print(f"tts specials reused from qwen4 vocab: {len(TTS_SPECIALS) - len(appended)}, appended: {appended}")
new_tokens = list(tok4) + appended + list(tok_t[codec_start_old:])
new_types = list(typ4) + [gguf.TokenType.CONTROL] * len(appended) + list(typ_t[codec_start_old:])
codec_start_new = n4 + len(appended)
shift = codec_start_new - codec_start_old
parts = [rows4] + ([np.stack(appended_rows)] if appended_rows else []) + [emb_old[codec_start_old:]]
new_emb = np.concatenate(parts, axis=0).astype(np.float16)
assert len(set(new_tokens)) == len(new_tokens), "duplicate token strings"
assert new_emb.shape[0] == len(new_tokens)

suppress_old = rt.fields["tokenizer.ggml.suppress_tokens"].contents()
assert all(t >= codec_start_old for t in suppress_old)
eos_old = rt.fields["tokenizer.ggml.eos_token_id"].contents()
assert eos_old >= codec_start_old

w = gguf.GGUFWriter(a.out, arch)
skip = {"general.architecture", "general.name", "GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}
for name, field in rt.fields.items():
    if name in skip or name.startswith("tokenizer."):
        continue
    vtype = field.types[0]
    if vtype == gguf.GGUFValueType.ARRAY:
        w.add_array(name, field.contents())
    else:
        w.add_key_value(name, field.contents(), vtype)
w.add_name(a.name)

# tokenizer: qwen4's BPE + appended tts specials and codec tokens
w.add_tokenizer_model(r4.fields["tokenizer.ggml.model"].contents())
w.add_tokenizer_pre(r4.fields["tokenizer.ggml.pre"].contents())
w.add_token_list(new_tokens)
w.add_token_types(new_types)
w.add_token_merges(r4.fields["tokenizer.ggml.merges"].contents())
w.add_eos_token_id(eos_old + shift)
w.add_add_bos_token(False)
w.add_add_eos_token(False)
w.add_array("tokenizer.ggml.suppress_tokens", [t + shift for t in suppress_old])
if "tokenizer.ggml.clean_spaces" in r4.fields:
    w.add_bool("tokenizer.ggml.clean_spaces", r4.fields["tokenizer.ggml.clean_spaces"].contents())

for t in rt.tensors:
    if t.name == "token_embd.weight":
        w.add_tensor(t.name, new_emb)
    else:
        w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"wrote {a.out}: vocab {len(new_tokens)} (qwen4 {n4} + appended {len(appended)} + codec {N_CODEC}), "
      f"codec ids start at {codec_start_new}")
