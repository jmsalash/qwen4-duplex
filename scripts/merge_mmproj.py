#!/usr/bin/env python3
"""Merge a vision mmproj (qwen4's qwen3vl_merger) and an audio mmproj (Ultravox) into ONE mixed-modality
mmproj, so a single llama-server instance of qwen4 keeps images/video AND hears speech.
mtmd reads mixed files via clip.vision.projector_type / clip.audio.projector_type (mtmd-model.cpp).
Tensor names don't clash (v.*, mm.0/mm.2 vs a.*, mm.a.*); this script asserts that.
Usage: merge_mmproj.py VISION.gguf AUDIO.gguf OUT.gguf"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", "/llama.cpp/gguf-py"))   # llama.cpp's gguf-py (same version as the server)
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402

vis_p, aud_p, out_p = sys.argv[1:4]
vis, aud = GGUFReader(vis_p), GGUFReader(aud_p)
w = GGUFWriter(out_p, arch="clip")

def copy_fields(r, skip):
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k in skip or k == "general.architecture":
            continue
        t = f.types[0]
        if t == GGUFValueType.ARRAY:
            w.add_key_value(k, f.contents(), t, sub_type=f.types[-1])
        else:
            w.add_key_value(k, f.contents(), t)

vt = vis.fields["clip.projector_type"].contents()
at = aud.fields["clip.projector_type"].contents()
vkeys = {k for k in vis.fields if not k.startswith("GGUF.")}
akeys = {k for k in aud.fields if not k.startswith("GGUF.")}
clash = (vkeys & akeys) - {"general.architecture", "clip.projector_type"}
general = {k for k in clash if k.startswith("general.")}
assert not (clash - general), f"conflicting keys: {clash - general}"

copy_fields(vis, {"clip.projector_type"})
copy_fields(aud, {"clip.projector_type"} | general)   # general.* (name, file_type...) taken from the vision file
w.add_string("clip.vision.projector_type", vt)
w.add_string("clip.audio.projector_type", at)

names = set()
for r in (vis, aud):
    for t in r.tensors:
        assert t.name not in names, f"tensor name clash: {t.name}"
        names.add(t.name)
        w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(f"wrote {out_p}: vision={vt} audio={at}, {len(names)} tensors")
