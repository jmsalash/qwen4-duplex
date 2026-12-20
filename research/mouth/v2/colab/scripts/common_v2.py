"""Mouth v2: Qwen3-TTS talker conditioned on qwen4's hidden states (Thinker -> Talker).

Text rows are the ORIGINAL Qwen3-TTS rows (Qwen3 tokenizer on the text, text_projection(text_embedding)), so v2 has
no pronunciation loss. A "bridge" adds qwen4's hidden state (PCA-reduced, see mouth/tools/dump_hidden.py) to each text
row. The bridge's last layer is zero-initialised: at step 0 v2 IS the original Qwen3-TTS, and the validation loss at
step 0 is the baseline that training must beat.

Alignment: a Qwen3 token covering chars [s, e) gets the hidden state of the qwen4 token that contains char e-1, i.e.
the earliest qwen4 state that has "seen" the whole Qwen3 token (causal, as at runtime).

Input layout (llama.cpp's qwen3tts pipeline, as in v1 common.py):
  role rows (Qwen3 "<|im_start|>assistant\\n"), tts_pad+think, tts_pad+think_bos, tts_pad+lang(en), tts_pad+think_eos,
  tts_pad+speaker, tts_bos+pad, (text_i + bridge_i)+pad ..., tts_eos+pad, tts_pad+bos, frames (sum of 16 codebooks + tts_pad)
"""
import bisect

import torch
import torch.nn as nn
import torch.nn.functional as F


class Bridge(nn.Module):
    """qwen4 hidden state (PCA dims) -> talker text-row space. Output starts at exactly zero."""

    def __init__(self, d_in=1024, d_out=1024, d_hidden=1024):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h):
        return self.fc2(F.silu(self.fc1(self.norm(h.float()))))


def align(text, pieces, q3_offsets):
    """index of the qwen4 token whose span contains the last char of each Qwen3 token (None if no pieces)"""
    if pieces is None:
        return None
    ends, pos = [], 0
    for p in pieces:
        pos += len(p)
        ends.append(pos)            # qwen4 token j covers [ends[j-1], ends[j])
    if pos != len(text):
        return None                 # pieces don't reproduce the text exactly
    out = []
    for s, e in q3_offsets:
        out.append(min(bisect.bisect_right(ends, max(e - 1, 0)), len(ends) - 1))
    return out


class LayoutV2:
    def __init__(self, model, processor, device):
        self.m, self.talker, self.device = model, model.talker, device
        cfg, tcfg = model.config, model.config.talker_config
        self.tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        ids = lambda *x: torch.tensor(x, device=device)
        emb_c = self.talker.model.codec_embedding
        with torch.no_grad():
            sp = self.text_rows(ids(cfg.tts_pad_token_id, cfg.tts_bos_token_id, cfg.tts_eos_token_id))
            self.tts_pad, self.tts_bos, self.tts_eos = sp[0], sp[1], sp[2]
            c = emb_c(ids(tcfg.codec_think_id, tcfg.codec_think_bos_id, tcfg.codec_language_id["english"],
                          tcfg.codec_think_eos_id, tcfg.codec_pad_id, tcfg.codec_bos_id))
            self.c_think, self.c_think_b, self.c_lang, self.c_think_e, self.c_pad, self.c_bos = c
            self.role_ids = self.tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        self.codec_eos = tcfg.codec_eos_token_id
        self.n_groups = tcfg.num_code_groups

    def text_rows(self, ids):
        return self.talker.text_projection(self.talker.model.text_embedding(ids))

    def tokenize(self, text):
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], enc["offset_mapping"]

    def frame_embeddings(self, codes):
        e = self.talker.model.codec_embedding(codes[:, 0])
        cp = self.talker.code_predictor.get_input_embeddings()
        for g in range(1, self.n_groups):
            e = e + cp[g - 1](codes[:, g])
        return e

    def build(self, batch, spk, bridge=None):
        """batch items: q3_ids [n], h [n, d] (aligned qwen4 hidden, or None), codes LongTensor [F, 16], speaker key.
        spk: dict speaker -> [D] embedding. bridge None or callable -> rows without the meaning channel (baseline)."""
        seqs, labels, frames = [], [], []
        for bi, it in enumerate(batch):
            with torch.no_grad():
                role = self.text_rows(torch.tensor(self.role_ids, device=self.device))
                body = self.text_rows(torch.tensor(it["q3_ids"], device=self.device))
            if bridge is not None and it.get("h") is not None:
                body = body + bridge(it["h"].to(self.device)).to(body.dtype)
            dt = body.dtype
            s = spk[it["speaker"]].to(self.device, dt)
            head = torch.stack([self.tts_pad + self.c_think, self.tts_pad + self.c_think_b,
                                self.tts_pad + self.c_lang, self.tts_pad + self.c_think_e,
                                self.tts_pad + s, self.tts_bos + self.c_pad]).to(dt)
            body = body + self.c_pad.to(dt)
            tail = torch.stack([self.tts_eos + self.c_pad, self.tts_pad + self.c_bos]).to(dt)
            codes = it["codes"].to(self.device)
            with torch.no_grad():
                fr = (self.frame_embeddings(codes) + self.tts_pad).to(dt)
            x = torch.cat([role.to(dt), head, body, tail, fr], 0)
            n_prefix = x.shape[0] - fr.shape[0]
            lab = torch.full((x.shape[0] + 1,), -100, dtype=torch.long, device=self.device)
            lab[n_prefix:n_prefix + codes.shape[0]] = codes[:, 0]
            lab[n_prefix + codes.shape[0]] = self.codec_eos
            seqs.append(x); labels.append(lab)
            for k in range(codes.shape[0]):
                frames.append((bi, n_prefix + k - 1, k))
        T = max(s.shape[0] for s in seqs) + 1
        B, D = len(seqs), seqs[0].shape[1]
        emb = torch.zeros(B, T, D, device=self.device, dtype=seqs[0].dtype)
        att = torch.zeros(B, T, dtype=torch.long, device=self.device)
        lab = torch.full((B, T), -100, dtype=torch.long, device=self.device)
        for b, (s, l) in enumerate(zip(seqs, labels)):
            emb[b, :s.shape[0]] = s
            att[b, :s.shape[0]] = 1
            lab[b, :l.shape[0]] = l
        return emb, att, lab, frames


def loss_v2(layout, emb, att, lab, frames, batch, sub_weight=0.3):
    """code0 CE + sub_weight * CE of codebooks 1..15; the code predictor gets the row BEFORE each frame (as at
    inference). Cross-entropies computed explicitly (see v1 common.py for why)."""
    talker = layout.talker
    out = talker(inputs_embeds=emb[:, :-1], attention_mask=att[:, :-1], output_hidden_states=True)
    logits = out.logits.float()
    loss0 = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)
    hid = out.hidden_states[0][-1]
    rows = torch.stack([hid[b, r] for b, r, _ in frames])
    codes = torch.stack([batch[b]["codes"][k] for b, _, k in frames]).to(rows.device)
    cp = talker.code_predictor
    x = [rows.unsqueeze(1), talker.model.codec_embedding(codes[:, :1])]
    for g in range(1, layout.n_groups - 1):
        x.append(cp.get_input_embeddings()[g - 1](codes[:, g:g + 1]))
    sub_logits = cp.forward_finetune(inputs_embeds=torch.cat(x, 1)).logits.float()
    loss_sub = F.cross_entropy(sub_logits.reshape(-1, sub_logits.shape[-1]), codes[:, 1:].reshape(-1))
    return loss0 + sub_weight * loss_sub, loss0.detach(), loss_sub.detach()
