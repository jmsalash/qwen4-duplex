"""Shared pieces for the qwen4-mouth Colab pipeline.

The talker input layout below mirrors llama.cpp's qwen3tts pipeline
(tools/mtmd/mtmd-helper-gen.cpp, qwen3tts_gen_audio_pipeline::set_input / step_gen) exactly,
because that is how the trained mouth will run:

  row 0..2        role  "<|im_start|>" "assistant" "\\n"                 (text rows, qwen4 ids)
  row 3           tts_pad + codec(think)
  row 4           tts_pad + codec(think_bos)
  row 5           tts_pad + codec(language_english)
  row 6           tts_pad + codec(think_eos)
  row 7           tts_pad + speaker_embedding
  row 8           tts_bos + codec(pad)
  rows 9..        text_i  + codec(pad)          for each body token (qwen4 ids)
  next            tts_eos + codec(pad)
  next            tts_pad + codec(bos)          -> its logits predict code0 of frame 0
  frame rows      sum_{g=0..15} codebook_g embedding(frame_k) + tts_pad   -> predict code0 of frame k+1 / eos
The code predictor for frame k takes the talker hidden state of the row BEFORE frame k
(the row whose logits produced code0 of frame k), as in inference.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

Q4_ROLE_IDS = [248045, 74455, 198]   # "<|im_start|>", "assistant", "\n" in qwen4's tokenizer (checked with llama.cpp)
QWEN4_VOCAB = 248320
QWEN4_TTS_SPECIAL_IDS = {"<tts_pad>": 248072, "<tts_text_bos>": 248073, "<tts_text_eod>": 248074}


class Adapter(nn.Module):
    """qwen4 input embedding (2048) -> Qwen3-TTS text-embedding space (2048).
    Affine warm start (from warmstart_map.py) + a zero-initialised residual MLP."""

    def __init__(self, d_in=2048, d_out=2048, d_hidden=2048, W=None, b=None):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        if W is not None:
            with torch.no_grad():
                self.lin.weight.copy_(W.T)
                self.lin.bias.copy_(b)
        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        x = x.float()
        return self.lin(x) + self.fc2(F.gelu(self.fc1(self.norm(x))))


class MouthLayout:
    """Builds talker input embeddings for a batch, with text rows coming from qwen4 ids."""

    def __init__(self, model, device):
        self.m = model                     # Qwen3TTSForConditionalGeneration (qwen_tts .model)
        self.talker = model.talker
        cfg, tcfg = model.config, model.config.talker_config
        self.device = device
        emb_c = self.talker.model.codec_embedding
        ids = lambda *x: torch.tensor(x, device=device)
        with torch.no_grad():
            sp = self.talker.text_projection(self.talker.model.text_embedding(
                ids(cfg.tts_pad_token_id, cfg.tts_bos_token_id, cfg.tts_eos_token_id)))
            self.tts_pad, self.tts_bos, self.tts_eos = sp[0], sp[1], sp[2]
            c = emb_c(ids(tcfg.codec_think_id, tcfg.codec_think_bos_id, tcfg.codec_language_id["english"],
                          tcfg.codec_think_eos_id, tcfg.codec_pad_id, tcfg.codec_bos_id))
            self.c_think, self.c_think_b, self.c_lang, self.c_think_e, self.c_pad, self.c_bos = c
        self.codec_eos = tcfg.codec_eos_token_id
        self.n_groups = tcfg.num_code_groups

    def frame_embeddings(self, codes):
        """codes [F, 16] -> [F, D]: sum of the 16 codebook embeddings (as fed back during generation)."""
        e = self.talker.model.codec_embedding(codes[:, 0])
        cp = self.talker.code_predictor.get_input_embeddings()
        for g in range(1, self.n_groups):
            e = e + cp[g - 1](codes[:, g])
        return e

    def build(self, text_rows_fn, batch, spk):
        """batch: list of {"q4_ids": [...], "codes": LongTensor [F,16]}; spk: [D] speaker embedding.
        text_rows_fn(ids LongTensor) -> [n, D] talker-space rows (differentiable for the student).
        Returns inputs_embeds [B,T,D], attention_mask [B,T], labels [B,T] (-100 = ignore; labels[t]
        is predicted by the logits at t-1), frame_pos (list of (b, row_before_frame, frame_idx))."""
        seqs, labels, frames = [], [], []
        for bi, it in enumerate(batch):
            ids = torch.tensor(Q4_ROLE_IDS + list(it["q4_ids"]), device=self.device)
            tr = text_rows_fn(ids)
            role, body = tr[:3], tr[3:]
            dt = role.dtype
            head = torch.stack([self.tts_pad + self.c_think, self.tts_pad + self.c_think_b,
                                self.tts_pad + self.c_lang, self.tts_pad + self.c_think_e,
                                self.tts_pad + spk, self.tts_bos + self.c_pad]).to(dt)
            body = body + self.c_pad.to(dt)
            tail = torch.stack([self.tts_eos + self.c_pad, self.tts_pad + self.c_bos]).to(dt)
            codes = it["codes"].to(self.device)
            fr = (self.frame_embeddings(codes) + self.tts_pad).to(dt)
            x = torch.cat([role, head, body, tail, fr], 0)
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


def mouth_loss(layout, emb, att, lab, frames, batch, sub_weight=0.3):
    """code0 CE (talker) + sub_weight * CE of codebooks 1..15 (code predictor), teacher forced.
    Cross-entropies are computed here explicitly: the models' own loss_function is transformers'
    ForCausalLMLoss, which shifts labels internally (the official SFT script passes pre-shifted labels
    to it, which looks off by one), so we never pass labels to the models."""
    talker = layout.talker
    out = talker(inputs_embeds=emb[:, :-1], attention_mask=att[:, :-1], output_hidden_states=True)
    logits = out.logits.float()                          # [B, T-1, 3072]; logits[t] predicts lab[t+1]
    loss0 = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)

    hid = out.hidden_states[0][-1]                       # [B, T-1, D] last layer
    rows = torch.stack([hid[b, r] for b, r, _ in frames])                       # row before frame k
    codes = torch.stack([batch[b]["codes"][k] for b, _, k in frames]).to(rows.device)  # [N, 16]
    cp = talker.code_predictor
    x = [rows.unsqueeze(1), talker.model.codec_embedding(codes[:, :1])]
    for g in range(1, layout.n_groups - 1):
        x.append(cp.get_input_embeddings()[g - 1](codes[:, g:g + 1]))
    sub_logits = cp.forward_finetune(inputs_embeds=torch.cat(x, 1)).logits.float()  # [N, 15, 2048]
    loss_sub = F.cross_entropy(sub_logits.reshape(-1, sub_logits.shape[-1]), codes[:, 1:].reshape(-1))
    return loss0 + sub_weight * loss_sub, loss0.detach(), loss_sub.detach()
