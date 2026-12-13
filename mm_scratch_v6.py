"""
mm_scratch_v6.py - from-scratch ANY-TO-ANY multimodal model, trained only on YOUR data.

  INPUT : any mix of image, video, audio, text (question)
  OUTPUT: text  AND  images   (the model can "draw")

Nothing pretrained. Own BPE tokenizer, own image tokenizer (VQ-VAE), own encoders, own
transformer (RoPE, GQA, QK-norm, SwiGLU, KV-cache, optional resampler, modality dropout...).

HOW IMAGE OUTPUT WORKS
  1. `train-vq`  learns an image "alphabet": a VQ-VAE turns a 128x128 picture into 16x16 = 256 codes.
  2. `train`     the language model learns to write those codes after the special <draw> token,
                 exactly like it writes words. Decoding the codes with the VQ-VAE gives the picture.
  Audio / video OUTPUT is not included (audio and video are inputs only).

NEW IN v6 (over v5)
  * Tokenizer: GPT-2-style pre-tokenization + word cache -> BPE training/encoding is far faster.
  * Image codes no longer drown the text: --img-weight scales the loss of the 256 image-code tokens.
  * --img-temp samples image codes at their own temperature (generate / chat).
  * `check` now really reports unreadable videos (v5 silently turned them into black frames).
  * 24-bit wav support; non-UTF-8 text files no longer crash dataset scanning.
  * Atomic checkpoint writes (a crash mid-save can't corrupt your best model) and
    torch.load(weights_only=True) so opening a checkpoint can't execute code.
  * Training warns about truncated prompts/answers and prints a sample prediction every few epochs;
    the VQ-VAE uses a cosine LR schedule and reports codebook perplexity.
  * `eval` also reports teacher-forced token accuracy for text AND image codes.
  * serve: max-token slider.
  * Classifier-free guidance for drawing: train with --cond-drop (default 0.1), draw with --cfg 2.
  * chat streams answers token by token; generate takes --count N (several drawings) and --seed.
  * train --val data_val/ uses a separate validation folder; every epoch is also logged to a .csv.
  * train-vq writes vq_recon.png (originals above, reconstructions below) so you can judge the alphabet.
  * `check` warns when one answer dominates the data (the baseline a model must beat).
  * --precision auto|bf16|fp16|fp32: older GPUs (no bf16) now train in fp16 with loss scaling instead of fp32.
  * chat --memory N keeps the last N question/answer pairs in the prompt (/reset clears them). Prompts that
    are too long now lose their OLDEST tokens, so the newest question always survives. To make the model use
    history, train on prompts written the same way: previous questions and answers one per line, new question last.

YOUR DATA: one folder, files of one sample share a name:
    data/001.jpg  data/001.mp4  data/001.wav   input media (any subset, all optional)
    data/001.prompt.txt                        optional question / instruction
    data/001.txt                               text answer (required unless there is an .out image)
    data/001.out.png                           optional target image the model should learn to draw

Install:  pip install torch numpy pillow opencv-python      (video: opencv, mp3 etc: torchaudio, web UI: gradio)

Commands:
    python mm_scratch_v6.py demo                              # tiny test dataset incl. drawing
    python mm_scratch_v6.py selftest
    python mm_scratch_v6.py check data/                       # find broken files, print stats
    python mm_scratch_v6.py train-vq data/ --steps 3000       # only if you want image OUTPUT
    python mm_scratch_v6.py train data/ --epochs 30 --size small [--latents 32] [--corpus book.txt] [--img-weight 0.25] [--val data_val/] [--resume]
    python mm_scratch_v6.py eval data_val/ --show 8
    python mm_scratch_v6.py generate --image a.jpg --prompt "What is this?"
    python mm_scratch_v6.py generate --prompt "draw a red square" --draw --out result.png [--cfg 2 --count 4 --seed 1]
    python mm_scratch_v6.py chat --video clip.mp4 [--memory 3]             # in chat, start a line with /draw to get an image
    python mm_scratch_v6.py serve
    python mm_scratch_v6.py summary --size small
(Checkpoints from v1-v5 are not compatible - retrain.)
"""
import argparse, codecs, contextlib, copy, math, os, random, re, time, wave
from collections import Counter
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

# ---------------- config ----------------
BOS, SEP, IMG_TOK = 256, 257, 258            # special tokens; BPE merges start at 259
SIZES = {"tiny": (128, 4, 4, 2), "small": (256, 8, 8, 4), "base": (384, 12, 6, 3)}  # dim, layers, heads, kv-heads
D, LAYERS, HEADS, KV_HEADS = SIZES["small"]
LATENTS = 0                                  # >0: compress each modality to this many tokens
DROPOUT = 0.1
IMG, PATCH = 128, 16                         # image 128x128 -> 64 tokens
VID, FRAMES = 64, 8                          # video 8 frames 64x64 -> 128 tokens
SR, AUD_SEC, NFFT, HOP, STACK, N_MELS = 16000, 4, 400, 160, 4, 80   # audio 4 s -> 100 tokens
GRID = IMG // 8                              # image OUTPUT grid: 16x16 codes
N_CODES = GRID * GRID
MAX_TEXT, PROMPT_MAX = 192, 48
ANS_MAX = MAX_TEXT - PROMPT_MAX - 2
N_IMG, N_VID = (IMG // PATCH) ** 2, FRAMES * (VID // PATCH) ** 2
N_AUD = (SR * AUD_SEC // HOP) // STACK
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
BEST, LAST, VQ_FILE = "mm_scratch_v6.pt", "mm_scratch_v6_last.pt", "mm_scratch_v6_vq.pt"
LOG = "mm_scratch_v6_log.csv"
EXT = {"image": {".jpg", ".jpeg", ".png", ".webp", ".bmp"},
       "video": {".mp4", ".avi", ".mov", ".mkv", ".webm"},
       "audio": {".wav", ".mp3", ".flac", ".ogg", ".m4a"}}
INF = float("inf")
PREC = "auto"                                # training precision, set by --precision


def configure(size, latents=0):
    global D, LAYERS, HEADS, KV_HEADS, LATENTS
    D, LAYERS, HEADS, KV_HEADS = SIZES[size]
    LATENTS = latents


def clip_prompt(ids):
    """Prompts longer than PROMPT_MAX keep their END (the newest question), not their start."""
    return ids[-PROMPT_MAX:]


def build_prompt(history, q, memory):
    """Chat prompt = last `memory` (question, answer) pairs, one per line, then the new question."""
    turns = history[-memory:] if memory > 0 else []
    return "\n".join([line for qa in turns for line in qa] + [q])


def tload(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=True)    # checkpoints hold only tensors + plain data


def save_atomic(obj, path):
    """Write to a temp file, then rename: a crash mid-save can't leave a half-written checkpoint."""
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------- tokenizer (byte-level BPE, trained from scratch) ----------------
PRE = re.compile(r" ?\S+|\s+")                 # GPT-2-style pre-tokenization: merges never cross word boundaries


class Tokenizer:
    def __init__(self, merges=()):
        self.merges = {tuple(p): 259 + i for i, p in enumerate(merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.vocab[BOS] = self.vocab[SEP] = self.vocab[IMG_TOK] = b""
        for (a, b), i in self.merges.items():
            self.vocab[i] = self.vocab[a] + self.vocab[b]
        self.size = 259 + len(self.merges)
        self._cache = {}

    @staticmethod
    def _merge(ids, pair, new):
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new); i += 2
            else:
                out.append(ids[i]); i += 1
        return out

    def train(self, text, vocab_size):
        words = {}                                           # unique chunk -> frequency (trains on uniques only)
        for w in PRE.findall(text):
            words[w] = words.get(w, 0) + 1
        seqs = {w: list(w.encode("utf-8")) for w in words}
        merges = []
        for new in range(259, vocab_size):
            counts = {}
            for w, ids in seqs.items():
                n = words[w]
                for p in zip(ids, ids[1:]):
                    counts[p] = counts.get(p, 0) + n
            if not counts:
                break
            best = max(counts, key=counts.get)
            if counts[best] < 2:
                break
            for w, ids in seqs.items():
                if len(ids) > 1:
                    seqs[w] = self._merge(ids, best, new)
            merges.append(best)
        self.__init__(merges)

    def _encode_chunk(self, w):
        ids = self._cache.get(w)
        if ids is None:
            ids = list(w.encode("utf-8"))
            while len(ids) >= 2:
                p = min(set(zip(ids, ids[1:])), key=lambda q: self.merges.get(q, INF))
                if p not in self.merges:
                    break
                ids = self._merge(ids, p, self.merges[p])
            if len(self._cache) < 50_000:
                self._cache[w] = ids
        return ids

    def encode(self, text):
        return [t for w in PRE.findall(text) for t in self._encode_chunk(w)]

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids if i in self.vocab).decode("utf-8", errors="replace")

    def merge_list(self):
        return [list(p) for p in self.merges]


# ---------------- language backbone ----------------
class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * self.w


def rope(x, offset):
    """Rotary position embedding. x: (B, heads, T, head_dim); positions start at `offset`."""
    T, hd = x.shape[2], x.shape[3]
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, device=x.device).float() / hd))
    f = torch.outer(torch.arange(offset, offset + T, device=x.device).float(), inv)
    cos, sin = f.cos()[None, None], f.sin()[None, None]
    x1, x2 = x.float().chunk(2, -1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).to(x.dtype)


def swiglu_hidden():
    return (D * 8 // 3 + 7) // 8 * 8


class Block(nn.Module):
    """Pre-norm block. main=True: RoPE + grouped-query attention (the backbone).
    main=False: plain attention for the small modality encoders. Returns (output, (k, v))."""
    def __init__(self, main=False):
        super().__init__()
        self.main = main
        self.kvh = KV_HEADS if main else HEADS
        hd = D // HEADS
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.qkv = nn.Linear(D, D + 2 * self.kvh * hd, bias=False)
        self.qn, self.kn = RMSNorm(hd), RMSNorm(hd)                      # QK-norm
        self.proj = nn.Linear(D, D, bias=False)
        h = swiglu_hidden()
        self.w1, self.w3, self.w2 = nn.Linear(D, h, bias=False), nn.Linear(D, h, bias=False), nn.Linear(h, D, bias=False)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x, mask=None, prefix_kv=None, offset=0):
        B, T, _ = x.shape
        hd = D // HEADS
        kvd = self.kvh * hd
        q, k, v = self.qkv(self.n1(x)).split([D, kvd, kvd], dim=2)
        q = self.qn(q.view(B, T, HEADS, hd).transpose(1, 2))
        k = self.kn(k.view(B, T, self.kvh, hd).transpose(1, 2))
        v = v.view(B, T, self.kvh, hd).transpose(1, 2)
        if self.main:
            q, k = rope(q, offset), rope(k, offset)
        kv = (k, v)                                                      # new tokens' keys/values (for caching)
        if prefix_kv is not None:
            k, v = torch.cat([prefix_kv[0], k], 2), torch.cat([prefix_kv[1], v], 2)
        if self.kvh != HEADS:
            k, v = k.repeat_interleave(HEADS // self.kvh, 1), v.repeat_interleave(HEADS // self.kvh, 1)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=DROPOUT if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        h = self.n2(x)
        return x + self.drop(self.w2(F.silu(self.w1(h)) * self.w3(h))), kv


# ---------------- input encoders ----------------
class PatchEmbed(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.proj = nn.Conv2d(3, D, PATCH, PATCH)
        self.pos = nn.Parameter(torch.randn(1, (size // PATCH) ** 2, D) * 0.02)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2) + self.pos


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed, self.blocks, self.norm = PatchEmbed(IMG), nn.ModuleList(Block() for _ in range(2)), RMSNorm(D)

    def forward(self, img):
        x = self.embed(img)
        for b in self.blocks:
            x, _ = b(x)
        return self.norm(x)


class VideoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed, self.blocks, self.norm = PatchEmbed(VID), nn.ModuleList(Block() for _ in range(2)), RMSNorm(D)
        self.time = nn.Parameter(torch.randn(1, FRAMES, 1, D) * 0.02)

    def forward(self, vid):                                 # (B,F,3,H,W)
        B, Fr = vid.shape[:2]
        x = (self.embed(vid.flatten(0, 1)).view(B, Fr, -1, D) + self.time).flatten(1, 2)
        for b in self.blocks:
            x, _ = b(x)
        return self.norm(x)


def mel_filterbank(n_mels=N_MELS, n_fft=NFFT, sr=SR):
    """Triangular mel filters, built by hand (no torchaudio needed). Returns (n_freq, n_mels)."""
    hz2mel = lambda f: 2595 * math.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = torch.tensor([mel2hz(m) for m in np.linspace(0, hz2mel(sr / 2), n_mels + 2)], dtype=torch.float32)
    freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = torch.zeros(n_fft // 2 + 1, n_mels)
    for m in range(n_mels):
        l, c, r = pts[m], pts[m + 1], pts[m + 2]
        fb[:, m] = torch.clamp(torch.minimum((freqs - l) / (c - l), (r - freqs) / (r - c)), min=0)
    return fb


class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(NFFT))
        self.register_buffer("fb", mel_filterbank())
        self.proj = nn.Linear(STACK * N_MELS, D)
        self.pos = nn.Parameter(torch.randn(1, N_AUD, D) * 0.02)
        self.blocks, self.norm = nn.ModuleList(Block() for _ in range(2)), RMSNorm(D)

    def forward(self, wav):                                 # (B,samples)
        with (torch.autocast(wav.device.type, enabled=False) if wav.device.type in ("cuda", "cpu") else contextlib.nullcontext()):
            power = torch.stft(wav.float(), NFFT, HOP, window=self.window, return_complex=True).abs().pow(2)
            mel = torch.log(torch.einsum("bft,fm->btm", power, self.fb) + 1e-5)
            mel = (mel - mel.mean((1, 2), keepdim=True)) / (mel.std((1, 2), keepdim=True) + 1e-5)
        x = self.proj(mel[:, : N_AUD * STACK].reshape(wav.shape[0], N_AUD, -1)) + self.pos
        for b in self.blocks:
            x, _ = b(x)
        return self.norm(x)


class Resampler(nn.Module):
    """Perceiver-style: n learned queries cross-attend to a long token sequence -> n tokens."""
    def __init__(self, n):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, n, D) * 0.02)
        self.nq, self.nx, self.n2 = RMSNorm(D), RMSNorm(D), RMSNorm(D)
        self.wq, self.wkv, self.wo = nn.Linear(D, D, bias=False), nn.Linear(D, 2 * D, bias=False), nn.Linear(D, D, bias=False)
        h = swiglu_hidden()
        self.w1, self.w3, self.w2 = nn.Linear(D, h, bias=False), nn.Linear(D, h, bias=False), nn.Linear(h, D, bias=False)

    def forward(self, x):
        B, n = x.shape[0], self.q.shape[1]
        hd = D // HEADS
        q = self.wq(self.nq(self.q)).expand(B, -1, -1)
        k, v = self.wkv(self.nx(x)).chunk(2, -1)
        sp = lambda t: t.reshape(B, -1, HEADS, hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(sp(q), sp(k), sp(v))
        h = self.q.expand(B, -1, -1) + self.wo(a.transpose(1, 2).reshape(B, n, D))
        g = self.n2(h)
        return h + self.w2(F.silu(self.w1(g)) * self.w3(g))


# ---------------- the full model ----------------
class MultiModalLM(nn.Module):
    """vocab = text tokens + image-code tokens. The last `codes` ids are image codes (0 = no image output)."""
    def __init__(self, vocab, codes=0):
        super().__init__()
        self.vocab, self.codes, self.code_lo = vocab, codes, vocab - codes
        self.encoders = nn.ModuleList([ImageEncoder(), VideoEncoder(), AudioEncoder()])
        self.res = nn.ModuleList(Resampler(LATENTS) for _ in range(3)) if LATENTS else None
        self.names = ("image", "video", "audio")
        self.counts = (LATENTS,) * 3 if LATENTS else (N_IMG, N_VID, N_AUD)
        self.missing = nn.Parameter(torch.randn(3, D) * 0.02)    # stand-in for an absent modality
        self.kind = nn.Embedding(4, D)                           # image / video / audio / text
        self.tok = nn.Embedding(vocab, D)
        self.blocks = nn.ModuleList(Block(main=True) for _ in range(LAYERS))
        self.norm = RMSNorm(D)
        self.head = nn.Linear(D, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)
        s = 1 / math.sqrt(2 * LAYERS)                            # depth-scaled residual init
        for b in self.blocks:
            b.proj.weight.data.mul_(s)
            b.w2.weight.data.mul_(s)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def encode(self, batch):
        B, parts = batch["has"].shape[0], []
        for k, enc in enumerate(self.encoders):
            has = batch["has"][:, k]
            fill = self.missing[k].view(1, 1, D).expand(B, self.counts[k], D)
            if has.any():
                out = enc(batch[self.names[k]])
                if self.res is not None:
                    out = self.res[k](out)
                t = torch.where(has[:, None, None], out, fill.to(out.dtype))
            else:
                t = fill
            parts.append(t + self.kind.weight[k].to(t.dtype))
        return torch.cat(parts, 1)                               # (B, P, D)

    def prefix_kv(self, prefix):
        """Media tokens go through the backbone once (positions 0..P-1); keep each layer's K/V."""
        kvs, x = [], prefix
        for b in self.blocks:
            x, kv = b(x, offset=0)
            kvs.append(kv)
        return kvs

    def run_text(self, ids, kvs, cache=None):
        """Text/image-code tokens attend to all media + earlier tokens. With `cache`, only new tokens are computed."""
        L, dev = ids.shape[1], ids.device
        P = kvs[0][0].shape[2]
        t0 = 0 if cache is None else cache[0][0].shape[2]
        x = self.tok(ids) + self.kind.weight[3]
        mask = None
        if L > 1:
            i, j = torch.arange(L, device=dev)[:, None], torch.arange(P + t0 + L, device=dev)[None, :]
            mask = (j < P + t0) | ((j - P - t0) <= i)
        new = []
        for l, b in enumerate(self.blocks):
            pk, pv = kvs[l]
            if cache is not None:
                pk, pv = torch.cat([pk, cache[l][0]], 2), torch.cat([pv, cache[l][1]], 2)
            x, kv = b(x, mask, (pk, pv), P + t0)
            if cache is not None:
                kv = (torch.cat([cache[l][0], kv[0]], 2), torch.cat([cache[l][1], kv[1]], 2))
            new.append(kv)
        return self.head(self.norm(x)), new

    def forward(self, batch, ids, targets=None, ls=0.0, z=0.0, img_w=1.0):
        """img_w < 1 down-weights the (many) image-code targets so they don't drown out the text answer."""
        logits, _ = self.run_text(ids, self.prefix_kv(self.encode(batch)))
        loss = None
        if targets is not None:
            lg, tg = logits.float().reshape(-1, self.vocab), targets.reshape(-1)
            per = F.cross_entropy(lg, tg, ignore_index=-100, label_smoothing=ls, reduction="none")
            w = (tg != -100).float()
            if img_w != 1.0 and self.codes:
                w = w * torch.where(tg >= self.code_lo, img_w, 1.0)
            loss = (per * w).sum() / w.sum().clamp(min=1e-8)
            if z > 0:                                            # z-loss keeps output logits from drifting
                loss = loss + z * (torch.logsumexp(lg[tg != -100], -1) ** 2).mean()
        return logits, loss

    @torch.no_grad()
    def generate_kv(self, kvs, prompt_ids=(), n=100, temp=0.7, top_k=40, top_p=0.9, min_p=0.0, rep=1.1,
                    draw=False, allow_img=True, img_temp=None, cfg=1.0, on_token=None):
        """One sample at a time. Returns [(text_ids, image_code_ids)]. image_code_ids is empty unless
        the model drew (it emits the <draw> token itself, or draw=True forces it right after the prompt)."""
        assert kvs[0][0].shape[0] == 1, "generation handles one sample at a time"
        if draw and not self.codes:
            raise ValueError("this model was trained without image output (see train-vq)")
        seq = [BOS] + list(prompt_ids) + [SEP] + ([IMG_TOK] if draw else [])
        ids = torch.tensor([seq], device=kvs[0][0].device)
        budget = max(0, min(n, MAX_TEXT - len(seq)))
        text, codes, img_mode = [], [], draw
        logits, cache = self.run_text(ids, kvs)
        use_cfg = cfg != 1.0 and self.codes > 0                  # classifier-free guidance for image codes:
        u_ids = torch.tensor([[BOS, SEP, IMG_TOK]], device=ids.device)   # a second pass with an EMPTY prompt
        ulogits = ucache = None
        fresh = False
        if use_cfg and draw:
            ulogits, ucache = self.run_text(u_ids, kvs)
        while True:
            if not img_mode and len(text) >= budget:
                break
            lg = logits[:, -1].float()                           # (1, V)
            if img_mode:
                if ucache is not None:                           # push the codes toward what the prompt asks for
                    lc, lu = F.log_softmax(lg, -1), F.log_softmax(ulogits[:, -1].float(), -1)
                    lg = lu + cfg * (lc - lu)
                lg[:, : self.code_lo] = -INF                     # only image codes allowed
            else:
                if self.codes:
                    lg[:, self.code_lo:] = -INF                  # no codes without the <draw> token
                if not (allow_img and self.codes):
                    lg[:, IMG_TOK] = -INF
                if rep != 1.0:
                    for t in set(text):
                        lg[0, t] = lg[0, t] / rep if lg[0, t] > 0 else lg[0, t] * rep
            t = img_temp if (img_mode and img_temp is not None) else temp
            if t <= 0:
                nxt = lg.argmax(-1, keepdim=True)
            else:
                lg = lg / t
                v, _ = torch.topk(lg, min(top_k, self.vocab))
                lg[lg < v[:, [-1]]] = -INF
                probs = F.softmax(lg, -1)
                if min_p > 0:
                    probs = probs.masked_fill(probs < min_p * probs.max(-1, keepdim=True).values, 0)
                sp, si = probs.sort(-1, descending=True)
                sp[(sp.cumsum(-1) - sp) > top_p] = 0                 # nucleus sampling
                nxt = si.gather(-1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1))
            tok = nxt.item()
            if img_mode:
                codes.append(tok - self.code_lo)
                if len(codes) >= N_CODES:
                    break
            elif tok == BOS:
                break
            elif tok == IMG_TOK:
                img_mode = True
                if use_cfg:
                    ulogits, ucache = self.run_text(u_ids, kvs)      # already contains <draw>
                    fresh = True
            else:
                text.append(tok)
                if on_token:
                    on_token(tok)
            logits, cache = self.run_text(nxt, kvs, cache)
            if ucache is not None and not fresh:
                ulogits, ucache = self.run_text(nxt, kvs, ucache)
            fresh = False
        return [(text, codes)]

    @torch.no_grad()
    def generate(self, batch, prompt_ids=(), **kw):
        return self.generate_kv(self.prefix_kv(self.encode(batch)), prompt_ids, **kw)


# ---------------- image tokenizer for image OUTPUT (VQ-VAE) ----------------
class VQVAE(nn.Module):
    """128x128 image <-> 16x16 grid of discrete codes (a learned 'image alphabet')."""
    def __init__(self, codes=512, dim=64, ch=64):
        super().__init__()
        self.codes, self.dim = codes, dim
        self.enc = nn.Sequential(
            nn.Conv2d(3, ch, 4, 2, 1), nn.GELU(), nn.Conv2d(ch, 2 * ch, 4, 2, 1), nn.GELU(),
            nn.Conv2d(2 * ch, 2 * ch, 4, 2, 1), nn.GELU(), nn.Conv2d(2 * ch, 2 * ch, 3, 1, 1), nn.GELU(),
            nn.Conv2d(2 * ch, dim, 1))
        self.book = nn.Embedding(codes, dim)
        self.book.weight.data.uniform_(-1 / codes, 1 / codes)
        self.dec = nn.Sequential(
            nn.Conv2d(dim, 2 * ch, 3, 1, 1), nn.GELU(), nn.ConvTranspose2d(2 * ch, 2 * ch, 4, 2, 1), nn.GELU(),
            nn.ConvTranspose2d(2 * ch, ch, 4, 2, 1), nn.GELU(), nn.ConvTranspose2d(ch, ch, 4, 2, 1), nn.GELU(),
            nn.Conv2d(ch, 3, 3, 1, 1))

    def quantize(self, z):
        B, C, H, W = z.shape
        flat = z.permute(0, 2, 3, 1).reshape(-1, C)
        w = self.book.weight
        idx = ((flat ** 2).sum(1, keepdim=True) - 2 * flat @ w.t() + (w ** 2).sum(1)[None]).argmin(1)
        zq = self.book(idx).view(B, H, W, C).permute(0, 3, 1, 2)
        return zq, idx.view(B, H, W), flat

    def forward(self, x):                                    # x in [-1, 1]
        z = self.enc(x)
        zq, idx, flat = self.quantize(z)
        commit = 0.25 * F.mse_loss(zq.detach(), z) + F.mse_loss(zq, z.detach())
        return self.dec(z + (zq - z).detach()), commit, idx, flat

    @torch.no_grad()
    def encode_codes(self, x):                               # -> (B, GRID, GRID) long
        return self.quantize(self.enc(x))[1]

    @torch.no_grad()
    def decode_codes(self, idx):                             # (B, GRID, GRID) long -> (B,3,H,W) in [-1,1]
        return self.dec(self.book(idx).permute(0, 3, 1, 2)).clamp(-1, 1)


def load_vq():
    if not os.path.exists(VQ_FILE):
        raise SystemExit(f"{VQ_FILE} not found. Run:  python mm_scratch_v6.py train-vq <your data folder>")
    ck = tload(VQ_FILE, DEV)
    vq = VQVAE(ck["codes"]).to(DEV)
    vq.load_state_dict(ck["model"])
    return vq.eval()


def train_vq(a):
    paths = [p for p in sorted(Path(a.folder).rglob("*")) if p.suffix.lower() in EXT["image"]][: a.max_images]
    if not paths:
        raise SystemExit("No images found in that folder.")
    print(f"learning an image alphabet from {len(paths)} images ({a.codes} codes)")
    imgs = torch.stack([load_image(p) for p in paths])       # uint8 (N,3,H,W)
    vq = VQVAE(a.codes).to(DEV)
    opt = torch.optim.AdamW(vq.parameters(), lr=a.lr)
    usage = torch.zeros(a.codes)
    for step in range(a.steps):
        for g in opt.param_groups:                           # warmup + cosine decay
            g["lr"] = a.lr * min(1, (step + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        x = imgs[torch.randint(len(imgs), (a.batch,))].to(DEV).float() / 127.5 - 1
        out, commit, idx, flat = vq(x)
        rec = F.mse_loss(out, x)
        opt.zero_grad(set_to_none=True)
        (rec + commit).backward()
        opt.step()
        usage.index_add_(0, idx.flatten().cpu(), torch.ones(idx.numel()))
        if (step + 1) % 200 == 0:                            # restart unused codes so the alphabet doesn't collapse
            dead = (usage == 0).nonzero().flatten()
            if len(dead):
                pick = flat.detach()[torch.randint(len(flat), (len(dead),), device=flat.device)]
                vq.book.weight.data[dead.to(DEV)] = pick
            p_ = usage / usage.sum().clamp(min=1)
            ppl = math.exp(-(p_ * (p_ + 1e-10).log()).sum().item())     # effective number of codes in use
            print(f"step {step + 1}/{a.steps}  reconstruction error {rec.item():.4f}  "
                  f"codes in use ~{ppl:.0f}/{a.codes}  restarted {len(dead)}")
            usage.zero_()
    save_atomic({"model": vq.state_dict(), "codes": a.codes}, VQ_FILE)
    save_recon_sheet(vq, imgs)
    print(f"saved {VQ_FILE}. Now run:  python mm_scratch_v6.py train {a.folder}")


@torch.no_grad()
def save_recon_sheet(vq, imgs, path="vq_recon.png", n=8):
    """Top row: 8 training images. Bottom row: the same images squeezed through the learned alphabet."""
    from PIL import Image
    vq.eval()
    x = imgs[torch.randperm(len(imgs))[:n]].to(DEV).float() / 127.5 - 1
    out = vq(x)[0].clamp(-1, 1)
    sheet = torch.cat([torch.cat(list(x), 2), torch.cat(list(out), 2)], 1)
    Image.fromarray(((sheet.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)).save(path)
    print(f"alphabet preview: {path} (top = originals, bottom = reconstructions); mean abs error {(x - out).abs().mean().item():.3f}")


def encode_outputs(rows, vq):
    """For samples with an .out image: its 256 image codes (else None)."""
    outs = [None] * len(rows)
    idx = [i for i, r in enumerate(rows) if "out" in r]
    for s in range(0, len(idx), 32):
        chunk = idx[s:s + 32]
        x = torch.stack([load_image(rows[i]["out"]) for i in chunk]).to(DEV).float() / 127.5 - 1
        for i, c in zip(chunk, vq.encode_codes(x).flatten(1).cpu().tolist()):
            outs[i] = c
    return outs


def codes_to_image(codes, vq):
    from PIL import Image
    idx = torch.tensor(codes, device=DEV).view(1, GRID, GRID)
    arr = ((vq.decode_codes(idx)[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


# ---------------- loading your files ----------------
def load_audio(path):
    path = Path(path)
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as w:
            sr, ch, sw, raw = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.readframes(w.getnframes())
        if sw == 2:
            x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
        elif sw == 4:
            x = np.frombuffer(raw, np.int32).astype(np.float32) / 2147483648
        elif sw == 3:                                       # 24-bit
            b = np.frombuffer(raw[: len(raw) // 3 * 3], np.uint8).reshape(-1, 3).astype(np.int32)
            v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float32) / 8388608
        elif sw == 1:
            x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
        else:
            raise ValueError(f"{path}: {8 * sw}-bit wav not supported; re-export as 16-bit")
        wav = torch.from_numpy(x[: len(x) // ch * ch].reshape(-1, ch).mean(1))
    else:
        import torchaudio                                   # needed for mp3/flac/ogg/m4a
        wav, sr = torchaudio.load(str(path))
        wav = wav.mean(0)
    if sr != SR:
        wav = F.interpolate(wav[None, None], size=max(1, int(len(wav) * SR / sr)), mode="linear", align_corners=False)[0, 0]
    n = SR * AUD_SEC
    return F.pad(wav[:n], (0, max(0, n - len(wav))))


def load_image(path):
    from PIL import Image
    im = Image.open(path).convert("RGB").resize((IMG, IMG))
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)          # uint8


def load_video(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("cannot open video")
    total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    frames, last, got = [], np.zeros((VID, VID, 3), np.uint8), 0
    for i in np.linspace(0, total - 1, FRAMES).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            last, got = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (VID, VID)), got + 1
        frames.append(last)
    cap.release()
    if not got:                                              # some codecs can't seek: fall back to reading in order
        cap, allf = cv2.VideoCapture(str(path)), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            allf.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (VID, VID)))
        cap.release()
        if not allf:
            raise ValueError("video has no readable frames")
        frames = [allf[i] for i in np.linspace(0, len(allf) - 1, FRAMES).astype(int)]
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()  # uint8


def load_raw(image=None, video=None, audio=None):
    """Decode files once (cache-friendly: uint8 pixels, float audio)."""
    return {"image": load_image(image) if image else torch.zeros(3, IMG, IMG, dtype=torch.uint8),
            "video": load_video(video) if video else torch.zeros(FRAMES, 3, VID, VID, dtype=torch.uint8),
            "audio": load_audio(audio) if audio else torch.zeros(SR * AUD_SEC),
            "has": torch.tensor([bool(image), bool(video), bool(audio)])}


def aug_visual(x):                                           # float (N,3,H,W) in [0,1]; same crop for all frames
    _, _, H, W = x.shape
    s = random.uniform(0.8, 1.0)
    h, w = int(H * s), int(W * s)
    y0, x0 = random.randint(0, H - h), random.randint(0, W - w)
    x = F.interpolate(x[:, :, y0:y0 + h, x0:x0 + w], size=(H, W), mode="bilinear", align_corners=False)
    return (x * random.uniform(0.8, 1.2) + random.uniform(-0.1, 0.1)).clamp(0, 1)


def aug_audio(w):
    w = torch.roll(w * random.uniform(0.6, 1.4), random.randint(-SR // 4, SR // 4))
    return w + torch.randn_like(w) * 0.005 * w.abs().max().clamp(min=1e-3)


def finalize(raw, augment, moddrop=0.0):
    img, vid, aud, has = raw["image"].float() / 255, raw["video"].float() / 255, raw["audio"].clone(), raw["has"].clone()
    if augment:
        if moddrop > 0 and has.sum() > 1 and random.random() < moddrop:      # modality dropout
            has[random.choice(has.nonzero().flatten().tolist())] = False
        if has[0]: img = aug_visual(img[None])[0]
        if has[1]: vid = aug_visual(vid)
        if has[2]: aud = aug_audio(aud)
    return {"image": img * 2 - 1, "video": vid * 2 - 1, "audio": aud, "has": has}


def scan_folder(folder):
    groups = {}
    for p in sorted(Path(folder).rglob("*")):
        if not p.is_file():
            continue
        suf, stem = p.suffix.lower(), p.with_suffix("")
        if suf == ".txt":
            if stem.suffix == ".prompt":
                groups.setdefault(str(stem.with_suffix("")), {})["prompt"] = p
            else:
                groups.setdefault(str(stem), {})["text"] = p
        for kind, exts in EXT.items():
            if suf in exts:
                if kind == "image" and stem.suffix == ".out":            # 001.out.png = image to draw
                    groups.setdefault(str(stem.with_suffix("")), {})["out"] = p
                else:
                    groups.setdefault(str(stem), {})[kind] = p
    rows = []
    for key, g in groups.items():
        if "text" not in g and "out" not in g:
            print(f"skip (needs a .txt answer or a .out image): {key}")
            continue
        g["text"] = g["text"].read_text(encoding="utf-8", errors="replace").strip() if "text" in g else ""
        if "prompt" in g:
            g["prompt"] = g["prompt"].read_text(encoding="utf-8", errors="replace").strip()
        rows.append(g)
    return rows


def corpus_rows(path, n):
    """Split a big text file into ~400-character chunks that become text-only training samples."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore").replace("\n", " ")
    chunks, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        if len(cur) + len(s) > 400:
            if cur:
                chunks.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    chunks.append(cur)
    chunks = [c for c in chunks if len(c) > 40]
    random.shuffle(chunks)
    return [{"text": c} for c in chunks[:n]]


class FolderData(torch.utils.data.Dataset):
    def __init__(self, rows, tok, train, cache, moddrop=0.0, outs=None, cond_drop=0.0):
        self.rows, self.train, self.moddrop, self.cond_drop = rows, train, moddrop, cond_drop
        self.cache = {} if cache else None
        self.p = [tok.encode(r.get("prompt", "")) for r in rows]
        self.a = [tok.encode(r["text"]) for r in rows]
        self.cut = (sum(len(x) > PROMPT_MAX for x in self.p), sum(len(x) > ANS_MAX for x in self.a))
        self.p, self.a = [clip_prompt(x) for x in self.p], [x[:ANS_MAX] for x in self.a]
        if outs:                                             # answer = text, then <draw> + image codes
            for i, c in enumerate(outs):
                if c is not None:
                    self.a[i] = self.a[i] + [IMG_TOK] + [tok.size + x for x in c]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.cache is not None and i in self.cache:
            raw = self.cache[i]
        else:
            r = self.rows[i]
            try:
                raw = load_raw(r.get("image"), r.get("video"), r.get("audio"))
            except Exception as e:
                raise RuntimeError(f"could not load sample {r}: {e}")
            if self.cache is not None:
                self.cache[i] = raw
        p = self.p[i]
        if self.cond_drop and IMG_TOK in self.a[i] and random.random() < self.cond_drop:
            p = []                                           # unconditional drawing: what --cfg at inference contrasts against
        return finalize(raw, self.train, self.moddrop), p, self.a[i]


def collate(items):
    batch = {k: torch.stack([m[k] for m, _, _ in items]) for k in ("image", "video", "audio", "has")}
    seqs = [[BOS] + p + [SEP] + a + [BOS] for _, p, a in items]
    L = max(len(s) for s in seqs) - 1
    ids = torch.zeros(len(items), L, dtype=torch.long)
    tgt = torch.full((len(items), L), -100, dtype=torch.long)
    for n, (s, (_, p, _a)) in enumerate(zip(seqs, items)):
        ids[n, : len(s) - 1] = torch.tensor(s[:-1])
        tgt[n, : len(s) - 1] = torch.tensor(s[1:])
        tgt[n, : len(p) + 1] = -100                          # learn the answer only, not the question
    return batch, ids, tgt


def to_dev(x):
    return {k: v.to(DEV) for k, v in x.items()} if isinstance(x, dict) else x.to(DEV)


def resolve_precision():
    p = PREC
    if p == "auto":                                          # bf16 if the GPU has it, else fp16 (+ loss scaling)
        p = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if DEV == "cuda" else "fp32"
    return p


def amp():
    p = resolve_precision()
    if p == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(DEV, dtype=torch.bfloat16 if p == "bf16" else torch.float16)


def n_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


# ---------------- training ----------------
@torch.no_grad()
def val_loss(model, loader, img_w=1.0):
    model.eval()
    tot, n = 0.0, 0
    for b, i, t in loader:
        with amp():
            _, loss = model(to_dev(b), to_dev(i), to_dev(t), img_w=img_w)
        tot, n = tot + loss.item(), n + 1
    return tot / max(n, 1)


@torch.no_grad()
def preview(model, tok, ds):
    """Greedy-decode the first text-answer sample so you can watch the model learn."""
    for i in range(len(ds)):
        if not ds.a[i] or IMG_TOK in ds.a[i]:
            continue
        sample, p, ans = ds[i]
        batch = {k: v[None].to(DEV) for k, v in sample.items()}
        pred = tok.decode(model.generate(batch, p, n=ANS_MAX, temp=0, rep=1.0, allow_img=False)[0][0]).strip()
        print(f"    sample  Q: {tok.decode(p) or '-'} | true: {tok.decode(ans).strip()} | pred: {pred}")
        return


def wants_decay(name, p):
    return p.ndim >= 2 and not any(s in name for s in ("tok", "pos", "kind", "missing", "time")) and not name.endswith(".q")


def train(a):
    global DROPOUT, PREC
    random.seed(a.seed); torch.manual_seed(a.seed); np.random.seed(a.seed)
    rows = scan_folder(a.folder)
    if not rows:
        raise SystemExit("No samples found. Each sample needs a .txt answer or a .out image (see --help).")
    print(f"{len(rows)} samples: {sum(any(k in r for k in EXT) for r in rows)} with input media, "
          f"{sum('prompt' in r for r in rows)} with prompts, {sum('out' in r for r in rows)} with image targets")

    ck = tload(LAST) if a.resume and os.path.exists(LAST) else None
    if a.resume and not ck:
        print("no resume file found, starting fresh")
    size, latents = (ck["size"], ck["latents"]) if ck else (a.size, a.latents)
    configure(size, latents)
    DROPOUT, PREC = a.dropout, a.precision

    if a.val:                                                # separate validation folder
        val_rows, train_rows = scan_folder(a.val), rows
        if not val_rows:
            raise SystemExit(f"No samples found in --val folder {a.val}")
        random.shuffle(train_rows)
    else:
        random.shuffle(rows)
        n_val = max(1, len(rows) // 10) if len(rows) >= 10 else 0
        val_rows, train_rows = rows[:n_val], rows[n_val:]
    extra = corpus_rows(a.corpus, a.corpus_rows) if a.corpus else []
    if extra:
        print(f"mixing in {len(extra)} text-only chunks from {a.corpus}")
    train_rows = train_rows + extra

    if ck:
        tok = Tokenizer(ck["merges"])
    else:
        tok = Tokenizer()
        tok.train("\n".join(r["text"] + "\n" + r.get("prompt", "") for r in rows + extra)[:300_000], a.vocab)
    print(f"tokenizer: {tok.size} tokens")

    codes, outs_tr, outs_va = 0, None, None
    if any("out" in r for r in train_rows + val_rows):
        vq = load_vq()
        codes = vq.codes
        if ck and ck["codes"] != codes:
            raise SystemExit("image alphabet size differs from the resumed model; retrain from scratch")
        outs_tr, outs_va = encode_outputs(train_rows, vq), encode_outputs(val_rows, vq)
        del vq
        print(f"image output enabled: {codes} codes, {N_CODES} tokens per image")

    workers = 0 if a.cache else a.workers                    # RAM cache lives in the main process
    mk = lambda r, outs, train: torch.utils.data.DataLoader(
        FolderData(r, tok, train and not a.no_aug, a.cache, a.moddrop if train else 0.0, outs, a.cond_drop if train else 0.0),
        batch_size=a.batch, shuffle=train, collate_fn=collate,
        num_workers=workers, pin_memory=DEV == "cuda", persistent_workers=workers > 0)
    tr, va = mk(train_rows, outs_tr, True), (mk(val_rows, outs_va, False) if val_rows else None)
    cut_p, cut_a = tr.dataset.cut
    if cut_p or cut_a:
        print(f"warning: {cut_p} prompts longer than {PROMPT_MAX} tokens and {cut_a} answers longer than {ANS_MAX} tokens "
              f"will be truncated (prompts keep their end, answers their start; see PROMPT_MAX / MAX_TEXT)")

    model = MultiModalLM(tok.size + codes, codes).to(DEV)
    if ck:
        model.load_state_dict(ck["model"])
    ema = copy.deepcopy(model).eval()
    if ck:
        ema.load_state_dict(ck["ema"])
    print(f"{size} model{f' (+{latents} latents/modality)' if latents else ''}, {n_params(model):.1f}M parameters on {DEV}")

    named = list(model.named_parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for n, p in named if wants_decay(n, p)], "weight_decay": a.wd},
         {"params": [p for n, p in named if not wants_decay(n, p)], "weight_decay": 0.0}],
        lr=a.lr, betas=(0.9, 0.95), fused=(DEV == "cuda"))
    prec = resolve_precision()
    scaler = torch.amp.GradScaler(DEV if prec == "fp16" else "cpu", enabled=prec == "fp16")   # fp16 needs loss scaling
    print(f"precision: {prec}")
    step, best, start = 0, float("inf"), 0
    if ck:
        opt.load_state_dict(ck["opt"])
        step, best, start = ck["step"], ck["best"], ck["epoch"]
        print(f"resuming from epoch {start}")
    total = a.epochs * math.ceil(len(tr) / a.accum)
    warm = max(1, min(100, total // 10))
    bad = 0
    meta = {"merges": tok.merge_list(), "size": size, "latents": latents, "codes": codes}

    if not ck or not os.path.exists(LOG):
        Path(LOG).write_text("epoch,train_loss,val_loss,seconds\n")
    for ep in range(start, a.epochs):
        t0, run, cnt = time.time(), 0.0, 0
        model.train()
        for bi, (batch, ids, tgt) in enumerate(tr):
            with amp():
                _, loss = model(to_dev(batch), to_dev(ids), to_dev(tgt), ls=a.ls, z=a.z, img_w=a.img_weight)
            if not torch.isfinite(loss):
                print("warning: non-finite loss, skipping batch")
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss / a.accum).backward()
            run, cnt = run + loss.item(), cnt + 1
            if (bi + 1) % a.accum == 0 or bi + 1 == len(tr):
                for g in opt.param_groups:
                    g["lr"] = a.lr * min(1, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total)))
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                d = min(a.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), model.parameters()):
                        pe.mul_(d).add_(p.detach(), alpha=1 - d)
                step += 1
        train_l = run / max(cnt, 1)
        score = val_loss(ema, va, a.img_weight) if va else train_l
        print(f"epoch {ep + 1}/{a.epochs}  train {train_l:.3f}" + (f"  val {score:.3f} (ppl {math.exp(min(score, 20)):.1f})" if va else "")
              + f"  {time.time() - t0:.0f}s")
        with open(LOG, "a") as f:
            f.write(f"{ep + 1},{train_l:.4f},{f'{score:.4f}' if va else ''},{time.time() - t0:.1f}\n")
        if va and a.preview_every and (ep + 1) % a.preview_every == 0:
            preview(ema, tok, va.dataset)
        if score < best - 1e-4:
            best, bad = score, 0
            save_atomic({"model": ema.state_dict(), **meta}, BEST)
        else:
            bad += 1
        save_atomic({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1,
                     "step": step, "best": best, **meta}, LAST)
        if a.patience and bad >= a.patience:
            print(f"early stop: no improvement for {a.patience} epochs")
            break
    print(f"best model saved to {BEST} (resume file: {LAST})")


# ---------------- using the model ----------------
def load_model():
    ck = tload(BEST, DEV)
    configure(ck["size"], ck.get("latents", 0))
    tok = Tokenizer(ck["merges"])
    codes = ck.get("codes", 0)
    model = MultiModalLM(tok.size + codes, codes).to(DEV)
    model.load_state_dict(ck["model"])
    return model.eval(), tok


def one_batch(image, video, audio):
    s = finalize(load_raw(image, video, audio), False)
    return {k: v[None].to(DEV) for k, v in s.items()}


def sample_args(a):
    return dict(n=a.tokens, temp=a.temp, top_k=a.top_k, top_p=a.top_p, min_p=a.min_p, rep=a.rep, img_temp=a.img_temp, cfg=a.cfg)


def generate(a):
    if a.seed is not None:
        random.seed(a.seed); torch.manual_seed(a.seed)
    model, tok = load_model()
    with torch.no_grad():
        kvs = model.prefix_kv(model.encode(one_batch(a.image, a.video, a.audio)))
    prompt, vq, out = clip_prompt(tok.encode(a.prompt)), None, Path(a.out)
    for k in range(a.count):
        text, codes = model.generate_kv(kvs, prompt, draw=a.draw, **sample_args(a))[0]
        if text:
            print(tok.decode(text))
        if codes:
            vq = vq or load_vq()
            path = out if a.count == 1 else out.with_name(f"{out.stem}_{k + 1}{out.suffix}")
            codes_to_image(codes, vq).save(path)
            print(f"[image saved to {path}]")


def chat(a):
    model, tok = load_model()
    with torch.no_grad():
        kvs = model.prefix_kv(model.encode(one_batch(a.image, a.video, a.audio)))
    vq, n_img, history = None, 0, []
    print("Media loaded. Ask anything (empty line to quit). Start a line with /draw to get an image."
          + (f" /reset clears the memory of the last {a.memory} turns." if a.memory else ""))
    while True:
        q = input("you> ").strip()
        if not q:
            break
        if q == "/reset":
            history.clear()
            print("(memory cleared)")
            continue
        draw = q.startswith("/draw")
        if draw:
            q = q[5:].strip()
        dec, shown = codecs.getincrementaldecoder("utf-8")("replace"), []

        def emit(t):                                         # stream tokens as they are produced
            if not shown:
                print("ai> ", end="")
            shown.append(t)
            print(dec.decode(tok.vocab.get(t, b"")), end="", flush=True)
        text, codes = model.generate_kv(kvs, clip_prompt(tok.encode(build_prompt(history, q, a.memory))), draw=draw, on_token=emit, **sample_args(a))[0]
        if shown:
            print(dec.decode(b"", final=True))
        history.append((q, tok.decode(text).strip() or "[image]"))
        if codes:
            vq = vq or load_vq()
            n_img += 1
            path = f"chat_image_{n_img}.png"
            codes_to_image(codes, vq).save(path)
            print(f"ai> [image saved to {path}]")


@torch.no_grad()
def evaluate_folder(a):
    """Exact-match accuracy of greedy text answers, plus teacher-forced next-token accuracy
    (text tokens and image-code tokens reported separately)."""
    model, tok = load_model()
    rows = scan_folder(a.folder)[: a.limit]
    outs = None
    if model.codes and any("out" in r for r in rows):
        vq = load_vq()
        outs = encode_outputs(rows, vq)
        del vq
    ds = FolderData(rows, tok, False, False, outs=outs)
    hits, n_exact = 0, 0
    right = {"text": 0, "image-code": 0}
    total = {"text": 0, "image-code": 0}
    for i in range(len(ds)):
        sample, p, ans = ds[i]
        b, ids, tgt = collate([(sample, p, ans)])
        pred_ids = model(to_dev(b), to_dev(ids))[0][0].argmax(-1).cpu()
        valid = tgt[0] != -100
        is_code = (tgt[0] >= model.code_lo) & valid
        for name, m in (("text", valid & ~is_code), ("image-code", is_code)):
            right[name] += (pred_ids[m] == tgt[0][m]).sum().item()
            total[name] += m.sum().item()
        if rows[i]["text"] and "out" not in rows[i]:
            batch = {k: v[None].to(DEV) for k, v in sample.items()}
            pred = tok.decode(model.generate(batch, p, n=ANS_MAX, temp=0, rep=1.0, allow_img=False)[0][0]).strip()
            gold = tok.decode(ans).strip()
            ok = pred.lower() == gold.lower()
            hits, n_exact = hits + ok, n_exact + 1
            if n_exact <= a.show:
                print(f"[{'OK ' if ok else 'BAD'}] Q: {tok.decode(p) or '-'}\n      true: {gold}\n      pred: {pred}")
    if n_exact:
        print(f"exact match: {hits}/{n_exact} = {100 * hits / n_exact:.1f}%")
    for name in right:
        if total[name]:
            print(f"teacher-forced {name} accuracy: {100 * right[name] / total[name]:.1f}% ({total[name]} tokens)")


def serve(a):
    import gradio as gr
    model, tok = load_model()
    vq = load_vq() if model.codes else None

    def ask(image, video, audio, question, draw, temp, tokens, cfg):
        text, codes = model.generate(one_batch(image or None, video or None, audio or None),
                                     clip_prompt(tok.encode(question or "")), n=int(tokens), temp=temp, cfg=cfg, draw=draw and bool(vq))[0]
        return tok.decode(text), (codes_to_image(codes, vq) if codes else None)

    gr.Interface(ask, [gr.Image(type="filepath", label="Image"), gr.Video(label="Video"),
                       gr.Audio(type="filepath", label="Audio"), gr.Textbox(label="Question / instruction"),
                       gr.Checkbox(label="Draw an image (needs image-output training)"),
                       gr.Slider(0, 1.5, value=0.7, label="Temperature (0 = most predictable)"),
                       gr.Slider(10, 190, value=100, step=10, label="Max answer tokens"),
                       gr.Slider(1, 4, value=1, step=0.5, label="Drawing guidance (1 = off, 2-3 = follow the prompt harder)")],
                 [gr.Textbox(label="Answer"), gr.Image(label="Generated image")],
                 title="My multimodal model").launch(share=a.share)


def check(a):
    """Open every file in your dataset, report broken ones and basic statistics."""
    rows = scan_folder(a.folder)
    loaders = {"image": load_image, "video": load_video, "audio": load_audio, "out": load_image}
    bad, counts = 0, {k: 0 for k in loaders}
    for r in rows:
        for k, fn in loaders.items():
            if k in r:
                counts[k] += 1
                try:
                    fn(r[k])
                except Exception as e:
                    bad += 1
                    print(f"BROKEN {k}: {r[k]}  ({type(e).__name__}: {e})")
    lens = sorted(len(r["text"]) for r in rows)
    print(f"{len(rows)} samples | " + ", ".join(f"{c} {k}" for k, c in counts.items()) +
          f" | {sum('prompt' in r for r in rows)} prompts | {bad} broken files")
    if lens:
        print(f"answer length (characters): min {lens[0]}, median {lens[len(lens) // 2]}, max {lens[-1]}")
    freq = Counter(r["text"] for r in rows if r["text"])
    if freq:
        top = freq.most_common(3)
        print("most common answers: " + ", ".join(f'"{t[:30]}" x{c}' for t, c in top))
        if top[0][1] / sum(freq.values()) > 0.5:
            print(f"note: {top[0][1] / sum(freq.values()):.0%} of answers are identical, so always saying that already "
                  f"scores {top[0][1] / sum(freq.values()):.0%} exact match - balance your data")
    if len(rows) < 100:
        print("note: under ~100 samples the model will mostly memorize; use --size tiny and expect simple behavior.")
    if any("out" in r for r in rows):
        print(f"image targets found: run train-vq first, then train. ({'vq file present' if os.path.exists(VQ_FILE) else 'no vq file yet'})")


def summary(a):
    configure(a.size, a.latents)
    m = MultiModalLM(a.vocab_size + a.codes, a.codes)
    print(f"size '{a.size}': dim {D}, {LAYERS} layers, {HEADS} heads ({KV_HEADS} KV heads), "
          f"vocab {a.vocab_size} text + {a.codes} image codes")
    print(f"tokens per input: image/video/audio = {'/'.join(str(c) for c in m.counts)}"
          f"{' (resampled)' if LATENTS else ''}; image output = {N_CODES} tokens\n")
    for i, e in enumerate(m.encoders):
        print(f"  {m.names[i] + ' encoder':18} {n_params(e):6.2f}M")
    if m.res is not None:
        print(f"  {'resamplers':18} {n_params(m.res):6.2f}M")
    print(f"  {'backbone':18} {n_params(m.blocks):6.2f}M   ({LAYERS} blocks: RoPE, GQA, QK-norm, SwiGLU)")
    print(f"  {'token embedding':18} {n_params(m.tok):6.2f}M   (also the output layer)")
    if a.codes:
        print(f"  {'image VQ-VAE':18} {n_params(VQVAE(a.codes)):6.2f}M   (separate file, used only to draw)")
    print(f"  {'language model':18} {n_params(m):6.2f}M")


# ---------------- demo & self test ----------------
def demo():
    from PIL import Image
    os.makedirs("demo_data", exist_ok=True)
    colors = {"red": (220, 30, 30), "green": (30, 200, 60), "blue": (40, 60, 230)}
    tones = {"low": 300, "high": 1200}
    noisy = lambda c, s: Image.fromarray(np.clip(np.array(colors[c]) + np.random.randint(-15, 15, (s, s, 3)), 0, 255).astype(np.uint8))
    for i in range(180):
        c, t = random.choice(list(colors)), random.choice(list(tones))
        kind = random.choice(["desc", "color", "tone", "draw"])
        if kind == "draw":                                   # text instruction -> picture
            Path(f"demo_data/{i:03d}.prompt.txt").write_text(f"draw a {c} square")
            noisy(c, 64).save(f"demo_data/{i:03d}.out.png")
            continue
        noisy(c, 64).save(f"demo_data/{i:03d}.png")
        x = (np.sin(2 * np.pi * tones[t] * np.arange(SR * 2) / SR) * 12000).astype(np.int16)
        with wave.open(f"demo_data/{i:03d}.wav", "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(x.tobytes())
        if kind == "desc":
            Path(f"demo_data/{i:03d}.txt").write_text(f"a {c} square with a {t} tone.")
        elif kind == "color":
            Path(f"demo_data/{i:03d}.prompt.txt").write_text("what color is it?")
            Path(f"demo_data/{i:03d}.txt").write_text(c)
        else:
            Path(f"demo_data/{i:03d}.prompt.txt").write_text("is the tone low or high?")
            Path(f"demo_data/{i:03d}.txt").write_text(t)
    print("Made demo_data/. Run these in order:")
    print("  python mm_scratch_v6.py check demo_data")
    print("  python mm_scratch_v6.py train-vq demo_data --steps 1500 --codes 64")
    print("  python mm_scratch_v6.py train demo_data --epochs 25 --size tiny")
    print('  python mm_scratch_v6.py generate --prompt "draw a blue square" --draw --out blue.png')
    print("  python mm_scratch_v6.py chat --image demo_data/000.png --audio demo_data/000.wav")


def selftest():
    tok = Tokenizer()
    tok.train("a red square with a low tone. a blue square with a high tone. " * 20, 300)
    assert tok.decode(tok.encode("a red square")) == "a red square"
    s = "h\u00e9llo  w\u00f6rld\n\n\u65e5\u672c\u8a9e text,  again: h\u00e9llo! "      # unicode + odd whitespace round-trip
    assert tok.decode(tok.encode(s)) == s and tok.encode("") == []
    assert build_prompt([("a", "b"), ("c", "d")], "e", 1) == "c\nd\ne" and build_prompt([("a", "b")], "e", 0) == "e"
    assert clip_prompt(list(range(PROMPT_MAX + 5)))[-1] == PROMPT_MAX + 4 and len(clip_prompt(list(range(500)))) == PROMPT_MAX
    assert resolve_precision() in ("fp32", "bf16", "fp16")
    assert mel_filterbank().shape == (NFFT // 2 + 1, N_MELS)
    prompt, test_codes = tok.encode("what is it?"), 64

    vq = VQVAE(test_codes).to(DEV)                           # image alphabet round-trip
    x = torch.randn(2, 3, IMG, IMG, device=DEV)
    out, commit, idx, _ = vq(x)
    assert out.shape == x.shape and idx.shape == (2, GRID, GRID)
    assert vq.decode_codes(idx).shape == x.shape
    print(f"VQ-VAE ok: {n_params(vq):.2f}M params, {N_CODES} codes per image")
    save_atomic({"model": vq.state_dict(), "codes": test_codes}, "_selftest.pt")        # safe-load round-trip
    assert tload("_selftest.pt")["codes"] == test_codes
    os.remove("_selftest.pt")

    for latents in (0, 16):
        configure("tiny", latents)
        model = MultiModalLM(tok.size + test_codes, test_codes).to(DEV)
        items = []
        for has, drawing in (([1, 1, 1], False), ([1, 0, 1], True), ([0, 0, 0], True)):
            raw = {"image": torch.randint(0, 255, (3, IMG, IMG), dtype=torch.uint8),
                   "video": torch.randint(0, 255, (FRAMES, 3, VID, VID), dtype=torch.uint8),
                   "audio": torch.randn(SR * AUD_SEC), "has": torch.tensor(has, dtype=torch.bool)}
            ans = tok.encode("a red square")
            if drawing:
                ans = ans + [IMG_TOK] + [tok.size + c for c in torch.randint(0, test_codes, (N_CODES,)).tolist()]
            items.append((finalize(raw, True, 0.5), prompt, ans))
        batch, ids, tgt = collate(items)
        batch = to_dev(batch)
        _, loss = model(batch, to_dev(ids), to_dev(tgt), ls=0.05, z=1e-4)
        loss.backward()
        _, loss_w = model(batch, to_dev(ids), to_dev(tgt), img_w=0.25)                       # weighted image loss
        assert torch.isfinite(loss_w) and loss_w.item() <= loss.item() * 1.5
        model.eval()
        b1 = {k: v[:1] for k, v in batch.items()}
        lp = len(prompt)

        text, _ = model.generate(b1, prompt, n=6, temp=0, rep=1.0, allow_img=False)[0]      # text path
        ok_text = True
        if text:
            seq = torch.tensor([[BOS] + prompt + [SEP] + text], device=DEV)
            ok_text = all(model(b1, seq)[0][0, lp + 1 + t].argmax().item() == g for t, g in enumerate(text))
        _, codes = model.generate(b1, prompt, temp=0, draw=True)[0]                          # drawing path
        seq = torch.tensor([[BOS] + prompt + [SEP] + [IMG_TOK] + [model.code_lo + c for c in codes]], device=DEV)
        lg = model(b1, seq)[0][0]
        ok_img = len(codes) == N_CODES
        for t in range(8):
            row = lg[lp + 2 + t].clone()
            row[: model.code_lo] = -INF
            ok_img &= row.argmax().item() == model.code_lo + codes[t]
        _, codes_g = model.generate(b1, prompt, temp=0.8, draw=True, cfg=2.0)[0]              # guided drawing path
        assert len(codes_g) == N_CODES and all(0 <= c < test_codes for c in codes_g)
        _, codes_g2 = model.generate(b1, prompt, temp=0, allow_img=True, cfg=2.0, n=3)[0]     # model may start drawing itself
        streamed = []
        t_s, _ = model.generate(b1, prompt, n=4, temp=0, rep=1.0, allow_img=False, on_token=streamed.append)[0]
        assert streamed == t_s
        print(f"latents={latents}: {n_params(model):.2f}M params on {DEV}, loss {loss.item():.2f}, "
              f"prefix tokens {model.encode(b1).shape[1]}, KV-cache consistent: text {ok_text}, drawing {ok_img}")
    codes_to_image_ok = codes_to_image(codes, vq).size == (IMG, IMG)
    print("codes -> picture ok:", codes_to_image_ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest"); sub.add_parser("demo")
    c = sub.add_parser("check")
    c.add_argument("folder")
    s = sub.add_parser("summary")
    s.add_argument("--size", choices=list(SIZES), default="small")
    s.add_argument("--latents", type=int, default=0)
    s.add_argument("--codes", type=int, default=512, help="image codes (0 = no image output)")
    s.add_argument("--vocab-size", dest="vocab_size", type=int, default=2000)
    v = sub.add_parser("train-vq")
    v.add_argument("folder")
    v.add_argument("--steps", type=int, default=3000)
    v.add_argument("--batch", type=int, default=32)
    v.add_argument("--lr", type=float, default=2e-4)
    v.add_argument("--codes", type=int, default=512, help="size of the image alphabet (use ~64 for tiny datasets)")
    v.add_argument("--max-images", dest="max_images", type=int, default=4000)
    t = sub.add_parser("train")
    t.add_argument("folder")
    t.add_argument("--size", choices=list(SIZES), default="small")
    t.add_argument("--latents", type=int, default=0, help="compress each modality to N tokens (0 = off, try 32)")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--wd", type=float, default=0.05, help="weight decay")
    t.add_argument("--ls", type=float, default=0.05, help="label smoothing")
    t.add_argument("--z", type=float, default=1e-4, help="z-loss weight")
    t.add_argument("--moddrop", type=float, default=0.15, help="chance of hiding one modality during training")
    t.add_argument("--vocab", type=int, default=2000)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--ema", type=float, default=0.999)
    t.add_argument("--patience", type=int, default=10, help="early stop after N epochs without improvement (0=off)")
    t.add_argument("--corpus", help="extra .txt file to mix in as text-only training")
    t.add_argument("--corpus-rows", dest="corpus_rows", type=int, default=2000)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--cache", action="store_true", help="keep decoded samples in RAM (fast, uses memory)")
    t.add_argument("--img-weight", dest="img_weight", type=float, default=0.25,
                   help="loss weight of each image-code token (256 per picture would otherwise drown the text)")
    t.add_argument("--preview-every", dest="preview_every", type=int, default=5,
                   help="print a sample prediction every N epochs (0 = off)")
    t.add_argument("--cond-drop", dest="cond_drop", type=float, default=0.1,
                   help="chance of hiding the prompt of a drawing sample (enables --cfg when drawing)")
    t.add_argument("--val", help="separate validation folder (default: hold out 10%% of the data)")
    t.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                   help="auto = bf16 on modern GPUs, fp16 + loss scaling on older GPUs, fp32 on CPU")
    t.add_argument("--no-aug", action="store_true")
    t.add_argument("--resume", action="store_true")
    t.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("folder")
    e.add_argument("--limit", type=int, default=500)
    e.add_argument("--show", type=int, default=5)
    sv = sub.add_parser("serve")
    sv.add_argument("--share", action="store_true", help="make a temporary public link")
    for name in ("generate", "chat"):
        g = sub.add_parser(name)
        g.add_argument("--image"); g.add_argument("--video"); g.add_argument("--audio")
        g.add_argument("--prompt", default="")
        g.add_argument("--tokens", type=int, default=100)
        g.add_argument("--temp", type=float, default=0.7, help="0 = greedy")
        g.add_argument("--top-k", dest="top_k", type=int, default=40)
        g.add_argument("--top-p", dest="top_p", type=float, default=0.9)
        g.add_argument("--min-p", dest="min_p", type=float, default=0.0)
        g.add_argument("--rep", type=float, default=1.1, help="repetition penalty")
        g.add_argument("--img-temp", dest="img_temp", type=float, default=None,
                       help="temperature for image codes (default: same as --temp)")
        g.add_argument("--cfg", type=float, default=1.0, help="drawing guidance scale (1 = off, try 2-3)")
        if name == "generate":
            g.add_argument("--draw", action="store_true", help="make the model draw an image")
            g.add_argument("--out", default="out.png", help="where to save a drawn image")
            g.add_argument("--count", type=int, default=1, help="how many answers/drawings to produce")
            g.add_argument("--seed", type=int, default=None, help="make sampling repeatable")
        else:
            g.add_argument("--memory", type=int, default=0, help="keep the last N question/answer pairs in the prompt")
    a = ap.parse_args()
    {"selftest": lambda: selftest(), "demo": lambda: demo(), "check": lambda: check(a), "summary": lambda: summary(a),
     "train-vq": lambda: train_vq(a), "train": lambda: train(a), "eval": lambda: evaluate_folder(a),
     "serve": lambda: serve(a), "generate": lambda: generate(a), "chat": lambda: chat(a)}[a.cmd]()
