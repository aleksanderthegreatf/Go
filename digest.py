"""Digest: 5M-param prefix-LM news summarizer, trained from scratch.

Architecture: decoder-only transformer with RoPE, tied embeddings and a
byte-level BPE tokenizer. Training pairs are (article -> summary); the loss
is computed only on summary tokens. Checkpoints carry a tokenizer hash so a
silent vocab drift can never resume training.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

PRETOK = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")

SUM_TOKEN = "<sum>"
PAD_TOKEN = "<pad>"


# -----------------------------
# 1. Byte-level BPE tokenizer
# -----------------------------
class BPETokenizer:
    def __init__(self, merges=None, n_merges=0):
        self.merges = [tuple(m) for m in (merges or [])]
        self.n_merges = n_merges or len(self.merges)
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.sum_id = 256 + self.n_merges
        self.pad_id = 257 + self.n_merges
        self.vocab_size = 258 + self.n_merges

    def train(self, text, n_merges=8000):
        freqs = {}
        for w in PRETOK.findall(text[:4_000_000]):
            b = tuple(w.encode("utf-8"))
            freqs[b] = freqs.get(b, 0) + 1
        words = [(list(k), v) for k, v in freqs.items()]
        pair_index = {}
        pair_counts = {}
        for wi, (sym, f) in enumerate(words):
            for a, b in zip(sym, sym[1:]):
                pair_counts[(a, b)] = pair_counts.get((a, b), 0) + f
                pair_index.setdefault((a, b), set()).add(wi)
        self.merges = []
        for _ in range(n_merges):
            if not pair_counts:
                break
            best = max(pair_counts.items(), key=lambda kv: kv[1])[0]
            self.merges.append(best)
            new_sym = 256 + len(self.merges) - 1
            touched = pair_index.pop(best, set())
            for wi in touched:
                sym, f = words[wi]
                for a, b in zip(sym, sym[1:]):
                    key = (a, b)
                    if key in pair_counts:
                        pair_counts[key] -= f
                        if pair_counts[key] <= 0:
                            pair_counts.pop(key, None)
                out, i = [], 0
                while i < len(sym):
                    if i < len(sym) - 1 and sym[i] == best[0] and sym[i + 1] == best[1]:
                        out.append(new_sym)
                        i += 2
                    else:
                        out.append(sym[i])
                        i += 1
                words[wi] = (out, f)
                for a, b in zip(out, out[1:]):
                    if (a, b) != best:
                        pair_counts[(a, b)] = pair_counts.get((a, b), 0) + f
                        pair_index.setdefault((a, b), set()).add(wi)
            for wi in touched:
                sym, f = words[wi]
                for a, b in zip(sym, sym[1:]):
                    if (a, b) != best:
                        pair_index.setdefault((a, b), set()).discard(wi)
        self.n_merges = len(self.merges)
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.sum_id = 256 + self.n_merges
        self.pad_id = 257 + self.n_merges
        self.vocab_size = 258 + self.n_merges
        return self

    def _encode_word(self, b):
        sym = list(b)
        while len(sym) > 1:
            best, best_rank = None, None
            for a, bb in zip(sym, sym[1:]):
                r = self.ranks.get((a, bb))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = (a, bb), r
            if best is None:
                break
            out, i = [], 0
            while i < len(sym):
                if i < len(sym) - 1 and (sym[i], sym[i + 1]) == best:
                    out.append(256 + self.ranks[best])
                    i += 2
                else:
                    out.append(sym[i])
                    i += 1
            sym = out
        return sym

    def encode(self, text):
        ids = []
        for w in PRETOK.findall(text):
            ids.extend(self._encode_word(w.encode("utf-8")))
        return ids

    def decode(self, ids):
        parts = []
        for i in ids:
            if i < 256:
                parts.append(bytes([i]))
            elif i < 256 + self.n_merges:
                a, b = self.merges[i - 256]
                parts.append(self._expand(a) + self._expand(b))
        return b"".join(parts).decode("utf-8", errors="replace")

    def _expand(self, i):
        if i < 256:
            return bytes([i])
        a, b = self.merges[i - 256]
        return self._expand(a) + self._expand(b)

    def state_dict(self):
        return {"merges": [list(m) for m in self.merges]}

    def from_state_dict(self, state):
        return BPETokenizer(merges=[tuple(m) for m in state["merges"]])

    def hash(self):
        return hashlib.sha256(
            json.dumps(self.state_dict(), sort_keys=True).encode()).hexdigest()

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": [list(m) for m in self.merges]}, f)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls(merges=[tuple(m) for m in json.load(f)["merges"]])


# -----------------------------
# 2. Model: RoPE prefix-LM
# -----------------------------
class ModelConfig:
    def __init__(self, vocab_size, d_model=224, n_layers=6, n_heads=8,
                 d_ff=896, ctx=512, rope_theta=10000.0):
        self.__dict__.update(locals())
        del self.__dict__["self"]


def _rope_cache(seq, head_dim, theta, device, offset=0):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(offset, offset + seq, device=device).float()
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()


def _apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, kv_cache=None, start_pos=0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        cos, sin = _rope_cache(T, self.head_dim, 10000.0, x.device, offset=start_pos)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if kv_cache is not None:
            pk, pv = kv_cache
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        new_cache = (k, v) if kv_cache is not None or not self.training else None
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        S = k.shape[2]
        if T > 1:
            mask = torch.triu(torch.ones(T, S, device=x.device, dtype=torch.bool), 1 + S - T)
            att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), new_cache


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff), nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model))

    def forward(self, x, kv_cache=None, start_pos=0):
        a, new_cache = self.attn(self.ln1(x), kv_cache, start_pos)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, new_cache


class TinySumLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None, kv_cache=None, start_pos=0):
        x = self.wte(idx)
        caches = []
        for i, block in enumerate(self.blocks):
            cache_i = kv_cache[i] if kv_cache is not None else None
            x, c = block(x, cache_i, start_pos)
            if c is not None:
                caches.append(c)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]),
                                   targets.view(-1), ignore_index=-100)
        return logits, loss, (caches if caches else None)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


# -----------------------------
# 3. Data packing
# -----------------------------
def pack_pair(tok, article, summary, ctx):
    """Returns (ids, labels): loss only on summary tokens + the stop <pad>."""
    art = tok.encode(article)
    summ = tok.encode(" " + summary.strip())
    budget = ctx - 2 - min(len(summ), 64)
    art = art[-max(budget, 16):]
    summ = summ[:64]
    ids = art + [tok.sum_id] + summ + [tok.pad_id]
    labels = [-100] * (len(art) + 1) + summ + [tok.pad_id]
    return ids[:ctx], labels[:ctx]


def load_pairs(path):
    op = gzip.open if path.endswith(".gz") else open
    pairs = []
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("article") and d.get("summary"):
                pairs.append((d["article"], d["summary"]))
    return pairs


def make_batch(tok, pairs, batch_size, ctx, rng):
    batch_size = min(batch_size, len(pairs))
    idxs = rng.sample(range(len(pairs)), batch_size)
    rows = [pack_pair(tok, pairs[i][0], pairs[i][1], ctx) for i in idxs]
    L = max(len(r[0]) for r in rows)
    pad = tok.pad_id
    ids = torch.tensor([r[0] + [pad] * (L - len(r[0])) for r in rows], dtype=torch.long)
    labels = torch.tensor([r[1] + [-100] * (L - len(r[1])) for r in rows], dtype=torch.long)
    return ids, labels


# -----------------------------
# 4. Checkpointing + training
# -----------------------------
def save_checkpoint(path, model, tok, steps_done, val_loss=None):
    tmp = path + ".tmp"
    torch.save({
        "cfg": model.cfg.__dict__,
        "tokenizer": tok.state_dict(),
        "tokenizer_hash": tok.hash(),
        "model_state": model.state_dict(),
        "steps_done": steps_done,
        "val_loss": val_loss,
    }, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    tok = BPETokenizer().from_state_dict(ckpt["tokenizer"])
    if ckpt.get("tokenizer_hash") != tok.hash():
        raise RuntimeError(
            "tokenizer hash mismatch - refusing to resume with a drifted vocab")
    cfg = ModelConfig(**ckpt["cfg"])
    model = TinySumLM(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tok, ckpt.get("steps_done", 0), ckpt.get("val_loss")


def lr_at(step, base_lr, total_steps, warmup=500):
    if step < warmup:
        return base_lr * step / max(warmup, 1)
    p = (step - warmup) / max(total_steps - warmup, 1)
    return base_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def val_loss(model, tok, val_pairs, ctx, device, n_batches=8, batch=8, seed=1):
    rng = random.Random(seed)
    model.eval()
    losses = []
    for _ in range(n_batches):
        ids, labels = make_batch(tok, val_pairs, batch, ctx, rng)
        _, loss, _ = model(ids.to(device), labels.to(device))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def train_chunk(ckpt_path, corpus_path, steps, batch_size=16, lr=3e-4,
                total_steps=100000, device="cpu", seed=0):
    torch.manual_seed(seed)
    if os.path.exists(ckpt_path):
        _, _, start, prev_val = load_checkpoint(ckpt_path, device)
        if start >= total_steps:
            print(f"TRAINING COMPLETE: {start}/{total_steps} steps - nothing to do")
            return
    pairs = load_pairs(corpus_path)
    if len(pairs) < 200:
        print(f"corpus too small ({len(pairs)} pairs) - skipping chunk")
        return
    val_pairs = [p for i, p in enumerate(pairs) if i % 50 == 0]
    train_pairs = [p for i, p in enumerate(pairs) if i % 50 != 0]
    if os.path.exists(ckpt_path):
        model, tok = load_checkpoint(ckpt_path, device)[:2]
        print(f"resumed at step {start} (prev val loss {prev_val})")
    else:
        tok = BPETokenizer()
        sample = "\n\n".join(a[:2000] for a, _ in train_pairs[:2000])
        print("training BPE tokenizer on corpus sample...")
        tok.train(sample, n_merges=8000)
        cfg = ModelConfig(vocab_size=tok.vocab_size)
        model = TinySumLM(cfg).to(device)
        start = 0
        print(f"fresh model: {model.num_params()/1e6:.2f}M params, vocab {tok.vocab_size}")
    steps = min(steps, total_steps - start)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed + start)
    t0 = time.time()
    for i in range(steps):
        step = start + i + 1
        for g in opt.param_groups:
            g["lr"] = lr_at(step, lr, total_steps)
        ids, labels = make_batch(tok, train_pairs, batch_size, model.cfg.ctx, rng)
        _, loss, _ = model(ids.to(device), labels.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0 or i == 0:
            print(f"step {step}/{total_steps} | loss {loss.item():.4f} | "
                  f"{(time.time()-t0)/max(i+1,1):.2f}s/step", flush=True)
        if step % 2000 == 0:
            v = val_loss(model, tok, val_pairs, model.cfg.ctx, device)
            print(f"step {step} | val loss {v:.4f}", flush=True)
            save_checkpoint(ckpt_path, model, tok, step, v)
    v = val_loss(model, tok, val_pairs, model.cfg.ctx, device)
    save_checkpoint(ckpt_path, model, tok, start + steps, v)
    print(f"saved checkpoint at step {start + steps} | val loss {v:.4f}")


# -----------------------------
# 5. Generation (KV-cached)
# -----------------------------
@torch.no_grad()
def generate(model, tok, article, max_new_tokens=64, budget_s=10.0,
             greedy=True, temperature=0.0):
    ctx = model.cfg.ctx
    ids = tok.encode(article)[-max(ctx - 1 - max_new_tokens, 16):] + [tok.sum_id]
    deadline = time.time() + budget_s
    model.eval()
    x = torch.tensor([ids], dtype=torch.long)
    logits, _, cache = model(x)
    out = []
    for i in range(max_new_tokens):
        if time.time() > deadline and out:
            break
        nxt = int(logits[0, -1].argmax()) if greedy else (
            lambda p: int(torch.multinomial(p, 1)))(
            F.softmax(logits[0, -1] / max(temperature, 1e-6), dim=-1))
        if nxt == tok.pad_id:
            break
        out.append(nxt)
        logits, _, new_cache = model(torch.tensor([[nxt]]), kv_cache=cache,
                                     start_pos=len(ids) + i)
        cache = new_cache
    return tok.decode(out).strip()


# -----------------------------
# 6. CLI
# -----------------------------
def main():
    p = argparse.ArgumentParser(description="Digest: science-news summarizer")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--ckpt", default="checkpoints/go_v1.pt")
    t.add_argument("--corpus", default="data/corpus.jsonl.gz")
    t.add_argument("--steps", type=int, default=4000)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--total-steps", type=int, default=100000)
    c = sub.add_parser("chat")
    c.add_argument("--ckpt", default="checkpoints/go_v1.pt")
    c.add_argument("article", nargs="*")
    a = sub.add_parser("accuracy")
    a.add_argument("--ckpt", default="checkpoints/go_v1.pt")
    a.add_argument("--corpus", default="data/corpus.jsonl.gz")
    args = p.parse_args()
    if args.cmd == "train":
        train_chunk(args.ckpt, args.corpus, args.steps, args.batch_size,
                    args.lr, args.total_steps)
    elif args.cmd == "chat":
        model, tok, _, _ = load_checkpoint(args.ckpt)
        article = " ".join(args.article) or sys.stdin.read()
        print(generate(model, tok, article))
    elif args.cmd == "accuracy":
        model, tok, _, _ = load_checkpoint(args.ckpt)
        pairs = load_pairs(args.corpus)
        val = [q for i, q in enumerate(pairs) if i % 50 == 0][:64]
        print(f"val loss: {val_loss(model, tok, val, model.cfg.ctx):.4f}")


if __name__ == "__main__":
    main()
