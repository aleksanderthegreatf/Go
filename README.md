# Digest

A 5.4M-parameter news summarizer trained from scratch: paste a science
article, get a one-line summary. Prefix-LM transformer (RoPE, tied
embeddings, byte-level BPE), PyTorch.

- **Model**: d_model 224, 6 layers, 8 heads, FFN 896, vocab 8,258, ctx 512
- **Corpus**: (article → summary) pairs — Phys.org news (scraped under the
  site's stated bot policy, 1 req/s) and Wikipedia ledes
- **Training**: GitHub Actions daily at 10:00 Sydney (23:00 UTC on AEDT;
  00:00 UTC on AEST after April), 4,000 steps per chunk, 100,000 total;
  loss only on summary tokens; checkpoints attach to the `training` release
- **Serving**: `serve.py` — GET / (paste page), POST /summarize, and
  POST /ask which searches phys.org and digests the headlines; KV-cached
  generation hard-bounded by a wall-clock budget for Render's free tier

## Usage

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 build_corpus.py                     # grow the corpus (resumable)
python3 digest.py train --steps 4000        # one training chunk
python3 digest.py chat "article text..."    # CLI summary
python3 serve.py                            # web server on :8080
```

## Guarantees baked in

- Checkpoints carry a tokenizer hash; a drifted vocab refuses to resume
- Checkpoint writes are atomic (`.tmp` + `os.replace`)
- Generation stops on `<pad>` and never exceeds its wall-clock budget
- Serving knobs are env vars: `MAX_SUMMARY_TOKENS`,
  `REPLY_BUDGET_S`, `PORT`, `CKPT`, `DIGEST_REPO`

## Tests

```bash
python3 -m pytest tests/ -q
```
