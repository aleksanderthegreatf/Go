import gzip
import json
import os
import random
import sys
import threading
import time
import urllib.request

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import digest
from digest import (BPETokenizer, ModelConfig, TinySumLM, generate,
                    load_checkpoint, load_pairs, make_batch, pack_pair,
                    save_checkpoint, train_chunk, val_loss)

SAMPLE = ("The satellite surveyed the Martian surface for signs of ancient water. "
          "Researchers published their findings in a journal. ") * 40


@pytest.fixture(scope="module")
def tok():
    t = BPETokenizer()
    t.train(SAMPLE * 3, n_merges=400)
    return t


@pytest.fixture(scope="module")
def model(tok):
    torch.manual_seed(0)
    return TinySumLM(ModelConfig(vocab_size=tok.vocab_size, d_model=64,
                                 n_layers=2, n_heads=4, d_ff=128, ctx=64))


# ---------- tokenizer ----------
def test_bpe_roundtrip(tok):
    text = "The satellite surveyed the Martian surface in 2026!"
    ids = tok.encode(text)
    assert all(0 <= i < tok.vocab_size for i in ids)
    assert tok.decode(ids) == text


def test_bpe_merges_reduce_length(tok):
    ids = tok.encode(SAMPLE)
    assert len(ids) < len(SAMPLE.encode("utf-8"))


def test_specials_exist(tok):
    assert 0 <= tok.sum_id < tok.vocab_size
    assert tok.sum_id != tok.pad_id


def test_hash_stable_and_sensitive(tok):
    h1 = tok.hash()
    t2 = BPETokenizer().from_state_dict(tok.state_dict())
    assert t2.hash() == h1
    t3 = BPETokenizer()
    t3.train("different corpus entirely with other words", n_merges=50)
    assert t3.hash() != h1


# ---------- model ----------
def test_forward_shapes_and_loss(model, tok):
    ids, labels = make_batch(tok, [("A cat sat on the mat." * 20, "Cats sat."),
                                   ("Dogs bark loudly at night." * 20, "Dogs bark.")],
                             2, 64, random.Random(0))
    logits, loss, _ = model(ids, labels)
    assert logits.shape[:2] == ids.shape
    assert loss is not None and torch.isfinite(loss)


def test_loss_only_on_summary(model, tok):
    art, summ = "The moon orbits Earth. " * 20, "The moon orbits Earth."
    ids_full, lab_full = pack_pair(tok, art, summ, 64)
    n_target = sum(1 for l in lab_full if l != -100)
    assert n_target == len(tok.encode(" " + summ)) + 1  # summary + stop <pad>
    assert lab_full[len(lab_full) - n_target] != -100


def test_backward_gives_grads(model, tok):
    ids, labels = make_batch(tok, [("Water boils at 100 degrees. " * 10, "Water boils.")],
                             1, 64, random.Random(1))
    _, loss, _ = model(ids, labels)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) == len(list(model.parameters()))
    assert all(torch.isfinite(g).all() for g in grads)
    model.zero_grad(set_to_none=True)


# ---------- KV cache ----------
def test_kv_cache_matches_full_forward(model, tok):
    model.eval()
    text = "Robotics teams demonstrated new grippers at the conference. " * 2
    ids = tok.encode(text)[:30]
    with torch.no_grad():
        x = torch.tensor([ids])
        logits, _, _ = model(x)
        prefill, tail = ids[:-1], ids[-1]
        _, _, cache = model(torch.tensor([prefill]))
        logits2, _, _ = model(torch.tensor([[tail]]), kv_cache=cache,
                              start_pos=len(prefill))
    assert torch.allclose(logits[0, -1], logits2[0, -1], atol=1e-4)


def test_generation_respects_budget(model, tok):
    t0 = time.time()
    out = generate(model, tok, "Astronomers discovered an exoplanet. " * 5,
                   max_new_tokens=64, budget_s=2.0)
    assert time.time() - t0 < 30
    assert isinstance(out, str)


# ---------- checkpoints ----------
def test_checkpoint_roundtrip_and_guard(model, tok, tmp_path):
    p = str(tmp_path / "ck.pt")
    save_checkpoint(p, model, tok, 123, 4.5)
    m2, t2, steps, vl = load_checkpoint(p)
    assert steps == 123 and vl == 4.5
    for a, b in zip(model.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)
    ckpt = torch.load(p, weights_only=False)
    ckpt["tokenizer_hash"] = "0" * 64
    torch.save(ckpt, p)
    with pytest.raises(RuntimeError, match="hash mismatch"):
        load_checkpoint(p)


# ---------- corpus builder ----------
FIX_RSS = """<rss><channel>
<item><title>Robots learn to fold laundry</title><link>https://phys.org/news/2026-01-robots.html</link>
<description><![CDATA[A new system teaches robot arms domestic tasks.]]></description></item>
<item><title>Skip this one</title><link>https://example.com/not-phys</link><description>x</description></item>
</channel></rss>"""

FIX_ART = """<html><h1>Robots learn to fold laundry</h1>
<p>Short.</p><p>Researchers unveiled a robotic arm that folds garments using vision and
delicate force control, working from a single demonstration of each task.</p>
<p>The team trained the controller on hundreds of hours of human video and says the
approach transfers to new fabrics without retraining the underlying model.</p>
<p>Sign up for our newsletter to hear more from Phys.org about this and other work
from Science X laboratories as it happens.</p></html>"""


def test_parse_rss():
    import build_corpus as bc
    items = bc.parse_rss(FIX_RSS)
    assert len(items) == 2
    url, title, desc = items[0]
    assert url == "https://phys.org/news/2026-01-robots.html"
    assert title == "Robots learn to fold laundry"
    assert "robot arms" in desc


def test_parse_article_strips_boilerplate():
    import build_corpus as bc
    title, body = bc.parse_article(FIX_ART)
    assert title == "Robots learn to fold laundry"
    assert len(body) == 2
    assert not any("newsletter" in p or "Science X" in p for p in body)


def test_corpus_dedupe_and_load(tmp_path):
    import build_corpus as bc
    p = str(tmp_path / "c.jsonl")
    bc.append_pair(p, "https://x/1", "body one", "sum one")
    bc.append_pair(p, "https://x/1", "body one again", "sum again")
    seen = bc.seen_urls(p)
    assert seen == {"https://x/1"}
    pairs = load_pairs(p)
    assert len(pairs) == 2  # both lines load; dedupe happens via seen_urls


# ---------- training smoke ----------
def test_train_chunk_smoke(tok, tmp_path):
    pairs_path = str(tmp_path / "c.jsonl")
    for i in range(250):
        art = f"Study number {i}: the rover drilled rock samples on Mars. " * 6
        summ = f"The rover drilled samples in study {i}."
        with open(pairs_path, "a") as f:
            f.write(json.dumps({"article": art, "summary": summ}) + "\n")
    ckpt = str(tmp_path / "smoke.pt")
    torch.manual_seed(0)
    train_chunk(ckpt, pairs_path, steps=12, batch_size=4, total_steps=100)
    model, t, steps, vl = load_checkpoint(ckpt)
    assert steps == 12
    out = generate(model, t, "The rover drilled rock samples on Mars. " * 4,
                   max_new_tokens=16, budget_s=30)
    assert isinstance(out, str)
    v = val_loss(model, t, [( "A rover on Mars. " * 20, "A rover.")], 64, "cpu")
    assert v > 0


def test_train_stops_exactly_at_total(tmp_path):
    pairs_path = str(tmp_path / "c.jsonl")
    for i in range(250):
        with open(pairs_path, "a") as f:
            f.write(json.dumps({"article": f"Study {i}: rover drills rocks. " * 6,
                                "summary": f"Rocker study {i}."}) + "\n")
    torch.manual_seed(0)
    ckpt = str(tmp_path / "clamp.pt")
    train_chunk(ckpt, pairs_path, steps=98, total_steps=100)
    _, _, steps, _ = load_checkpoint(ckpt)
    assert steps == 98
    train_chunk(ckpt, pairs_path, steps=4000, total_steps=100)
    _, _, steps, _ = load_checkpoint(ckpt)
    assert steps == 100, "must clamp to total, never overshoot"
    train_chunk(ckpt, pairs_path, steps=4000, total_steps=100)
    _, _, steps, _ = load_checkpoint(ckpt)
    assert steps == 100, "target reached: further runs are no-ops"


# ---------- phys.org search ----------
FIXDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def test_parse_search_real_page():
    import phys_search
    html = open(os.path.join(FIXDIR, "phys_search.html"), encoding="utf-8").read()
    results = phys_search.parse_search(html)
    assert len(results) >= 5
    assert all(r["url"].startswith("https://phys.org/news/") for r in results)
    assert all(len(r["title"]) >= 15 for r in results)
    assert any("superconductor" in r["title"] for r in results)


def test_ask_endpoint(model, tok, tmp_path):
    ckpt = str(tmp_path / "ask.pt")
    save_checkpoint(ckpt, model, tok, 1, 9.0)
    import serve
    serve.CKPT = ckpt
    serve.model, serve.tok = serve.load_model()
    assert serve.model is not None
    fake = [{"title": "Layered superconductor withstands extreme fields",
             "url": "https://phys.org/news/2026-12-x.html"}]
    serve.search_physorg = lambda q, n=3: fake
    from http.server import HTTPServer
    srv = HTTPServer(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/ask",
            data=json.dumps({"question": "superconductors"}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            body = json.load(r)
        assert body["results"] == fake
        assert isinstance(body["digest"], str)
        serve.search_physorg = lambda q, n=3: []
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/ask",
            data=json.dumps({"question": "nothing matches"}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req2, timeout=30) as r:
            body2 = json.load(r)
        assert body2["results"] == [] and "No phys.org" in body2["digest"]
    finally:
        srv.shutdown()


# ---------- serve ----------
def test_serve_endpoints(model, tok, tmp_path):
    ckpt = str(tmp_path / "serve.pt")
    save_checkpoint(ckpt, model, tok, 1, 9.0)
    import serve
    serve.CKPT = ckpt
    serve.model, serve.tok = serve.load_model()
    assert serve.model is not None
    from http.server import HTTPServer
    srv = HTTPServer(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10) as r:
            assert r.status == 200 and b"Digest" in r.read()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as r:
            assert r.status == 200 and r.read() == b"ok"
        req_ua = urllib.request.Request(f"http://127.0.0.1:{port}/")
        req_ua.add_header("User-Agent", "cron-job.org")
        with urllib.request.urlopen(req_ua, timeout=10) as r:
            assert r.read() == b"ok"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/summarize",
            data=json.dumps({"text": "Astronomers found water vapor on a distant planet. " * 8}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            body = json.load(r)
        assert "summary" in body
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/summarize",
            data=json.dumps({"text": "too short"}).encode(),
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req2, timeout=10)
            assert False, "expected 400"
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        srv.shutdown()
