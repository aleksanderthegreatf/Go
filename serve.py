"""Digest web server: GET / (paste-an-article page), POST /summarize.

On boot it downloads the latest checkpoint from the repo's `training`
release if no local one exists. Generation is KV-cached and hard-bounded
by a wall-clock budget so replies always return well inside Render's
proxy timeout.
"""
import gc
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

from digest import BPETokenizer, TinySumLM, ModelConfig, generate, load_checkpoint
from phys_search import search_physorg

REPO = os.environ.get("DIGEST_REPO", "aleksanderthegreatf/go")
CKPT = os.environ.get("CKPT", "checkpoints/go_v1.pt")
MAX_SUMMARY_TOKENS = int(os.environ.get("MAX_SUMMARY_TOKENS", "64"))
REPLY_BUDGET_S = float(os.environ.get("REPLY_BUDGET_S", "8"))
MAX_BODY_BYTES = 1_048_576
PING_UA = re.compile(r"cron|uptime|monitor|ping|health", re.IGNORECASE)

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>Digest - science news summarizer</title>
<style>body{font-family:Georgia,serif;max-width:720px;margin:2rem auto;padding:0 1rem;
background:#faf9f6;color:#222}textarea{width:100%;height:200px;font-size:15px}
button{padding:.5rem 1.2rem;font-size:16px;margin-top:.5rem}
#out{white-space:pre-wrap;border-left:3px solid #468;padding:0.5rem 1rem;margin-top:1rem}</style>
</head><body><h1>Digest</h1>
<p>Paste a science article. The 5M-parameter model returns a one-line summary.</p>
<textarea id="t" placeholder="Paste article text here..."></textarea><br>
<button onclick="go()">Summarize</button><div id="out"></div>
<h2>Ask about phys.org news</h2>
<input id="q" placeholder="e.g. quantum computing" style="width:100%;font-size:15px;padding:.4rem">
<button onclick="ask()">Search phys.org</button><div id="aout"></div>
<script>async function go(){const r=await fetch("/summarize",{method:"POST",
headers:{"Content-Type":"application/json"},body:JSON.stringify({text:document.getElementById("t").value})});
const j=await r.json();document.getElementById("out").textContent=j.summary||j.error||"(no output)";}
async function ask(){document.getElementById("aout").textContent="searching phys.org...";
const r=await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({question:document.getElementById("q").value})});
const j=await r.json();
document.getElementById("aout").textContent=(j.results||[]).map(x=>x.title).join("\\n")+
(j.digest?"\\n\\nDigest: "+j.digest:"")||(j.error||"no results");}</script>
</body></html>"""


def download_checkpoint():
    os.makedirs(os.path.dirname(CKPT) or ".", exist_ok=True)
    try:
        urllib.request.urlretrieve(
            f"https://github.com/{REPO}/releases/download/training/go_v1.pt",
            CKPT + ".tmp")
        os.replace(CKPT + ".tmp", CKPT)
        return True
    except Exception as exc:
        print("checkpoint download failed:", exc)
        return False


def load_model():
    if not os.path.exists(CKPT) and not download_checkpoint():
        return None, None
    try:
        model, tok, steps, _ = load_checkpoint(CKPT)
        gc.collect()
        print(f"loaded checkpoint from {CKPT} (step {steps})")
        return model, tok
    except Exception as exc:
        print("checkpoint load failed:", exc)
        return None, None


model, tok = load_model()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, bytes):
            payload = body
        elif isinstance(body, str):
            payload = body.encode()
        else:
            payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/health" or PING_UA.search(self.headers.get("User-Agent", "")):
            return self._send(200, "ok", ctype="text/plain")
        if self.path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/ask":
            return self.do_ask()
        if self.path != "/summarize":
            return self._send(404, {"error": "not found"})
        if model is None:
            return self._send(503, {"error": "model is still training - check back soon"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_BODY_BYTES:
                return self._send(413, {"error": "article too long"})
            text = str(json.loads(self.rfile.read(length)).get("text", "")).strip()
            if len(text) < 120:
                return self._send(400, {"error": "paste at least a paragraph (120+ chars)"})
            summary = generate(model, tok, text[:20000],
                               max_new_tokens=MAX_SUMMARY_TOKENS,
                               budget_s=REPLY_BUDGET_S)
            self._send(200, {"summary": summary or "(model returned no summary)"})
        except Exception as exc:
            self._send(500, {"error": str(exc)})

    def do_ask(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_BODY_BYTES:
                return self._send(413, {"error": "question too long"})
            question = str(json.loads(self.rfile.read(length)).get("question", "")).strip()
            if not question:
                return self._send(400, {"error": "empty question"})
            results = search_physorg(question[:200])
            if not results:
                return self._send(200, {"query": question, "results": [],
                                        "digest": "No phys.org results found."})
            corpus = "Latest phys.org headlines about " + question + ": " + \
                " ".join(r["title"] + "." for r in results)
            digest_text = ""
            if model is not None:
                digest_text = generate(model, tok, corpus,
                                       max_new_tokens=MAX_SUMMARY_TOKENS,
                                       budget_s=REPLY_BUDGET_S)
            self._send(200, {"query": question, "results": results,
                             "digest": digest_text})
        except Exception as exc:
            self._send(500, {"error": str(exc)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    print(f"digest serving on :{port}")
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()
