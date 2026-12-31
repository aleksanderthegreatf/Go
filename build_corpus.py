"""Build the Digest training corpus: (article body -> summary) pairs.

Two sources:
  - Phys.org news: RSS feeds for links, article pages scraped with the
    site's stated bot policy (descriptive User-Agent), summary = headline +
    RSS description. Polite: 1 request/second, retries with backoff.
  - Wikipedia: random article extracts; summary = first paragraph (lede),
    article = the rest.

Resumable: fetched URLs are recorded in the output JSONL and skipped on
re-run. Budgets (seconds and per-source caps) bound each run.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import time
import urllib.parse
import urllib.request

BOT_UA = "DigestCorpusBuilder/0.1 (+https://github.com/aleksanderthegreatf/go)"
OUT = "data/corpus.jsonl"
PHYS_FEEDS = [
    "https://phys.org/rss-feed/",
    "https://phys.org/rss-feed/space-news/",
    "https://phys.org/rss-feed/technology-news/",
    "https://phys.org/rss-feed/physics-news/",
    "https://phys.org/rss-feed/biology-news/",
    "https://phys.org/rss-feed/chemistry-news/",
]
TAG_RE = re.compile(r"<[^>]+>")
BOILERPLATE = re.compile(
    r"science\s*x|phys\.org|newsletter|sign\s*up|subscribe|advertis|"
    r"choose them|email newsletter|medical|editors'|delete my account|"
    r"explore further|provided by|citation", re.IGNORECASE)


def _get(url, timeout=20, attempts=3):
    last = None
    for attempt in range(attempts):
        req = urllib.request.Request(url, headers={"User-Agent": BOT_UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", errors="replace")
        except Exception as e:
            last = e
            if attempt < attempts - 1:
                time.sleep(1 + attempt)
    raise last


def seen_urls(path):
    seen = set()
    if os.path.exists(path):
        op = gzip.open if path.endswith(".gz") else open
        with op(path, "rt", encoding="utf-8") as f:
            for line in f:
                m = re.search(r'"url": "([^"]+)"', line)
                if m:
                    seen.add(m.group(1))
    return seen


def append_pair(path, url, article, summary):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"url": url, "article": article,
                            "summary": summary}) + "\n")


def parse_rss(xml):
    items = []
    for item in re.findall(r"<item>(.*?)</item>", xml, re.S):
        title = re.search(r"<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>",
                          item, re.S)
        desc = re.search(r"<description>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</description>",
                         item, re.S)
        link = re.search(r"<link>(.*?)</link>", item)
        if not (title and link):
            continue
        url = link.group(1).strip()
        if not url.startswith("http"):
            continue
        items.append((url, title.group(1).strip(),
                      TAG_RE.sub("", desc.group(1)).strip() if desc else ""))
    return items


def parse_article(html):
    h1 = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S)
    paras = [TAG_RE.sub("", p).strip()
             for p in re.findall(r"<p[^>]*>(.*?)</p>", html, re.S)]
    body = [p for p in paras
            if len(p) > 80 and not BOILERPLATE.search(p)]
    body = [re.sub(r"\s+", " ", p) for p in body]
    title = re.sub(r"\s+", " ", TAG_RE.sub("", h1.group(1))).strip() if h1 else ""
    return title, body


def physorg_budget(path, seconds, cap, seen):
    t_end = time.time() + seconds
    added = 0
    urls = []
    for feed in PHYS_FEEDS:
        try:
            urls.extend(u for u, _, _ in parse_rss(_get(feed)))
        except Exception as e:
            print(f"feed failed ({feed}): {e}")
        time.sleep(1.0)
        if time.time() > t_end:
            break
    for url in dict.fromkeys(urls):
        if url in seen or added >= cap or time.time() > t_end:
            continue
        try:
            html = _get(url)
        except Exception as e:
            print(f"article failed ({url}): {e}")
            time.sleep(1.0)
            continue
        title, body = parse_article(html)
        if title and len(body) >= 3:
            append_pair(path, url, "\n".join(body)[:6000], title)
            seen.add(url)
            added += 1
        time.sleep(1.0)
    return added


def wiki_budget(path, seconds, cap, seen):
    t_end = time.time() + seconds
    added = 0
    api = ("https://en.wikipedia.org/w/api.php?action=query&format=json"
           "&generator=random&grnnamespace=0&grnlimit=20"
           "&prop=extracts&explaintext=1")
    while added < cap and time.time() < t_end:
        try:
            data = json.loads(_get(api))
        except Exception as e:
            print(f"wiki api failed: {e}")
            time.sleep(2)
            continue
        pages = data.get("query", {}).get("pages", {})
        for page in pages.values():
            text = page.get("extract", "")
            paras = [p.strip() for p in text.split("\n")
                     if p.strip() and not p.strip().startswith("==")]
            if len(paras) < 4 or len(paras[0]) < 120:
                continue
            url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(
                page.get("title", "").replace(" ", "_"))
            if url in seen:
                continue
            lede, body = paras[0], "\n".join(paras[1:])
            if len(body) < 400:
                continue
            append_pair(path, url, body[:6000], lede)
            seen.add(url)
            added += 1
            if added >= cap or time.time() > t_end:
                break
        time.sleep(1.0)
    return added


def main():
    p = argparse.ArgumentParser(description="build the Digest corpus")
    p.add_argument("--out", default="data/corpus.jsonl")
    p.add_argument("--phys-seconds", type=int, default=2400)
    p.add_argument("--phys-cap", type=int, default=2500)
    p.add_argument("--phys-total", type=int, default=15000)
    p.add_argument("--wiki-seconds", type=int, default=600)
    p.add_argument("--wiki-cap", type=int, default=2500)
    p.add_argument("--wiki-total", type=int, default=10000)
    args = p.parse_args()
    seen = seen_urls(args.out)
    n_phys = sum(1 for u in seen if "phys.org" in u)
    n_wiki = len(seen) - n_phys
    print(f"corpus has {n_phys} phys.org + {n_wiki} wiki pairs")
    a = b = 0
    if n_phys < args.phys_total:
        a = physorg_budget(args.out, args.phys_seconds,
                           min(args.phys_cap, args.phys_total - n_phys), seen)
    if n_wiki < args.wiki_total:
        b = wiki_budget(args.out, args.wiki_seconds,
                        min(args.wiki_cap, args.wiki_total - n_wiki), seen)
    print(f"added {a} phys.org + {b} wiki pairs")


if __name__ == "__main__":
    main()
