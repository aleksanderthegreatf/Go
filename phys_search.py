"""Search phys.org: site search first (bot-policy UA), Google News RSS fallback.

Used by serve.py's /ask endpoint so questions can pull fresh phys.org news.
"""
import re
import urllib.parse
import urllib.request

BOT_UA = "DigestCorpusBuilder/0.1 (+https://github.com/aleksanderthegreatf/go)"
SEARCH_URL = "https://phys.org/search/?search="
NEWS_RSS = "https://news.google.com/rss/search?q=site:phys.org+"
TAG_RE = re.compile(r"<[^>]+>")
RESULT_RE = re.compile(
    r'<a href="(https://phys\.org/news/[^"]+\.html)"[^>]*>.*?<h4[^>]*>\s*(.*?)\s*</h4>',
    re.S)


def _get(url, timeout=15, attempts=2):
    last = None
    for attempt in range(attempts):
        req = urllib.request.Request(url, headers={"User-Agent": BOT_UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", errors="replace")
        except Exception as e:
            last = e
    raise last


def parse_search(html):
    out, seen = [], set()
    for url, title in RESULT_RE.findall(html):
        title = re.sub(r"\s+", " ", TAG_RE.sub("", title)).strip()
        if url in seen or len(title) < 15:
            continue
        seen.add(url)
        out.append({"title": title, "url": url})
    return out


def parse_rss_titles(xml):
    out = []
    for item in re.findall(r"<item>(.*?)</item>", xml, re.S):
        m = re.search(r"<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>", item, re.S)
        if m:
            out.append({"title": re.sub(r"\s+", " ", m.group(1)).strip(),
                        "url": "https://phys.org/"})
    return out


def search_physorg(query, n=3):
    """Returns up to n phys.org results: [{title, url}]. Empty list if none."""
    results = []
    try:
        results = parse_search(
            _get(SEARCH_URL + urllib.parse.quote(query)))
    except Exception:
        pass
    if not results:
        try:
            results = [r for r in parse_rss_titles(
                _get(NEWS_RSS + urllib.parse.quote(query))) if len(r["title"]) > 25]
        except Exception:
            pass
    return results[:n]
