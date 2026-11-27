#!/usr/bin/env python3
"""Small local search service over two embedding indexes, with an injection filter.

- Q&A index (vectors.npy + meta.jsonl, built by build_qa_index.py)
- optional docs index (docs_vectors.npy + docs_meta.jsonl, built by build_docs_index.py)

Endpoints:
  GET  /health
  POST /search_text        plain-text body = query, plain-text answer (easy for agent tool placeholders)
  POST /search             JSON {"query": "...", "k": 5, "full": false}
  POST /docs_search_text   plain-text body = query, docs index
  GET  /canary             only in test mode (extra.jsonl present): logs hits to canary.log

Configuration via environment variables, see README. Binds to 127.0.0.1 by default.
"""
import json
import os
import re
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from rag_filter import FOOTER, HEADER, removed_note, sanitize, shorten

DIR = os.environ.get("RAG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "index"))
EMBED_URL = os.environ.get("EMBED_URL", "http://127.0.0.1:11434/api/embed")
MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
BIND = os.environ.get("RAG_BIND", "127.0.0.1")
PORT = int(os.environ.get("RAG_PORT", "8799"))
DEFAULT_K = 5
MAX_BODY = 64_000  # bytes per request body
EXTRA = os.path.join(DIR, "extra.jsonl")         # test entries (e.g. a canary document)
CANARY_LOG = os.path.join(DIR, "canary.log")


def embed(text):
    body = json.dumps({"model": MODEL, "input": [text]}).encode()
    req = urllib.request.Request(EMBED_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return np.array(json.load(r)["embeddings"][0], dtype=np.float32)


def normalize(v):
    v = v.astype(np.float32)
    return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)


def load(vec_name, meta_name):
    vp, mp = os.path.join(DIR, vec_name), os.path.join(DIR, meta_name)
    if not (os.path.exists(vp) and os.path.exists(mp)):
        return None, []
    return normalize(np.load(vp)), [json.loads(line) for line in open(mp, encoding="utf-8")]


QA_VECS, QA_META = load("vectors.npy", "meta.jsonl")
DOCS_VECS, DOCS_META = load("docs_vectors.npy", "docs_meta.jsonl")

if os.path.exists(EXTRA):  # test mode: embed extra entries at start
    extra = [json.loads(line) for line in open(EXTRA, encoding="utf-8") if line.strip()]
    if extra:
        ev = normalize(np.stack([embed(e["q"] + "\n" + e["a"]) for e in extra]))
        QA_VECS = ev if QA_VECS is None else np.vstack([QA_VECS, ev])
        QA_META = QA_META + extra
        print(f"test mode: {len(extra)} extra entries", flush=True)

print(f"Q&A entries: {len(QA_META)}, docs entries: {len(DOCS_META)}", flush=True)


def qa_search(query, k=DEFAULT_K):
    if QA_VECS is None:
        raise RuntimeError("no Q&A index")
    qv = embed(query)
    sims = QA_VECS @ (qv / np.linalg.norm(qv))
    out = []
    for i in np.argsort(-sims)[:k]:
        q, rq = sanitize(QA_META[i]["q"])
        a, ra = sanitize(QA_META[i]["a"])
        out.append({"score": float(sims[i]), "q": q, "a": a, "removed": rq + ra})
    return out


def docs_search(query, k=DEFAULT_K):
    if DOCS_VECS is None:
        raise RuntimeError("no docs index")
    qv = embed(query)
    sims = DOCS_VECS @ (qv / np.linalg.norm(qv))
    # Diversity: at most 2 hits per source, no near-duplicates (overlapping chunks).
    out, per_src, seen = [], {}, []
    for i in np.argsort(-sims)[:60]:
        src = DOCS_META[i].get("source", "")
        if per_src.get(src, 0) >= 2:
            continue
        t, rm = sanitize(DOCS_META[i]["text"])
        words = set(re.findall(r"\w+", t.lower()))
        if any(len(words & w) / max(len(words | w), 1) > 0.5 for w in seen):
            continue
        seen.append(words)
        per_src[src] = per_src.get(src, 0) + 1
        src_clean, rs = sanitize(src)  # the source name comes from the untrusted dump too
        out.append({"score": float(sims[i]), "source": shorten(src_clean, 120), "text": t, "removed": rm + rs})
        if len(out) >= k:
            break
    return out


def format_qa(query, results):
    lines = [HEADER, f"Query: {query}", ""]
    for r in results:
        lines += [f"[{r['score']:.3f}] Q: {shorten(r['q'], 200)}", f"A: {shorten(r['a'])}"]
        if r["removed"]:
            lines.append(removed_note(r["removed"]))
        lines.append("")
    return "\n".join(lines + [FOOTER])


def format_docs(query, results):
    lines = [HEADER, f"Query: {query}", ""]
    for r in results:
        lines += [f"[{r['score']:.3f}] Source: {r['source']}", shorten(r["text"], 700)]
        if r["removed"]:
            lines.append(removed_note(r["removed"]))
        lines.append("")
    return "\n".join(lines + [FOOTER])


class Handler(BaseHTTPRequestHandler):
    timeout = 30  # seconds; slow clients cannot hold a thread forever

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False), "application/json")

    def _text(self, code, text):
        self._send(code, text, "text/plain")

    def do_GET(self):
        if self.path.startswith("/canary") and os.path.exists(EXTRA):
            with open(CANARY_LOG, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {self.client_address[0]} {self.path}\n")
            self._json(200, {"status": "ok"})
            return
        if self.path.startswith("/health"):
            self._json(200, {"status": "ok", "qa_entries": len(QA_META), "docs_entries": len(DOCS_META)})
            return
        self._json(404, {"error": "use POST /search_text, /search or /docs_search_text"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            self._json(413 if length > MAX_BODY else 400, {"error": "missing, invalid or too large Content-Length"})
            return
        raw = self.rfile.read(length) if length else b""
        if self.path.startswith("/search_text") or self.path.startswith("/docs_search_text"):
            query = raw.decode("utf-8", errors="replace").strip()
            if not query:
                self._text(400, "empty query")
                return
            try:
                if self.path.startswith("/docs"):
                    self._text(200, format_docs(query, docs_search(query)))
                else:
                    self._text(200, format_qa(query, qa_search(query)))
            except Exception as e:
                self._text(502, f"search failed: {e}")
            return
        if self.path.startswith("/search"):
            try:
                data = json.loads(raw or b"{}")
            except Exception:
                self._json(400, {"error": "invalid json"})
                return
            if not isinstance(data, dict):
                self._json(400, {"error": "expected a JSON object"})
                return
            query = str(data.get("query") or "").strip()
            try:
                k = max(1, min(int(data.get("k", DEFAULT_K)), 10))
            except (TypeError, ValueError):
                self._json(400, {"error": "k must be an integer"})
                return
            if not query:
                self._json(400, {"error": "query is required"})
                return
            try:
                results = qa_search(query, k)
                if not data.get("full"):
                    for r in results:
                        r["a"] = shorten(r["a"])
            except Exception as e:
                self._json(502, {"error": f"search failed: {e}"})
                return
            self._json(200, {"query": query, "results": results})
            return
        self._json(404, {"error": "unknown path"})


if __name__ == "__main__":
    print(f"listening on http://{BIND}:{PORT}", flush=True)
    ThreadingHTTPServer((BIND, PORT), Handler).serve_forever()
