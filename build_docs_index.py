#!/usr/bin/env python3
"""Build the docs embedding index from a JSON list of {"source": ..., "text": ...} objects.

Long texts are split into ~1200-character pieces (paragraph/sentence boundaries, 150 overlap)
and embedded in batches. Partial results are kept in docs_parts/, so an interrupted run resumes.

Example (only security manuals from a large documentation dump, no API references):
  python3 build_docs_index.py --src docs.json --keep 'secur|iam|cloudtrail|guardduty|waf|kms' --drop 'api'

Writes docs_vectors.npy (float16) + docs_meta.jsonl into RAG_DIR (default ./index).
"""
import argparse
import json
import os
import re
import time
import urllib.request

import numpy as np

DIR = os.environ.get("RAG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "index"))
EMBED_URL = os.environ.get("EMBED_URL", "http://127.0.0.1:11434/api/embed")
MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
SIZE, OVERLAP, BATCH = 1200, 150, 32


def split(text):
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) <= SIZE:
        return [text] if len(text) > 80 else []
    out, start = [], 0
    while start < len(text):
        end = min(start + SIZE, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > SIZE // 2:
                end = start + cut + 1
        piece = text[start:end].strip()
        if len(piece) > 80:
            out.append(piece)
        if end >= len(text):
            break
        start = max(end - OVERLAP, start + 1)
    return out


def embed(texts):
    body = json.dumps({"model": MODEL, "input": texts}).encode()
    req = urllib.request.Request(EMBED_URL, data=body, headers={"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)["embeddings"]
        except Exception as e:
            print(f"  embedding error ({e}), retry {attempt + 1}/5", flush=True)
            time.sleep(10 * (attempt + 1))
    raise SystemExit("embedding failed permanently")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--keep", default="", help="regex on source name; only matching sources are kept")
    ap.add_argument("--drop", default="", help="regex on source name; matching sources are dropped")
    ap.add_argument("--dry", action="store_true", help="only count pieces")
    args = ap.parse_args()
    keep = re.compile(args.keep, re.I) if args.keep else None
    drop = re.compile(args.drop, re.I) if args.drop else None

    pieces = []
    for e in json.load(open(args.src, encoding="utf-8")):
        src = e.get("source", "")
        if (keep and not keep.search(src)) or (drop and drop.search(src)):
            continue
        for p in split(e["text"]):
            pieces.append({"source": src, "text": p})
    print(f"{len(pieces)} pieces from {len({p['source'] for p in pieces})} sources", flush=True)
    if args.dry:
        return

    parts = os.path.join(DIR, "docs_parts")
    os.makedirs(parts, exist_ok=True)
    n_batches = (len(pieces) + BATCH - 1) // BATCH
    t0, done_new = time.time(), 0
    for b in range(n_batches):
        part = os.path.join(parts, f"{b:06d}.npy")
        if os.path.exists(part):
            continue
        batch = pieces[b * BATCH:(b + 1) * BATCH]
        np.save(part, np.array(embed([p["text"][:6000] for p in batch]), dtype=np.float16))
        done_new += len(batch)
        if b % 25 == 0:
            rate = done_new / max(time.time() - t0, 1)
            print(f"{(b + 1) * BATCH}/{len(pieces)}  {rate:.1f}/s  ETA {(len(pieces) - (b + 1) * BATCH) / max(rate, 0.01) / 60:.1f} min", flush=True)
    vecs = np.concatenate([np.load(os.path.join(parts, f"{b:06d}.npy")) for b in range(n_batches)])
    np.save(os.path.join(DIR, "docs_vectors.npy"), vecs)
    with open(os.path.join(DIR, "docs_meta.jsonl"), "w", encoding="utf-8") as f:
        for p in pieces:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"done: {vecs.shape} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
