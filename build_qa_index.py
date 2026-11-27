#!/usr/bin/env python3
"""Build the Q&A embedding index from a JSONL file (one object per line).

Example:
  python3 build_qa_index.py --src qa.jsonl --q-field user --a-field assistant

Writes vectors.npy + meta.jsonl into RAG_DIR (default ./index).
The source is untrusted text: it is only embedded, never executed.
"""
import argparse
import json
import os
import time
import urllib.request

import numpy as np

DIR = os.environ.get("RAG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "index"))
EMBED_URL = os.environ.get("EMBED_URL", "http://127.0.0.1:11434/api/embed")
MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
BATCH = 50


def embed_batch(texts):
    body = json.dumps({"model": MODEL, "input": texts}).encode()
    req = urllib.request.Request(EMBED_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["embeddings"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--q-field", default="question")
    ap.add_argument("--a-field", default="answer")
    args = ap.parse_args()

    os.makedirs(DIR, exist_ok=True)
    lines = open(args.src, encoding="utf-8").readlines()
    print(f"{len(lines)} lines", flush=True)
    vecs, t0 = [], time.time()
    with open(os.path.join(DIR, "meta.jsonl"), "w", encoding="utf-8") as meta_f:
        for i in range(0, len(lines), BATCH):
            texts, metas = [], []
            for line in lines[i:i + BATCH]:
                d = json.loads(line)
                q, a = d.get(args.q_field, ""), d.get(args.a_field, "")
                texts.append((q + "\n" + a)[:4000])
                metas.append({"q": q, "a": a})
            vecs.extend(embed_batch(texts))
            for m in metas:
                meta_f.write(json.dumps(m, ensure_ascii=False) + "\n")
            done = i + len(texts)
            if done % 500 < BATCH:
                rate = done / max(time.time() - t0, 1e-9)
                print(f"{done}/{len(lines)}  {rate:.1f}/s  ETA {(len(lines) - done) / max(rate, 0.01) / 60:.1f} min", flush=True)
    arr = np.array(vecs, dtype=np.float32)
    np.save(os.path.join(DIR, "vectors.npy"), arr)
    print(f"done: {arr.shape} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
