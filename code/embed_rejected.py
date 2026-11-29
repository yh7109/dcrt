"""Embed the texts listed in a <key>_rejected.jsonl file with an OpenAI-compatible embedding endpoint.

If retrieve_api.py cannot embed some texts after several retries, it lists them, with the exact input strings,
in data/<collection>/<key>_rejected.jsonl and stops. Embed them with the same model, for example:

    python embed_rejected.py q3e_rejected.jsonl q3e_fill.npz --url http://localhost:8000/v1 --model Qwen3-Embedding-8B

Put q3e_fill.npz in data/<collection>/ and rerun retrieve_api.py; it fills the missing rows from it.
Only numpy and the Python standard library are needed.
"""
import argparse
import json
import urllib.request

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("out")
ap.add_argument("--url", default="http://localhost:8000/v1")
ap.add_argument("--model", default="Qwen3-Embedding-8B")
ap.add_argument("--key", default="", help="API key, if the server requires one")
ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()

rows = [json.loads(line) for line in open(a.inp, encoding="utf-8") if line.strip()]
ids, emb = [], []
for s in range(0, len(rows), a.bs):
    batch = rows[s:s + a.bs]
    body = json.dumps({"model": a.model, "input": [r["input"] for r in batch]}).encode("utf-8")
    req = urllib.request.Request(a.url.rstrip("/") + "/embeddings", data=body,
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {a.key}"} if a.key else {})})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = sorted(json.load(r)["data"], key=lambda d: d["index"])
    ids += [r["id"] for r in batch]
    emb += [d["embedding"] for d in data]
    print(f"{len(ids)}/{len(rows)}", flush=True)
np.savez(a.out, ids=np.array(ids), emb=np.asarray(emb, dtype=np.float32))
print("wrote", a.out, np.asarray(emb).shape)
