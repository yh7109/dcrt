"""Per-query cost of the auxiliary signals of the multi-retriever feature set (RQ5).

Measures, one query at a time on the CPU, (i) encoding a query with BGE-small and MiniLM and exact inner-product
search over the FiQA corpus (the work needed to obtain the other retrievers' lists when they are not run anyway),
and (ii) computing the agreement and coherence features from given lists and embeddings.
Output: results/timing_aux.json
"""
import json
import time

import numpy as np
import pandas as pd

import features as FE
from common import DATA, ROOT, load_run
from onnx_encoder import OnnxEncoder

ds, n = "fiqa", 200
q = pd.read_parquet(DATA / ds / "queries.parquet")
texts = q.text.tolist()[:n]
out = {}
for key, name, emb in (("bge", "BAAI/bge-small-en-v1.5", "emb_bge.npy"),
                       ("minilm", "sentence-transformers/all-MiniLM-L6-v2", "emb_minilm.npy")):
    enc = OnnxEncoder(name, threads=4)
    D = np.load(DATA / ds / emb).astype(np.float32)
    enc.encode(texts[:5], batch_size=1)  # warm-up
    t_enc, t_search = [], []
    for t in texts:
        t0 = time.perf_counter()
        e = enc.encode([t], batch_size=1)[0]
        t1 = time.perf_counter()
        s = D @ e
        np.argpartition(-s, 100)[:100]
        t2 = time.perf_counter()
        t_enc.append(t1 - t0)
        t_search.append(t2 - t1)
    out[key] = dict(encode_ms_median=1000 * float(np.median(t_enc)), search_ms_median=1000 * float(np.median(t_search)),
                    corpus_size=int(len(D)))
    print(key, out[key], flush=True)

# feature computation from given lists (agreement with two lists, coherence of the top-10)
qids, idx, _ = load_run(ds, "bm25")
others = [load_run(ds, o)[1] for o in ("bge", "minilm")]
demb = np.load(DATA / ds / "emb_bge.npy")
qemb = np.load(DATA / ds / "qemb_bge.npy").astype(np.float32)
t_agr, t_coh = [], []
for i in range(n):
    t0 = time.perf_counter()
    for oidx in others:
        a, b = idx[i], oidx[i]
        len(set(a[:10]) & set(b[:10]))
        FE.rbo(list(a), list(b))
        np.where(b == a[0])[0]
    t1 = time.perf_counter()
    FE.coherence(idx[i:i + 1], qemb[i:i + 1], demb)
    t2 = time.perf_counter()
    t_agr.append(t1 - t0)
    t_coh.append(t2 - t1)
out["agreement_features_ms_median"] = 1000 * float(np.median(t_agr))
out["coherence_features_ms_median"] = 1000 * float(np.median(t_coh))
print(out, flush=True)
(ROOT / "results" / "timing_aux.json").write_text(json.dumps(out, indent=2))
