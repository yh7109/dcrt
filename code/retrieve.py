"""First-stage retrieval: BM25 (bm25s) and dense bi-encoders (ONNX Runtime), top-N lists.

Run files are saved to results/runs/<dataset>/<retriever>.npz with
  qids [nq] (str), idx [nq, N] int32 (row index into corpus.parquet), scores [nq, N] float32.
CQADupStack queries are searched only within their own forum (query column `group`).
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ROOT / "results" / "runs"
N = 100
N_RAW = 110  # retrieve a few extra so self-matches (doc_id == qid, ArguAna/Quora) can be dropped

DENSE = {
    "bge": dict(name="BAAI/bge-small-en-v1.5", q="Represent this sentence for searching relevant passages: ", d=""),
    "e5": dict(name="intfloat/e5-small-v2", q="query: ", d="passage: "),
    "gte": dict(name="thenlper/gte-small", q="", d=""),
    "minilm": dict(name="sentence-transformers/all-MiniLM-L6-v2", q="", d=""),
}


def load(ds):
    corpus = pd.read_parquet(DATA / ds / "corpus.parquet")
    queries = pd.read_parquet(DATA / ds / "queries.parquet")
    if "group" not in queries.columns:
        queries["group"] = "all"
    corpus["group"] = corpus.doc_id.str.split("/").str[0] if ds == "cqadupstack" else "all"
    return corpus, queries


def topn(scores, n=N_RAW):
    """Row-wise top-n (indices sorted by descending score)."""
    n = min(n, scores.shape[1])
    part = np.argpartition(-scores, n - 1, axis=1)[:, :n]
    ps = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-ps, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(ps, order, axis=1)


def save_run(ds, name, qids, idx, scores, doc_ids=None):
    """Drop self-matches (BEIR ignore_identical_ids) and keep the top-N."""
    if doc_ids is not None:
        out_idx = np.full((len(qids), N), -1, dtype=np.int32)
        out_sc = np.zeros((len(qids), N), dtype=np.float32)
        for i, q in enumerate(qids):
            keep = [(d, s) for d, s in zip(idx[i], scores[i]) if d >= 0 and doc_ids[d] != q][:N]
            out_idx[i, :len(keep)] = [d for d, _ in keep]
            out_sc[i, :len(keep)] = [s for _, s in keep]
        idx, scores = out_idx, out_sc
    out = RUNS / ds
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}.npz", qids=np.asarray(qids, dtype=object), idx=idx.astype(np.int32),
                        scores=scores.astype(np.float32))


def run_bm25(ds):
    import bm25s
    import Stemmer

    corpus, queries = load(ds)
    stemmer = Stemmer.Stemmer("english")
    qids, all_idx, all_sc = [], [], []
    for g, cg in corpus.groupby("group", sort=False):
        qg = queries[queries.group == g]
        if qg.empty:
            continue
        rows = cg.index.to_numpy()
        ctoks = bm25s.tokenize(cg.text.tolist(), stopwords="en", stemmer=stemmer, show_progress=False)
        model = bm25s.BM25(k1=0.9, b=0.4)  # Anserini defaults
        model.index(ctoks, show_progress=False)
        qtoks = bm25s.tokenize(qg.text.tolist(), stopwords="en", stemmer=stemmer, show_progress=False)
        k = min(N_RAW, len(cg))
        res, sc = model.retrieve(qtoks, k=k, show_progress=False, n_threads=1)  # multiprocess hangs on Windows
        idx = rows[res]
        if k < N_RAW:  # pad tiny collections
            idx = np.pad(idx, ((0, 0), (0, N_RAW - k)), constant_values=-1)
            sc = np.pad(sc, ((0, 0), (0, N_RAW - k)), constant_values=0)
        qids += qg.qid.tolist()
        all_idx.append(idx)
        all_sc.append(sc)
        print(f"  bm25 {ds}/{g}: {len(qg)} queries", flush=True)
    save_run(ds, "bm25", qids, np.vstack(all_idx), np.vstack(all_sc), corpus.doc_id.to_numpy())


def encode_corpus(ds, key, model, corpus, bs):
    cache = DATA / ds / f"emb_{key}.npy"
    if cache.exists():
        return np.load(cache)
    t = time.time()
    texts = [DENSE[key]["d"] + x for x in corpus.text]
    parts, part_files = [], []
    for s in range(0, len(texts), 20000):  # chunked + cached so an interrupted job can resume
        pf = DATA / ds / f"emb_{key}_part{s // 20000:03d}.npy"
        part_files.append(pf)
        if pf.exists():
            parts.append(np.load(pf))
            continue
        parts.append(model.encode(texts[s:s + 20000], batch_size=bs).astype(np.float16))
        np.save(pf, parts[-1])
        print(f"    {ds}/{key}: {min(s + 20000, len(texts)):,}/{len(texts):,} docs, {time.time()-t:.0f}s", flush=True)
    out = np.vstack(parts)
    np.save(cache, out)
    for pf in part_files:
        pf.unlink()
    print(f"  encoded {ds} corpus with {key}: {len(corpus):,} docs in {time.time()-t:.0f}s", flush=True)
    return out


def run_dense(ds, key, bs=64):
    from onnx_encoder import OnnxEncoder

    corpus, queries = load(ds)
    model = OnnxEncoder(DENSE[key]["name"], max_len=256, quantize=False)
    demb = encode_corpus(ds, key, model, corpus, bs)
    qcache = DATA / ds / f"qemb_{key}.npy"
    if qcache.exists():
        qemb = np.load(qcache).astype(np.float32)
    else:
        qemb = model.encode([DENSE[key]["q"] + t for t in queries.text], batch_size=128).astype(np.float32)
        np.save(qcache, qemb.astype(np.float16))
    qids, all_idx, all_sc = [], [], []
    for g, cg in corpus.groupby("group", sort=False):
        qmask = (queries.group == g).to_numpy()
        if not qmask.any():
            continue
        rows = cg.index.to_numpy()
        D = demb[rows].astype(np.float32)
        Q = qemb[qmask]
        for s in range(0, len(Q), 512):
            sc = Q[s:s + 512] @ D.T
            idx, top = topn(sc)
            all_idx.append(rows[idx])
            all_sc.append(top)
        qids += queries.qid[qmask].tolist()
    save_run(ds, key, qids, np.vstack(all_idx), np.vstack(all_sc), corpus.doc_id.to_numpy())


def run_rrf(ds, a="bm25", b="bge", k=60):
    # materialise the arrays once (NpzFile re-reads and decompresses an array on every key access)
    ra, rb = ({k: v for k, v in np.load(RUNS / ds / f"{x}.npz", allow_pickle=True).items()} for x in (a, b))
    pos_b = {q: i for i, q in enumerate(rb["qids"])}
    qids, all_idx, all_sc = [], [], []
    for i, q in enumerate(ra["qids"]):
        j = pos_b[q]
        fused = {}
        for lst in (ra["idx"][i].tolist(), rb["idx"][j].tolist()):
            for r, d in enumerate(lst):
                if d >= 0:
                    fused[d] = fused.get(d, 0.0) + 1.0 / (k + r + 1)
        items = sorted(fused.items(), key=lambda x: -x[1])[:N]
        idx = np.full(N, -1, dtype=np.int32)
        sc = np.zeros(N, dtype=np.float32)
        idx[:len(items)] = [d for d, _ in items]
        sc[:len(items)] = [s for _, s in items]
        qids.append(q)
        all_idx.append(idx)
        all_sc.append(sc)
    save_run(ds, "rrf", qids, np.vstack(all_idx), np.vstack(all_sc))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--retrievers", default="bm25,bge,minilm,rrf")
    args = ap.parse_args()
    for ds in args.datasets:
        for r in args.retrievers.split(","):
            if (RUNS / ds / f"{r}.npz").exists():
                print("skip", ds, r)
                continue
            t = time.time()
            if r == "bm25":
                run_bm25(ds)
            elif r == "rrf":
                run_rrf(ds, b="gteq" if ds == "nq" else "bge")
            else:
                run_dense(ds, r)
            print(f"done {ds} {r} in {time.time()-t:.0f}s", flush=True)
