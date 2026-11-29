"""Natural Questions (BEIR NQ, 2.68M Wikipedia passages) for the end-to-end RAG study.

1. Download BEIR NQ (corpus, test queries, qrels) and the NQ-open answers (matched by question text).
2. BM25 over the FULL corpus, top-100 per query.
3. Pooled sub-corpus = union of the BM25 top-100 lists; dense retrieval (gte-Qwen2) and hybrid fusion are run
   over this pool, i.e. a BM25 -> neural re-ranking pipeline. Relevance judgements are restricted to the pool.
Outputs: data/nq/{corpus,queries,qrels}.parquet, data/nq/answers.json, results/runs/nq/bm25.npz
"""
import io
import json
import time

import numpy as np
import pandas as pd

from download import doc_text, fetch, read_qrels_tsv
from retrieve import DATA, N_RAW, save_run

FULL = DATA / "nq_full"
SUB = DATA / "nq"


def download():
    FULL.mkdir(parents=True, exist_ok=True)
    if (FULL / "corpus.parquet").exists():
        return
    c = pd.read_parquet(io.BytesIO(fetch("BeIR/nq", "corpus/corpus-00000-of-00001.parquet")))
    corpus = pd.DataFrame({"doc_id": c["_id"].astype(str), "text": [doc_text(a, b) for a, b in zip(c["title"], c["text"])]})
    del c
    corpus.to_parquet(FULL / "corpus.parquet", index=False)
    q = pd.read_parquet(io.BytesIO(fetch("BeIR/nq", "queries/queries-00000-of-00001.parquet")))
    qrels = read_qrels_tsv(fetch("BeIR/nq-qrels", "test.tsv"))
    queries = pd.DataFrame({"qid": q["_id"].astype(str), "text": q["text"].astype(str)})
    queries = queries[queries.qid.isin(set(qrels.qid))]
    queries.to_parquet(FULL / "queries.parquet", index=False)
    qrels[qrels.rel > 0].to_parquet(FULL / "qrels.parquet", index=False)
    print("downloaded", len(corpus), len(queries), len(qrels), flush=True)


def answers(queries):
    nq = pd.read_parquet(io.BytesIO(fetch("google-research-datasets/nq_open",
                                          "nq_open/validation-00000-of-00001.parquet")))
    key = lambda s: " ".join(str(s).lower().replace("?", "").split())  # noqa: E731
    amap = {key(q): list(a) for q, a in zip(nq["question"], nq["answer"])}
    out = {qid: amap[key(t)] for qid, t in zip(queries.qid, queries.text) if key(t) in amap}
    print(f"answers matched for {len(out)}/{len(queries)} queries", flush=True)
    return out


def bm25_full(corpus, queries):
    import bm25s
    import Stemmer
    st = Stemmer.Stemmer("english")
    t = time.time()
    ctoks = bm25s.tokenize(corpus.text.tolist(), stopwords="en", stemmer=st, show_progress=False)
    model = bm25s.BM25(k1=0.9, b=0.4)
    model.index(ctoks, show_progress=False)
    del ctoks
    print(f"indexed in {time.time() - t:.0f}s", flush=True)
    qtoks = bm25s.tokenize(queries.text.tolist(), stopwords="en", stemmer=st, show_progress=False)
    res, sc = model.retrieve(qtoks, k=N_RAW, show_progress=False, n_threads=1)
    return res, sc


def main():
    download()
    corpus = pd.read_parquet(FULL / "corpus.parquet")
    queries = pd.read_parquet(FULL / "queries.parquet")
    qrels = pd.read_parquet(FULL / "qrels.parquet")
    res, sc = bm25_full(corpus, queries)
    pool = np.unique(res.ravel())
    sub = corpus.iloc[pool].reset_index(drop=True)
    remap = np.full(len(corpus), -1, dtype=np.int64)
    remap[pool] = np.arange(len(pool))
    SUB.mkdir(parents=True, exist_ok=True)
    sub.to_parquet(SUB / "corpus.parquet", index=False)
    qr = qrels[qrels.doc_id.isin(set(sub.doc_id))]
    qr.to_parquet(SUB / "qrels.parquet", index=False)
    queries.to_parquet(SUB / "queries.parquet", index=False)
    (SUB / "answers.json").write_text(json.dumps(answers(queries)), encoding="utf-8")
    save_run("nq", "bm25", queries.qid.tolist(), remap[res], sc, sub.doc_id.to_numpy())
    print(f"pool: {len(sub):,} passages; queries with a judged passage in the pool: {qr.qid.nunique()}/{len(queries)}",
          flush=True)


if __name__ == "__main__":
    main()
