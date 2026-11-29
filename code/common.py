"""Shared helpers: load runs + qrels into aligned relevance matrices; standard IR metrics."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ROOT / "results" / "runs"
DATASETS = ["scifact", "nfcorpus", "fiqa", "arguana", "scidocs", "quora", "cqadupstack"]
RETRIEVERS = ["bm25", "bge", "minilm", "rrf"]
NICE_DS = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "fiqa": "FiQA", "arguana": "ArguAna",
           "scidocs": "SCIDOCS", "quora": "Quora", "cqadupstack": "CQADupStack", "nq": "NQ"}
NICE_R = {"bm25": "BM25", "bge": "BGE-small", "minilm": "MiniLM", "e5": "E5", "gte": "GTE", "rrf": "Hybrid", "gteq": "gte-Qwen2",
          "q3e": "Qwen3-Emb.", "ce": "CE-rerank"}
STRONG = ["gteq", "q3e"]  # LLM-based embedding models (gte-Qwen2-1.5B-instruct, Qwen3-Embedding-8B)


def load_run(ds, retriever):
    r = np.load(RUNS / ds / f"{retriever}.npz", allow_pickle=True)
    return r["qids"], r["idx"], r["scores"]


def load_rel(ds, qids, idx):
    """Graded relevance of each ranked document, plus number of relevant docs per query in qrels."""
    corpus_ids = pd.read_parquet(DATA / ds / "corpus.parquet", columns=["doc_id"]).doc_id.to_numpy()
    qrels = pd.read_parquet(DATA / ds / "qrels.parquet")
    qrels = qrels[qrels.doc_id != qrels.qid]  # BEIR ignore_identical_ids
    rel_map = {}
    for q, d, r in zip(qrels.qid, qrels.doc_id, qrels.rel):
        rel_map.setdefault(q, {})[d] = r
    rel = np.zeros(idx.shape, dtype=np.int8)
    nrel = np.zeros(len(qids), dtype=np.int32)
    for i, q in enumerate(qids):
        m = rel_map.get(q, {})
        nrel[i] = len(m)
        for j, d in enumerate(idx[i]):
            if d >= 0:
                rel[i, j] = m.get(corpus_ids[d], 0)
    return rel, nrel


def ndcg_at(rel, nrel_graded, k=10):
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = ((2.0 ** rel[:, :k] - 1) * disc).sum(1)
    idcg = np.array([((2.0 ** np.sort(g)[::-1][:k] - 1) * disc[:min(k, len(g))]).sum() for g in nrel_graded])
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)


def ideal_gains(ds, qids):
    qrels = pd.read_parquet(DATA / ds / "qrels.parquet")
    qrels = qrels[qrels.doc_id != qrels.qid]
    g = qrels.groupby("qid").rel.apply(list).to_dict()
    return [np.array(g.get(q, []), dtype=float) for q in qids]
