"""Per-query QPP / difficulty features and truncation targets for each (dataset, retriever).

Output: results/features/<dataset>/<retriever>.parquet, one row per query with
  - qid, group
  - pre-retrieval QPP (query length, IDF statistics, SCQ, OOV rate)
  - post-retrieval QPP on the score list (NQC-, WIG-, SMV-style, sigma_max, gaps, entropy, decay)
  - normalised score profile at selected ranks
  - semantic coherence of the top-10 documents (embedding space)
  - cross-retriever agreement (overlap@k and RBO with the other retrievers)
  - targets: rel_ranks (ranks of relevant docs in the top-N), n_rel_pool, n_rel_total
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from common import DATA, RETRIEVERS, ROOT, RUNS, load_rel, load_run

OUT = ROOT / "results" / "features"
PROFILE_RANKS = list(range(1, 21)) + [25, 30, 40, 50, 60, 70, 80, 90, 100]
EMB_FOR = {"bm25": "bge", "rrf": "bge", "bge": "bge", "minilm": "minilm", "e5": "e5", "gte": "gte", "ce": "bge",
           "gteq": "gteq", "q3e": "q3e"}

_tok = re.compile(r"[a-z0-9]+")
try:
    import Stemmer
    _stem = Stemmer.Stemmer("english").stemWord
except Exception:  # noqa: BLE001
    _stem = lambda w: w  # noqa: E731
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP


def analyzer(text):
    return [_stem(w) for w in _tok.findall(text.lower()) if w not in STOP and len(w) > 1]


def pre_retrieval(ds, queries, corpus):
    """IDF/SCQ statistics computed per retrieval collection (per forum for CQADupStack)."""
    feats = []
    for g, cg in corpus.groupby("group", sort=False):
        qg = queries[queries.group == g]
        if qg.empty:
            continue
        cv = CountVectorizer(analyzer=analyzer, dtype=np.int32)
        X = cv.fit_transform(cg.text)
        df_ = np.asarray((X > 0).sum(0)).ravel().astype(float)
        cf = np.asarray(X.sum(0)).ravel().astype(float)
        vocab = cv.vocabulary_
        nd = X.shape[0]
        total = cf.sum()
        for qid, text in zip(qg.qid, qg.text):
            toks = analyzer(text)
            ids = [vocab[t] for t in toks if t in vocab]
            oov = 1 - len(ids) / max(len(toks), 1)
            if ids:
                d, c = df_[ids], cf[ids]
                idf = np.log((nd - d + 0.5) / (d + 0.5) + 1)
                scq = (1 + np.log(c)) * np.log(1 + nd / d)
                ictf = np.log(total / c)
                f = dict(avg_idf=idf.mean(), max_idf=idf.max(), min_idf=idf.min(), std_idf=idf.std(),
                         sum_idf=idf.sum(), avg_scq=scq.mean(), max_scq=scq.max(), avg_ictf=ictf.mean())
            else:
                f = dict(avg_idf=0, max_idf=0, min_idf=0, std_idf=0, sum_idf=0, avg_scq=0, max_scq=0, avg_ictf=0)
            f.update(qid=qid, q_len=len(toks), q_chars=len(text), q_oov=oov,
                     q_is_question=float(text.strip().endswith("?")))
            feats.append(f)
    return pd.DataFrame(feats).set_index("qid")


def post_retrieval(scores):
    """QPP statistics of a ranked score list (vectorised over queries)."""
    s = scores.astype(np.float64)
    n = s.shape[1]
    mu100, sd100 = s.mean(1), s.std(1) + 1e-9
    mu10, sd10 = s[:, :10].mean(1), s[:, :10].std(1) + 1e-9
    z = (s - mu100[:, None]) / sd100[:, None]
    f = {
        "s1": s[:, 0], "s10": s[:, 9], "s100": s[:, -1],
        "gap12": s[:, 0] - s[:, 1], "gap15": s[:, 0] - s[:, 4], "gap1_10": s[:, 0] - s[:, 9],
        "gap1_50": s[:, 0] - s[:, 49], "gap1_100": s[:, 0] - s[:, -1],
        "mean10": mu10, "std10": sd10, "mean100": mu100, "std100": sd100,
        "nqc10": sd10 / (np.abs(mu100) + 1e-9), "nqc100": sd100 / (np.abs(mu100) + 1e-9),
        "wig10": mu10 - mu100, "wig5": s[:, :5].mean(1) - mu100,
        "z1": z[:, 0], "z1_gap": z[:, 0] - z[:, 1],
    }
    sp = np.clip(s - s.min(1, keepdims=True) + 1e-6, 1e-6, None)
    f["smv10"] = (sp[:, :10] * np.abs(np.log(sp[:, :10] / sp[:, :10].mean(1, keepdims=True)))).mean(1) / (np.abs(mu100) + 1e-9)
    # sigma_max: max over prefixes of the std of the prefix
    cs, cs2 = np.cumsum(s, 1), np.cumsum(s ** 2, 1)
    k = np.arange(1, n + 1)
    var = cs2 / k - (cs / k) ** 2
    f["sigma_max"] = np.sqrt(np.maximum(var[:, 1:], 0)).max(1)
    f["sigma_argmax"] = np.sqrt(np.maximum(var[:, 1:], 0)).argmax(1) + 2
    # entropy of softmax over z-scores
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    f["entropy"] = -(p * np.log(p + 1e-12)).sum(1)
    f["p_top1"] = p[:, 0]
    f["p_top10"] = p[:, :10].sum(1)
    # decay slope of scores vs log-rank
    lr = np.log(k)
    lr_c = lr - lr.mean()
    f["decay"] = ((s - mu100[:, None]) * lr_c).sum(1) / (lr_c ** 2).sum() / sd100
    # number of docs close to the top score
    for t in (0.5, 1.0, 2.0):
        f[f"n_close_{t}"] = (s >= (s[:, :1] - t * sd100[:, None])).sum(1)
    # largest gap position in the top-50 (adaptive-k style knee)
    gaps = s[:, :49] - s[:, 1:50]
    f["argmax_gap50"] = gaps.argmax(1) + 1
    f["max_gap50"] = gaps.max(1) / sd100
    for r in PROFILE_RANKS:
        f[f"zprof_{r}"] = z[:, r - 1]
    return pd.DataFrame(f)


def coherence(idx, qemb, demb):
    """Mean pairwise cosine among the top-10 docs; query-centroid similarity; centroid norm."""
    out = np.zeros((len(idx), 4))
    for i in range(len(idx)):
        d = idx[i, :10]
        d = d[d >= 0]
        E = demb[d].astype(np.float32)
        C = E @ E.T
        m = len(d)
        out[i, 0] = (C.sum() - np.trace(C)) / max(m * (m - 1), 1)
        cen = E.mean(0)
        out[i, 1] = np.linalg.norm(cen)
        out[i, 2] = float(qemb[i] @ cen / (np.linalg.norm(cen) + 1e-9))
        E100 = demb[idx[i][idx[i] >= 0]].astype(np.float32)
        out[i, 3] = float((E100 @ qemb[i]).std())
    return pd.DataFrame(out, columns=["coh10", "centroid_norm10", "q_centroid_sim", "emb_sim_std100"])


def rbo(a, b, p=0.9, depth=100):
    sa, sb, s = set(), set(), 0.0
    for d in range(1, depth + 1):
        sa.add(a[d - 1])
        sb.add(b[d - 1])
        s += (p ** (d - 1)) * len(sa & sb) / d
    return (1 - p) * s


def agreement(ds, retriever, qids, idx):
    """Agreement with the other first-stage retrievers (BM25/BGE/MiniLM; on NQ, where only BM25 and gte-Qwen2
    are run, with those two). The candidate set is fixed so that adding a retriever does not change the features
    of the existing ones."""
    feats = {}
    cands = [o for o in ("bm25", "bge", "minilm") if (RUNS / ds / f"{o}.npz").exists()]
    if not any(o in cands for o in ("bge", "minilm")):
        cands = [o for o in ("bm25", "gteq") if (RUNS / ds / f"{o}.npz").exists()]
    for other in cands:
        if other == retriever:
            continue
        oq, oidx, _ = load_run(ds, other)
        pos = {q: i for i, q in enumerate(oq)}
        o10, o100, rb, r1 = [], [], [], []
        for i, q in enumerate(qids):
            a, b = idx[i], oidx[pos[q]]
            o10.append(len(set(a[:10]) & set(b[:10])) / 10)
            o100.append(len(set(a) & set(b)) / 100)
            rb.append(rbo(list(a), list(b)))
            hit = np.where(b == a[0])[0]
            r1.append(np.log1p(hit[0] + 1) if len(hit) else np.log1p(101))
        feats[f"ov10_{other}"] = o10
        feats[f"ov100_{other}"] = o100
        feats[f"rbo_{other}"] = rb
        feats[f"top1rank_{other}"] = r1
    df = pd.DataFrame(feats, index=range(len(qids)))
    if not feats:  # no other run available
        return pd.DataFrame(np.nan, index=range(len(qids)),
                            columns=[f"{k}_mean" for k in ("ov10", "ov100", "rbo", "top1rank")])
    for k in ("ov10", "ov100", "rbo", "top1rank"):
        cols = [c for c in df.columns if c.startswith(k + "_")]
        df[f"{k}_mean"] = df[cols].mean(1)
    # keep only the aggregated agreement features so the feature set is retriever-agnostic
    return df[[f"{k}_mean" for k in ("ov10", "ov100", "rbo", "top1rank")]]


def build(ds, retriever):
    queries = pd.read_parquet(DATA / ds / "queries.parquet")
    if "group" not in queries.columns:
        queries["group"] = "all"
    corpus = pd.read_parquet(DATA / ds / "corpus.parquet")
    corpus["group"] = corpus.doc_id.str.split("/").str[0] if ds == "cqadupstack" else "all"
    pre_cache = OUT / ds / "_pre.parquet"
    if pre_cache.exists():
        pre = pd.read_parquet(pre_cache)
    else:
        pre = pre_retrieval(ds, queries, corpus)
        (OUT / ds).mkdir(parents=True, exist_ok=True)
        pre.to_parquet(pre_cache)
    qids, idx, scores = load_run(ds, retriever)
    rel, nrel = load_rel(ds, qids, idx)
    post = post_retrieval(scores)
    emb_key = "gteq" if ds == "nq" else EMB_FOR[retriever]
    if (DATA / ds / f"qemb_{emb_key}.npy").exists():
        demb = np.load(DATA / ds / f"emb_{emb_key}.npy", mmap_mode="r")  # memory-mapped (large 4,096-d matrices)
        qemb_all = np.load(DATA / ds / f"qemb_{emb_key}.npy").astype(np.float32)
        qpos = {q: i for i, q in enumerate(queries.qid)}
        qemb = qemb_all[[qpos[q] for q in qids]]
        coh = coherence(idx, qemb, demb)
    else:  # embeddings not available
        coh = pd.DataFrame(np.nan, index=range(len(qids)),
                           columns=["coh10", "centroid_norm10", "q_centroid_sim", "emb_sim_std100"])
    agr = agreement(ds, retriever, qids, idx)
    df = pd.concat([pd.DataFrame({"qid": qids}), post, coh, agr], axis=1)
    df = df.join(pre, on="qid")
    df["group"] = queries.set_index("qid").loc[qids, "group"].to_numpy()
    df["rel_ranks"] = [list(np.where(rel[i] > 0)[0] + 1) for i in range(len(qids))]
    df["n_rel_pool"] = (rel > 0).sum(1)
    df["n_rel_total"] = nrel
    df.to_parquet(OUT / ds / f"{retriever}.parquet", index=False)
    print(f"features {ds}/{retriever}: {df.shape}, retrievable={np.mean(df.n_rel_pool > 0):.3f}", flush=True)


if __name__ == "__main__":
    dss = sys.argv[1].split(",")
    rets = sys.argv[2].split(",") if len(sys.argv) > 2 else RETRIEVERS
    for ds in dss:
        for r in rets:
            if (RUNS / ds / f"{r}.npz").exists():
                build(ds, r)
