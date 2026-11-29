"""Context size on unanswerable queries (no relevant document in the top-N), which a deployed system cannot
recognise in advance. The rules are trained and calibrated on answerable queries exactly as in the main protocol
(same seeds, hence the same splits), and then applied to the answerable test queries and to all unanswerable
queries of the configuration. Output: results/exp/unans.parquet (one row per configuration x split x method).
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import dcrt as D
from common import DATA, load_run
from run_experiments import COMPACT, EXP, FEAT, MAX_TRAIN, NON_FEATURES

METHODS = ["fixed_5", "fixed_10", "fixed_20", "cf_k", "cs_thr", "cn_thr", "aps", "dcrt", "cr_abs", "dcrt_p", "dcrt_pm"]


def load_all(ds, retriever):
    F = pd.read_parquet(FEAT / ds / f"{retriever}.parquet")
    qids, idx, scores = load_run(ds, retriever)
    pos = {q: i for i, q in enumerate(qids)}
    rows = np.array([pos[q] for q in F.qid])
    S, I = scores[rows], idx[rows]
    K = D.target_depth(F.rel_ranks.tolist(), F.n_rel_pool.to_numpy(), "hit")
    cols = [c for c in F.columns if c not in NON_FEATURES and F[c].dtype != object]
    X = F[cols].to_numpy(dtype=np.float64)
    words = pd.read_parquet(DATA / ds / "corpus.parquet", columns=["text"]).text.str.split().str.len().to_numpy()
    W = np.where(I >= 0, words[np.maximum(I, 0)], 0).astype(np.float64)
    return X, S, K, np.cumsum(W, 1), cols, F.rel_ranks.tolist()


def run_split(seed, X, S, K, CW, cols, rr, alpha):
    ans = np.where(np.isfinite(K))[0]
    una = np.where(~np.isfinite(K))[0]
    perm = ans[np.random.default_rng(seed).permutation(len(ans))]  # identical to the main protocol's split
    n_tr, n_ca = int(0.4 * len(ans)), int(0.3 * len(ans))
    te_ans = perm[n_tr + n_ca:]
    te = np.concatenate([te_ans, una])
    sp = D.Split(X, S, K, perm[:n_tr][:MAX_TRAIN], perm[n_tr:n_tr + n_ca], te)
    cc = [i for i, c in enumerate(cols) if c in COMPACT]
    lb = [i for i, c in enumerate(cols) if c in COMPACT or c.startswith("zprof_")]
    rm = D.RelModel(sp, rr, seed, cols=cc)
    qmodel = D.fit_quantile(X[sp.tr][:, lb], np.log(K[sp.tr]), 1 - alpha, seed)
    out = []
    for m in METHODS:
        if m.startswith("fixed_"):
            k = D.m_fixed(sp, alpha, int(m.split("_")[1]))
        elif m == "dcrt":
            k = D.m_dcrt(sp, alpha, seed, model=qmodel, cols=lb)
        elif m == "cr_abs":
            k = D.m_cr_abs(sp, alpha, seed, cols=lb)
        elif m == "dcrt_p":
            k = D.m_dcrt_p(sp, alpha, rm)
        elif m == "dcrt_pm":
            k = D.m_dcrt_pm(sp, alpha, rm, 3)
        else:
            k = getattr(D, f"m_{m}")(sp, alpha)
        k = np.clip(np.asarray(k), 0, D.N)
        w = np.where(k > 0, CW[te, np.maximum(k, 1) - 1], 0)
        a = np.arange(len(te_ans))
        u = np.arange(len(te_ans), len(te))
        out.append(dict(seed=seed, method=m, n_ans_test=len(te_ans), n_unans=len(una),
                        p_ans=len(ans) / len(K), cov_ans=float((K[te_ans] <= k[a]).mean()),
                        k_ans=float(k[a].mean()), k_unans=float(k[u].mean()) if len(u) else np.nan,
                        w_ans=float(w[a].mean()), w_unans=float(w[u].mean()) if len(u) else np.nan,
                        unans_at_N=float((k[u] >= D.N).mean()) if len(u) else np.nan))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--retrievers", default="bm25,bge,minilm,rrf")
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--tag", default="unans")
    a = ap.parse_args()
    rows = []
    for ds in a.datasets.split(","):
        for r in a.retrievers.split(","):
            X, S, K, CW, cols, rr = load_all(ds, r)
            res = Parallel(n_jobs=a.jobs, backend="threading")(
                delayed(run_split)(s, X, S, K, CW, cols, rr, a.alpha) for s in range(a.splits))
            for sr in res:
                for row in sr:
                    rows.append(dict(row, dataset=ds, retriever=r))
            df = pd.DataFrame([x for x in rows if x["dataset"] == ds and x["retriever"] == r])
            print(f"== {ds}/{r} unanswerable={1 - df.p_ans.iloc[0]:.3f}\n"
                  f"{df.groupby('method')[['cov_ans', 'k_ans', 'k_unans', 'unans_at_N']].mean().round(3).T.to_string()}",
                  flush=True)
            pd.DataFrame(rows).to_parquet(EXP / f"{a.tag}.parquet", index=False)


if __name__ == "__main__":
    main()
