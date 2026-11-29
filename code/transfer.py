"""RQ4 cross-domain transfer: train the DCRT model on the other collections (same retriever), calibrate on a
small number of in-domain queries, test on the remaining in-domain queries.

Because calibration and test queries come from the same (target) collection, the guarantee of Theorem 1
still holds even though the model was learned out of domain; only efficiency can suffer.
"""
import argparse

import numpy as np
import pandas as pd

import dcrt as D
from common import DATASETS, ROOT
from run_experiments import COMPACT, load_config

OUT = ROOT / "results" / "exp"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrievers", default="bm25,bge,minilm,rrf")
    ap.add_argument("--ncal", default="50,100,200")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--max_src", type=int, default=1500, help="max training queries per source collection")
    a = ap.parse_args()
    rows = []
    for r in a.retrievers.split(","):
        data = {}
        for ds in DATASETS:
            X, S, K, CW, parts, meta, rr, nr = load_config(ds, r, "hit")
            cc = [i for i, c in enumerate(meta["cols"]) if c in COMPACT]
            assert [meta["cols"][i] for i in cc] == [c for c in meta["cols"] if c in COMPACT]
            data[ds] = (X[:, cc], S, K, rr)
        for tgt in DATASETS:
            # pooled source training set (each source subsampled to max_src queries)
            rng = np.random.default_rng(0)
            Xs, Ss, Ks, rrs = [], [], [], []
            for src in DATASETS:
                if src == tgt:
                    continue
                X, S, K, rr = data[src]
                idx = rng.permutation(len(K))[:a.max_src]
                Xs.append(X[idx]); Ss.append(S[idx]); Ks.append(K[idx]); rrs += [rr[i] for i in idx]
            Xs, Ss, Ks = np.vstack(Xs), np.vstack(Ss), np.concatenate(Ks)
            Xt, St, Kt, rrt = data[tgt]
            # one stacked "split" object so that RelModel trains on source rows only
            Xa, Sa, Ka = np.vstack([Xs, Xt]), np.vstack([Ss, St]), np.concatenate([Ks, Kt])
            tr_src = np.arange(len(Ks))
            off = len(Ks)
            # transferred model: trained once on the sources
            dummy = D.Split(Xa, Sa, Ka, tr_src, tr_src[:1], tr_src[:1])
            rm_src = D.RelModel(dummy, rrs + rrt, seed=0)
            P_t = rm_src.predict(off + np.arange(len(Kt)))
            for ncal in [int(x) for x in a.ncal.split(",")]:
                if ncal > 0.5 * len(Kt):
                    continue
                for rep in range(a.reps):
                    rng = np.random.default_rng(1000 + rep)
                    perm = rng.permutation(len(Kt))
                    ca, te = perm[:ncal], perm[ncal:]
                    res = {}
                    # DCRT-transfer
                    E = -D.take_at(D.envelope(P_t[ca]), Kt[ca])
                    tau = D.conformal_quantile(E, a.alpha)
                    res["dcrt_transfer"] = (np.full(len(te), D.N) if not np.isfinite(tau)
                                            else D.prefix_from_envelope(D.envelope(P_t[te]), -tau))
                    # baselines calibrated on the same in-domain queries; normalisation chosen on source queries
                    sp = D.Split(Xa, Sa, Ka, tr_src, off + ca, off + te)
                    res["cf_k"] = D.m_cf_k(sp, a.alpha)
                    res["cn_thr"] = D.m_cn_thr(sp, a.alpha)
                    res["aps"] = D.m_aps(sp, a.alpha)
                    for m, k in res.items():
                        cov = Kt[te] <= k
                        rows.append(dict(retriever=r, dataset=tgt, ncal=ncal, rep=rep, method=m,
                                         coverage=cov.mean(), mean_k=np.mean(k)))
            df = pd.DataFrame(rows)
            print(r, tgt, "\n", df[(df.retriever == r) & (df.dataset == tgt)].groupby(["ncal", "method"])[
                ["coverage", "mean_k"]].mean().unstack("method").round(2).to_string(), flush=True)
            pd.DataFrame(rows).to_parquet(OUT / "transfer.parquet", index=False)


if __name__ == "__main__":
    main()
