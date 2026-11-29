"""Agreement features of the hybrid (RRF) list computed only against its two component retrievers (BM25, BGE).

These are the agreement signals that a hybrid pipeline obtains at no extra retrieval cost; they replace the
default agreement features (which also use MiniLM) in the single-retriever feature set
(run_experiments.py --featset single). Output: results/features/<dataset>/rrf_agree_components.parquet
"""
import sys

import numpy as np
import pandas as pd

from common import DATASETS, load_run
from features import OUT, rbo


def agreement_with(ds, retriever, others):
    qids, idx, _ = load_run(ds, retriever)
    feats = {}
    for other in others:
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
        feats[f"ov10_{other}"], feats[f"ov100_{other}"] = o10, o100
        feats[f"rbo_{other}"], feats[f"top1rank_{other}"] = rb, r1
    df = pd.DataFrame(feats)
    out = pd.DataFrame({"qid": qids})
    for k in ("ov10", "ov100", "rbo", "top1rank"):
        out[f"{k}_mean"] = df[[f"{k}_{o}" for o in others]].mean(1).to_numpy()
    return out


if __name__ == "__main__":
    for ds in (sys.argv[1].split(",") if len(sys.argv) > 1 else DATASETS):
        out = agreement_with(ds, "rrf", ["bm25", "bge"])
        out.to_parquet(OUT / ds / "rrf_agree_components.parquet", index=False)
        print(ds, out.shape, out.drop(columns="qid").mean().round(3).to_dict(), flush=True)
