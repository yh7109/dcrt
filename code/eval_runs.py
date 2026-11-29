"""Sanity check: nDCG@10 and Recall@100 of every first-stage run (compare with BEIR leaderboards)."""
import sys

import numpy as np
import pandas as pd

from common import DATASETS, RETRIEVERS, RUNS, ideal_gains, load_rel, load_run, ndcg_at

rows = []
for ds in sys.argv[1:] or DATASETS:
    for r in RETRIEVERS + ["gteq", "q3e", "ce"]:
        if not (RUNS / ds / f"{r}.npz").exists():
            continue
        qids, idx, sc = load_run(ds, r)
        rel, nrel = load_rel(ds, qids, idx)
        ndcg = ndcg_at(rel.astype(float), ideal_gains(ds, qids), 10)
        rec = (rel > 0).sum(1) / np.maximum(nrel, 1)
        hit = ((rel > 0).sum(1) > 0)
        rows.append(dict(dataset=ds, retriever=r, nq=len(qids), ndcg10=ndcg.mean(), recall100=rec.mean(),
                         hit100=hit.mean()))
df = pd.DataFrame(rows)
print(df.round(4).to_string(index=False))
out = RUNS.parent / "first_stage_effectiveness.csv"
if out.exists():  # update the evaluated (dataset, retriever) rows and keep all others
    old = pd.read_csv(out)
    keep = ~old.set_index(["dataset", "retriever"]).index.isin(df.set_index(["dataset", "retriever"]).index)
    df = pd.concat([old[keep], df], ignore_index=True)
df.to_csv(out, index=False)

