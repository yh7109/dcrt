"""RQ5: computational cost of DCRT (feature extraction, training, calibration, per-query inference)."""
import json
import time

import numpy as np

import dcrt as D
import features as FE
from common import DATA, ROOT, load_run
from run_experiments import COMPACT, load_config

out = {}
for ds, r in (("fiqa", "bge"), ("quora", "bge")):
    try:
        X, S, K, CW, parts, meta, rr, nr = load_config(ds, r, "hit")
    except FileNotFoundError:
        continue
    cc = [i for i, c in enumerate(meta["cols"]) if c in COMPACT]
    perm = np.random.default_rng(0).permutation(len(K))
    a, b = int(0.4 * len(K)), int(0.7 * len(K))
    sp = D.Split(X, S, K, perm[:a], perm[a:b], perm[b:])
    t = time.perf_counter()
    rm = D.RelModel(sp, rr, 0, cols=cc)
    t_fit_pred = time.perf_counter() - t
    t = time.perf_counter()
    E = -D.take_at(D.envelope(rm.P_ca), K[sp.ca])
    tau = D.conformal_quantile(E, 0.1)
    t_cal = time.perf_counter() - t
    # per-query inference latency (one query at a time, rank features + model scoring + threshold)
    lat = []
    for i in sp.te[:300]:
        t = time.perf_counter()
        R = D.rank_features(S[i:i + 1])[:, :, [j for j, _ in D.MONO_RANK]]
        Z = np.concatenate([np.repeat(X[i:i + 1, cc], D.N, 0), R[0]], 1)
        p = rm.model.predict_proba(Z)[:, 1]
        k = max(1, int((np.maximum.accumulate(p[::-1])[::-1] >= -tau).sum()))
        lat.append(time.perf_counter() - t)
    # post-retrieval QPP features for one query (score statistics)
    t = time.perf_counter()
    for i in range(300):
        FE.post_retrieval(S[i:i + 1])
    t_post = (time.perf_counter() - t) / 300
    out[f"{ds}/{r}"] = dict(n_train=len(sp.tr), n_cal=len(sp.ca), train_and_predict_s=t_fit_pred,
                            calibration_ms=1000 * t_cal, inference_ms_median=1000 * float(np.median(lat)),
                            inference_ms_p95=1000 * float(np.quantile(lat, 0.95)), post_qpp_ms=1000 * t_post)
    print(ds, r, out[f"{ds}/{r}"], flush=True)
(ROOT / "results" / "timing.json").write_text(json.dumps(out, indent=2))
