"""Main experimental protocol: repeated random train/calibration/test splits.

For every (dataset, retriever, gamma) and split seed, all truncation methods are run at each alpha,
and summary statistics are written to results/exp/<tag>.parquet (one row per method x split x alpha).

Evaluation partitions for conditional coverage (fixed cut points, independent of every method):
  qlen  : query-length tertiles             agree : cross-retriever top-10 overlap tertiles
  s1    : top-1 retrieval-score tertiles     nrel  : number of judged relevant docs (1 / 2-3 / >=4)
  group : CQADupStack forum (natural groups)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import dcrt as D
from common import DATA, ROOT, load_run

FEAT = ROOT / "results" / "features"
MAX_TRAIN = 2500
EXP = ROOT / "results" / "exp"
NON_FEATURES = {"qid", "group", "rel_ranks", "n_rel_pool", "n_rel_total"}
COMPACT_GROUPS = {  # the 17 QPP features used by DCRT (paper Section 4.1)
    "pre": ["avg_idf", "max_idf", "avg_scq", "q_len"],
    "score": ["nqc10", "nqc100", "wig10", "smv10", "sigma_max", "entropy", "gap12", "z1"],
    "coh": ["coh10", "q_centroid_sim"],
    "agree": ["ov10_mean", "rbo_mean", "top1rank_mean"],
}
COMPACT = [c for g in COMPACT_GROUPS.values() for c in g]


AGREE_COLS = ["ov10_mean", "ov100_mean", "rbo_mean", "top1rank_mean"]
COH_COLS = ["coh10", "centroid_norm10", "q_centroid_sim", "emb_sim_std100"]
FEATSET = "multi"  # "single": only signals that the retrieval pipeline itself produces (see single_retriever())


def single_retriever(F, ds, retriever):
    """Restrict the features to what a single-retriever pipeline computes anyway.

    BM25: no embeddings and no other ranked list -> drop coherence and agreement.
    Dense retrievers (BGE, MiniLM, gte-Qwen2): own document embeddings for coherence, no agreement.
    Hybrid (RRF of BM25 and BGE): coherence with BGE embeddings and agreement between its two component lists
    only (both are computed anyway to build the fused list); no third retriever.
    """
    F = F.copy()
    if retriever == "rrf":
        side = pd.read_parquet(FEAT / ds / "rrf_agree_components.parquet").set_index("qid")
        for c in AGREE_COLS:
            F[c] = side.loc[F.qid, c].to_numpy()
        return F
    drop = AGREE_COLS + (COH_COLS if retriever == "bm25" else [])
    return F.drop(columns=[c for c in drop if c in F.columns])


def load_config(ds, retriever, gamma):
    F = pd.read_parquet(FEAT / ds / f"{retriever}.parquet")
    if FEATSET == "single":
        F = single_retriever(F, ds, retriever)
    qids, idx, scores = load_run(ds, retriever)
    pos = {q: i for i, q in enumerate(qids)}
    rows = np.array([pos[q] for q in F.qid])
    S, I = scores[rows], idx[rows]
    K = D.target_depth(F.rel_ranks.tolist(), F.n_rel_pool.to_numpy(), gamma)
    keep = np.isfinite(K)
    F, S, I, K = F[keep].reset_index(drop=True), S[keep], I[keep], K[keep]
    cols = [c for c in F.columns if c not in NON_FEATURES and F[c].dtype != object]
    X = F[cols].to_numpy(dtype=np.float64)
    # context cost: words of each ranked document
    words = pd.read_parquet(DATA / ds / "corpus.parquet", columns=["text"]).text.str.split().str.len().to_numpy()
    W = np.where(I >= 0, words[np.maximum(I, 0)], 0).astype(np.float64)
    CW = np.cumsum(W, 1)
    parts = {}

    def tertiles(v):
        cuts = np.quantile(v, [1 / 3, 2 / 3])
        return np.searchsorted(cuts, v, side="right")

    parts["qlen"] = tertiles(F.q_len.to_numpy() + 1e-6 * np.arange(len(F)))
    parts["s1"] = tertiles(F.s1.to_numpy())
    if "ov10_mean" in F and FEATSET != "single":
        parts["agree"] = tertiles(F.ov10_mean.to_numpy() + 1e-9 * np.arange(len(F)))
    parts["nrel"] = np.digitize(F.n_rel_total.to_numpy(), [2, 4])
    if F.group.nunique() > 1:
        parts["group"] = pd.factorize(F.group)[0]
    meta = dict(cols=cols, n_all=int(len(keep)), n_retrievable=int(keep.sum()))
    rr = F.rel_ranks.tolist()
    nr = F.n_rel_pool.to_numpy()
    return X, S, K, CW, parts, meta, rr, nr


def summarise(method, k, sp, CW, parts, alpha, extra):
    te = sp.te
    cov = sp.K[te] <= k
    kk = np.clip(k, 0, D.N)
    words = np.where(kk > 0, CW[te, np.maximum(kk, 1) - 1], 0)
    row = dict(method=method, alpha=alpha, coverage=cov.mean(), mean_k=kk.mean(), median_k=np.median(kk),
               p90_k=np.quantile(kk, 0.9), words=words.mean(), empty=(kk == 0).mean(), **extra)
    for name, lab in parts.items():
        lt = lab[te]
        for b in np.unique(lt):  # per-group coverage and size (to be averaged over splits before taking the min)
            if b >= 0:
                row[f"cv_{name}_{b}"] = cov[lt == b].mean()
                row[f"n_{name}_{b}"] = int((lt == b).sum())
        covs = [cov[lt == b].mean() for b in np.unique(lt) if (lt == b).sum() >= 10]
        row[f"wc_{name}"] = min(covs) if covs else np.nan  # worst-bin coverage
        row[f"gap_{name}"] = (max(covs) - min(covs)) if covs else np.nan
        if name == "pdiff":  # coverage and depth in each predicted-difficulty group (0 easy ... 2 hard)
            for b in range(3):
                mb = lt == b
                row[f"cov_pd{b}"] = cov[mb].mean() if mb.any() else np.nan
                row[f"k_pd{b}"] = kk[mb].mean() if mb.any() else np.nan
    # size-stratified coverage violation (adaptive methods only)
    bins = np.digitize(kk, [3, 6, 11, 21, 51])
    v = [abs(cov[bins == b].mean() - (1 - alpha)) for b in np.unique(bins) if (bins == b).sum() >= 20]
    row["sscv"] = max(v) if v else np.nan
    return row


def run_split(seed, X, S, K, CW, parts, alphas, methods, frac, rr, nr, crc, colsets):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(K))
    n_tr = int(frac[0] * len(K))
    n_ca = int(frac[1]) if frac[1] >= 1 else int(frac[1] * len(K))  # absolute calibration size if >= 1
    # at most MAX_TRAIN training queries (only binds for Quora); calibration/test sizes are unaffected
    sp = D.Split(X, S, K, perm[:n_tr][:MAX_TRAIN], perm[n_tr:n_tr + n_ca], perm[n_tr + n_ca:])
    out = []
    R = D.rank_features(S)
    cc = colsets["compact"]
    tiers = (D.qpp_tiers(sp, seed, cols=colsets["learned_base"]) if any(m.startswith("qpp_tier") for m in methods)
             else None)
    rm = D.RelModel(sp, rr, seed, R=R, cols=cc) if any(m.startswith("dcrt_p") and m != "dcrt_p_crc_m"
                                                       for m in methods) else None
    rm_share = D.RelModel(sp, rr, seed, R=R, cols=cc, target="share") if "dcrt_p_crc_m" in methods else None
    variants = {"dcrt_p0": dict(use_query=False), "dcrt_p_ext": dict(cols=None),
                "dcrt_p_free": dict(cols=cc, mono=False), "dcrt_p_rel": dict(cols=cc, target="rel")}
    rm_sub = {m: D.RelModel(sp, rr, seed, R=R, **kw) for m, kw in variants.items() if m in methods}
    rm_sub.update({m: D.RelModel(sp, rr, seed, R=R, cols=colsets[m]) for m in methods
                   if m.startswith(("dcrtp_no_", "dcrtp_only_"))})
    if rm is not None:  # predicted-difficulty groups (from the training split only) as an evaluation partition
        g_ca, g_te = D.rel_groups(rm, 3)
        pdiff = np.full(len(K), -1)
        pdiff[sp.ca], pdiff[sp.te] = g_ca, g_te
        parts = dict(parts, pdiff=pdiff)
    for alpha in alphas:
        ex = dict(seed=seed, n_cal=len(sp.ca), n_test=len(sp.te))
        qmodel = None
        lb = colsets["learned_base"]  # 17 QPP features + standardised score profile (CQR-QPP / CR-RLT)
        if any(m in methods for m in ("dcrt", "qr_uncal")):
            qmodel = D.fit_quantile(X[sp.tr][:, lb], np.log(K[sp.tr]), 1 - alpha, seed)
        for m in methods:
            t = time.time()
            if m.startswith("fixed_") and m.split("_")[1].isdigit():
                k = D.m_fixed(sp, alpha, int(m.split("_")[1]))
            elif m == "cf_k":
                k = D.m_cf_k(sp, alpha)
            elif m == "cs_thr":
                k = D.m_cs_thr(sp, alpha)
            elif m == "cn_thr":
                k = D.m_cn_thr(sp, alpha)
            elif m == "aps":
                k = D.m_aps(sp, alpha)
            elif m == "gap_k":
                k = D.m_gap_k(sp, alpha)
            elif m == "cr_abs":
                k = D.m_cr_abs(sp, alpha, seed, cols=lb)
            elif m == "qr_uncal":
                k = D.clip_k(np.exp(qmodel.predict(X[sp.te][:, lb])))
            elif m == "rlt_uncal":
                k = D.m_rlt_uncal(sp, alpha, seed, cols=lb)
            elif m == "dcrt":
                k = D.m_dcrt(sp, alpha, seed, model=qmodel, cols=lb)
            elif m == "dcrt_p":
                k = D.m_dcrt_p(sp, alpha, rm)
            elif m == "dcrt_pm":
                k = D.m_dcrt_pm(sp, alpha, rm, 3)
            elif m == "dcrt_pm2":
                k = D.m_dcrt_pm(sp, alpha, rm, 2)
            elif m == "dcrt_pm5":
                k = D.m_dcrt_pm(sp, alpha, rm, 5)
            elif m == "dcrt_pmg":
                k = D.m_dcrt_pm(sp, alpha, rm, groups=parts["group"])
            elif m == "dcrt_p_crc":
                k = D.m_dcrt_p_crc(sp, alpha, rm, rr, nr)
            elif m == "dcrt_p_crc_m":  # conformity function = estimated evidence share m(k|x)
                k = D.m_dcrt_p_crc(sp, alpha, rm_share, rr, nr)
            elif m in rm_sub:
                k = D.m_dcrt_p(sp, alpha, rm_sub[m])
            elif m == "fixed_crc":
                k = D.m_fixed_crc(sp, alpha, rr, nr)
            elif m == "thr_crc":
                k = D.m_thr_crc(sp, alpha, rr, nr)
            elif m == "nthr_crc":
                k = D.m_thr_crc(D.Split(X, D.norm_scores(S, "minmax"), K, sp.tr, sp.ca, sp.te), alpha, rr, nr)
            else:
                raise ValueError(m)
            row = summarise(m, k, sp, CW, parts, alpha, dict(ex, sec=time.time() - t))
            if crc:
                rec = D.recall_at([rr[i] for i in sp.te], nr[sp.te], np.clip(k, 0, D.N))
                row["recall_loss"] = 1 - rec.mean()
            out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--retrievers", required=True)
    ap.add_argument("--gamma", default="hit")
    ap.add_argument("--alphas", default="0.1")
    ap.add_argument("--methods", default="fixed_5,fixed_10,fixed_20,gap_k,cf_k,cs_thr,cn_thr,aps,cr_abs,dcrt,"
                                         "dcrt_p,dcrt_pm")
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--frac", default="0.4,0.3")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--crc", action="store_true")
    ap.add_argument("--backend", default="threading")
    ap.add_argument("--featset", default="multi", choices=["multi", "single"])
    a = ap.parse_args()
    global FEATSET
    FEATSET = a.featset
    EXP.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]
    methods = a.methods.split(",")
    frac = [float(x) for x in a.frac.split(",")]
    rows = []
    for ds in a.datasets.split(","):
        for r in a.retrievers.split(","):
            if not (FEAT / ds / f"{r}.parquet").exists():
                print("missing features", ds, r)
                continue
            t = time.time()
            X, S, K, CW, parts, meta, rr, nr = load_config(ds, r, a.gamma)
            cols = meta["cols"]
            colsets = {}
            colsets["compact"] = [i for i, c in enumerate(cols) if c in COMPACT]
            colsets["learned_base"] = [i for i, c in enumerate(cols) if c in COMPACT or c.startswith("zprof_")]
            for g, gcols in COMPACT_GROUPS.items():  # ablations of DCRT's compact QPP set
                colsets[f"dcrtp_no_{g}"] = [i for i, c in enumerate(cols) if c in COMPACT and c not in gcols]
                colsets[f"dcrtp_only_{g}"] = [i for i, c in enumerate(cols) if c in gcols]
            ms = [m for m in methods if not (m == "dcrt_pmg" and "group" not in parts)]
            res = Parallel(n_jobs=a.jobs, backend=a.backend)(delayed(run_split)(s, X, S, K, CW, parts, alphas, ms, frac, rr, nr, a.crc,
                                                             colsets) for s in range(a.splits))
            for split_rows in res:
                for row in split_rows:
                    row.update(dataset=ds, retriever=r, gamma=a.gamma, n=len(K), **{k: v for k, v in meta.items()
                                                                                   if k != "cols"})
                    rows.append(row)
            df = pd.DataFrame([x for x in rows if x["dataset"] == ds and x["retriever"] == r])
            summ = df.groupby("method")[["coverage", "mean_k"]].mean().round(3)
            print(f"== {ds}/{r} gamma={a.gamma} n={len(K)} ({time.time()-t:.0f}s)\n{summ.T.to_string()}", flush=True)
            pd.DataFrame(rows).to_parquet(EXP / f"{a.tag}.parquet", index=False)


if __name__ == "__main__":
    main()
