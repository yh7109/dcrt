"""Tables and figures for the paper from results/exp/*.parquet.

Usage: python analyze.py [datasets|main|groups|alpha|ncal|ablation|gamma|crc|transfer|importance|all]
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import DATA, DATASETS, NICE_DS, NICE_R, RETRIEVERS, ROOT, STRONG, ideal_gains, load_rel, load_run, ndcg_at  # noqa: E402

EXP = ROOT / "results" / "exp"
# output folders (outputs/ by default; the environment variables DCRT_TAB and DCRT_FIG redirect them)
TAB = Path(os.environ["DCRT_TAB"]) if os.environ.get("DCRT_TAB") else ROOT / "outputs" / "tables"
FIG = Path(os.environ["DCRT_FIG"]) if os.environ.get("DCRT_FIG") else ROOT / "outputs" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

CONF = ["cf_k", "cs_thr", "cn_thr", "aps", "dcrt", "cr_abs", "dcrt_p", "dcrt_pm"]
HEUR = ["fixed_5", "fixed_10", "fixed_20", "gap_k"]
NAME = {"cf_k": "CF-$k$", "cs_thr": "Score-thr", "cn_thr": "Norm-thr", "aps": "APS", "dcrt": "CQR-QPP",
        "cr_abs": "CR-RLT", "dcrt_p": "DCRT", "dcrt_pm": "DCRT-M", "fixed_5": "Fixed-5", "fixed_10": "Fixed-10",
        "fixed_20": "Fixed-20", "gap_k": "Gap-$k$", "dcrt_pmg": "DCRT-M (forum)",
        "fixed_crc": "CRC fixed-$k$", "thr_crc": "CRC score-thr", "nthr_crc": "CRC norm-thr",
        "dcrt_p_crc": "DCRT-CRC (stopping depth)", "dcrt_p_crc_m": "DCRT-CRC",
        "rlt_uncal": "RLT regressor", "qr_uncal": "RLT quantile reg.",
        "qpp_tier": "QPP tiers (20/30/50)", "qpp_tier_cal": "QPP tiers, calibrated"}
PLAIN = {k: v.replace("$", "") for k, v in NAME.items()}
BASELINES = ["cf_k", "cs_thr", "cn_thr", "aps", "dcrt", "cr_abs"]

# reference palette (light mode) - fixed slot order
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "magenta": "#e87ba4",
     "green": "#008300", "violet": "#6250d6", "red": "#e34948"}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
MCOL = {"dcrt_p": C["blue"], "cn_thr": C["orange"], "aps": C["aqua"], "cf_k": C["yellow"], "dcrt_pm": C["violet"],
        "cs_thr": C["red"], "dcrt": C["magenta"], "cr_abs": C["green"]}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "axes.titlesize": 8.5, "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42,
})


def load(tag):
    if (EXP / f"{tag}.parquet").exists():
        return pd.read_parquet(EXP / f"{tag}.parquet")
    files = sorted(EXP.glob(f"{tag}_*.parquet"))
    if not files:
        raise FileNotFoundError(tag)
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def fit_width(lines):
    """Scale a generated tabular to the text width (wide tables in the review layout)."""
    out = []
    for l in lines:
        if l.startswith(r"\begin{tabular}"):
            out.append(r"\resizebox{\linewidth}{!}{%")
        out.append(l)
        if l.startswith(r"\end{tabular}"):
            out[-1] = l + "}"
    return out


def fmt_depth(v, ds):
    """One decimal, two for Quora (whose depths are mostly below five), consistently within a row."""
    return f"{v:.2f}" if ds == "quora" else f"{v:.1f}"


def fmt_pct(v):
    s = f"{v:+.1f}"
    return "0.0" if s in ("-0.0", "+0.0") else s


def nb_test(a, b, test_over_train):
    """Corrected resampled t-test (Nadeau & Bengio, 2003) for paired results over overlapping random splits:
    the variance of the mean difference is inflated by (1/J + n_test/n_train) instead of 1/J."""
    d = np.asarray(a, float) - np.asarray(b, float)
    J = len(d)
    if J < 2 or np.allclose(d, 0):
        return 1.0
    t = d.mean() / np.sqrt((1 / J + test_over_train) * d.var(ddof=1))
    return float(2 * stats.t.sf(abs(t), J - 1))


def test_ratio(sub):
    """n_test / (n_train + n_cal) of a configuration (training capped at 2,500 queries, as in the protocol)."""
    n, nte, nca = sub.n.iloc[0], sub.n_test.iloc[0], sub.n_cal.iloc[0]
    return nte / (min(int(0.4 * n), 2500) + nca)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


# ----------------------------------------------------------------------------- dataset table
def table_datasets():
    rows = []
    for ds in DATASETS:
        corpus = pd.read_parquet(DATA / ds / "corpus.parquet", columns=["text"])
        q = pd.read_parquet(DATA / ds / "queries.parquet")
        qr = pd.read_parquet(DATA / ds / "qrels.parquet")
        row = {"Collection": NICE_DS[ds], "Docs": len(corpus), "Queries": len(q),
               "Rel/q": len(qr) / len(q), "Words/doc": corpus.text.str.split().str.len().mean()}
        for r in RETRIEVERS:
            qids, idx, sc = load_run(ds, r)
            rel, nrel = load_rel(ds, qids, idx)
            row[f"n_{r}"] = ndcg_at(rel.astype(float), ideal_gains(ds, qids), 10).mean()
            row[f"a_{r}"] = ((rel > 0).sum(1) > 0).mean()
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "datasets.csv", index=False)
    lines = [r"\begin{table}[!htbp]", r"\centering",
             r"\caption{Collections and retrievers. nDCG@10 is computed over all judged queries; "
             r"Ans.\ is the fraction of queries with at least one relevant document in the top-100 "
             r"(answerable queries, on which coverage is guaranteed).}",
             r"\label{tab:datasets}", r"\small", r"\setlength{\tabcolsep}{3.2pt}",
             r"\begin{tabular}{lrrrr" + "cc" * len(RETRIEVERS) + "}", r"\toprule",
             r" & & & & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{NICE_R[r]}}}" for r in RETRIEVERS) + r" \\",
             " ".join(rf"\cmidrule(lr){{{6 + 2 * i}-{7 + 2 * i}}}" for i in range(len(RETRIEVERS))),
             r"Collection & Docs & Queries & Rel/q & Words/doc & " +
             " & ".join(["nDCG & Ans."] * len(RETRIEVERS)) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = [r.Collection, f"{r.Docs:,}", f"{r.Queries:,}", f"{r['Rel/q']:.2f}", f"{r['Words/doc']:.0f}"]
        cells += [f"{r[f'n_{x}']:.3f} & {r[f'a_{x}']:.2f}" for x in RETRIEVERS]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "datasets.tex").write_text("\n".join(fit_width(lines)), encoding="utf-8")
    print(df.round(3).to_string())


# ----------------------------------------------------------------------------- main table
def table_main(tag="main", alpha=0.1):
    df = load(tag)
    df = df[df.alpha == alpha]
    piv = df.groupby(["dataset", "retriever", "method"]).agg(cov=("coverage", "mean"), k=("mean_k", "mean"),
                                                             w=("words", "mean")).reset_index()
    lines = [r"\begin{table}[!htbp]", r"\centering",
             rf"\caption{{Mean truncation depth (passages passed on) of conformal rules at $\alpha={alpha}$, "
             r"$\gamma=\mathrm{hit}$, averaged over 100 random splits (50 for Quora); all rules attain the target coverage (Table~\ref{tab:coverage}). "
             r"Bold: smallest depth among rules with a marginal guarantee. "
             r"Win: percentage of splits in which DCRT is shorter than the best baseline of the configuration (chosen in hindsight). "
             r"$^\dagger$/$^\ddagger$: DCRT is significantly shorter than that baseline (corrected resampled $t$-test for "
             r"overlapping splits, Holm-adjusted $p<0.05$/$p<0.001$). "
             r"DCRT-M provides the stronger group-conditional guarantee and is shown for reference.}",
             r"\label{tab:main}", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{ll" + "r" * len(CONF) + "r}", r"\toprule",
             "Collection & Retriever & " + " & ".join(NAME[m] for m in CONF) + r" & Win \\", r"\midrule"]
    tests, cells_all = [], []
    for ds in DATASETS:
        for r in RETRIEVERS:
            sub = df[(df.dataset == ds) & (df.retriever == r)]
            if sub.empty:
                continue
            means = sub.groupby("method").mean_k.mean()
            best_base = means[BASELINES].idxmin()
            a = sub[sub.method == "dcrt_p"].sort_values("seed").mean_k.to_numpy()
            b = sub[sub.method == best_base].sort_values("seed").mean_k.to_numpy()
            tests.append(nb_test(a, b, test_ratio(sub)))
            cells_all.append((ds, r, means, best_base, a.mean() < b.mean(), float(np.mean(a < b))))
    padj = holm(tests)
    wins, rel_best, rel_cfk = 0, [], []
    for (ds, r, means, best_base, better, win), p in zip(cells_all, padj):
        marg = [m for m in CONF if m != "dcrt_pm"]
        best = means[marg].idxmin()
        row = [NICE_DS[ds] if r == RETRIEVERS[0] else "", NICE_R[r]]
        for m in CONF:
            s = fmt_depth(means[m], ds)
            if m == best:
                s = rf"\textbf{{{s}}}"
            if m == "dcrt_p" and better:
                s += r"$^\ddagger$" if p < 0.001 else (r"$^\dagger$" if p < 0.05 else "")
            if m == "dcrt_pm":
                s = rf"\textcolor{{gray}}{{{s}}}"
            row.append(s)
        row.append(f"{100 * win:.0f}")
        lines.append(" & ".join(row) + r" \\")
        if r == RETRIEVERS[-1] and ds != DATASETS[-1]:
            lines.append(r"\addlinespace[2pt]")
        wins += int(best == "dcrt_p")
        rel_best.append(means["dcrt_p"] / means[best_base])
        rel_cfk.append(means["dcrt_p"] / means["cf_k"])
    # summary rows: geometric-mean depth relative to DCRT
    gm = {m: np.exp(np.mean([np.log(c[2][m] / c[2]["dcrt_p"]) for c in cells_all])) for m in CONF}
    lines += [r"\midrule", r"\multicolumn{2}{l}{Rel.\ depth (geo.\ mean, DCRT$=$1)} & " +
              " & ".join(f"{gm[m]:.2f}" for m in CONF) + f" & {100 * np.mean([c[5] for c in cells_all]):.0f}" + r" \\"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "main.tex").write_text("\n".join(fit_width(lines)), encoding="utf-8")
    # across configurations (Demsar, 2006): one-sided Wilcoxon signed-rank test of DCRT against every baseline
    across = {}
    for m in BASELINES:
        x = np.array([c[2]["dcrt_p"] for c in cells_all])
        y = np.array([c[2][m] for c in cells_all])
        across[m] = dict(p=float(wilcoxon(x, y, alternative="less").pvalue), shorter=int((x < y).sum()))
    xb = np.array([c[2]["dcrt_p"] for c in cells_all])
    yb = np.array([c[2][c[3]] for c in cells_all])
    across["best"] = dict(p=float(wilcoxon(xb, yb, alternative="less").pvalue), shorter=int((xb < yb).sum()))
    # most conservative unit of replication: the seven collections (means over retrievers)
    cm = pd.DataFrame([dict(ds=c[0], ours=c[2]["dcrt_p"], best=c[2][c[3]], **{m: c[2][m] for m in BASELINES})
                       for c in cells_all]).groupby("ds").mean()
    across["collections"] = {m: dict(p=float(wilcoxon(cm.ours, cm[m], alternative="less").pvalue),
                                     shorter=int((cm.ours < cm[m]).sum())) for m in BASELINES + ["best"]}
    summ = dict(configs=len(cells_all), wins=wins, mean_red_vs_best=1 - np.mean(rel_best),
                mean_red_vs_cfk=1 - np.mean(rel_cfk), max_red_vs_best=1 - np.min(rel_best),
                min_red_vs_best=1 - np.max(rel_best), n_sig=int(np.sum((padj < 0.05) & np.array([c[4] for c in cells_all]))),
                n_sig001=int(np.sum((padj < 0.001) & np.array([c[4] for c in cells_all]))),
                n_unadj005=int(np.sum((np.array(tests) < 0.05) & np.array([c[4] for c in cells_all]))),
                win_mean=float(np.mean([c[5] for c in cells_all])), win_min=float(np.min([c[5] for c in cells_all])),
                across=across, gm=gm)
    print(summ)
    pd.Series(summ).to_json(TAB / "main_summary.json")
    return summ


def load_tier():
    """QPP-guided depth tiers (uncalibrated and calibrated per tier), main protocol splits; None if not run."""
    try:
        return load("tier")
    except FileNotFoundError:
        return None


def table_coverage(tag="main", alpha=0.1):
    df = load(tag)
    tier = load_tier()
    if tier is not None:
        df = pd.concat([df, tier], ignore_index=True)
    df = df[df.alpha == alpha]
    g = df.groupby(["dataset", "retriever", "method"]).mean(numeric_only=True).reset_index()
    rows = []
    gd = load_groups()
    if tier is not None:  # the tier rules are evaluated on the fixed partitions in their own (main-protocol) run
        gd = tier if gd is None else pd.concat([gd, tier], ignore_index=True)
    if gd is not None:  # unbiased worst-group coverage from the dedicated group experiments
        wg = None
        for p in ("qlen", "s1", "agree"):
            w = worst_group(gd[gd.alpha == alpha], p)
            wg = w if wg is None else wg.merge(w, on=["dataset", "retriever", "method"])
        wg["wg"] = wg[["wg_qlen", "wg_s1", "wg_agree"]].min(axis=1)
        g2 = gd[gd.alpha == alpha].groupby(["dataset", "retriever", "method"]).mean(numeric_only=True).reset_index()
    else:
        wg, g2 = None, None
    LEARNED = ["rlt_uncal", "qr_uncal", "qpp_tier"]
    conf = CONF[:6] + ["qpp_tier_cal"] + CONF[6:]
    for m in HEUR + LEARNED + conf:
        s = g[g.method == m]
        if s.empty and g2 is not None:  # uncalibrated learned RLT: from the group experiment (30 splits)
            s = g2[g2.method == m]
        if s.empty:
            continue
        if wg is not None and m in set(wg.method):
            wc = wg[wg.method == m].wg
        else:
            wc = pd.Series([np.nan])
        rows.append(dict(method=m, cov=s.coverage.mean(), cov_min=s.coverage.min(), cov_max=s.coverage.max(),
                         wgc=wc.mean(), wgc_min=wc.min(), k=s.mean_k.mean(), words=s.words.mean(),
                         below=(s.coverage < 1 - alpha - 0.01).sum()))
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "coverage.csv", index=False)
    lines = [r"\begin{table}[!htbp]", r"\centering",
             rf"\caption{{Coverage and context size over all 28 collection--retriever configurations ($\alpha={alpha}$, "
             r"target coverage $0.90$, $\gamma=\mathrm{hit}$). Coverage: mean, minimum and maximum over configurations "
             r"of the split-averaged test coverage. Worst-group: split-averaged coverage of the worst query-length, "
             r"top-score or agreement tertile, averaged over configurations (and its minimum). "
             r"Learned rules without calibration: the point regressor of CR-RLT and a quantile regressor of $\log\Kst$ "
             r"at level $1-\alpha$ (30 splits), and QPP tiers with depths 20, 30 and 50 for the predicted easy, medium "
             r"and hard thirds of the queries \citep{sinha2026ragqpp}, all on the same features as DCRT. "
             r"QPP tiers, calibrated: a conformal fixed depth within each tier. Depth and words: mean context size.}",
             r"\label{tab:coverage}", r"\small",
             r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{Coverage} & \multicolumn{2}{c}{Worst-group cov.} & & \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
             r"Type & Rule & Mean & Min & Max & Mean & Min & Depth & Words \\", r"\midrule"]
    for _, r in t.iterrows():
        typ = {HEUR[0]: "Heuristic", LEARNED[0]: r"\makecell[l]{Learned\\(uncalibrated)}",
               CONF[0]: "Conformal"}.get(r.method, "")
        if r.method in (CONF[0], LEARNED[0]):
            lines.append(r"\midrule")
        f3 = lambda v: "--" if pd.isna(v) else f"{v:.3f}"  # noqa: E731
        lines.append(f"{typ} & {NAME[r.method]} & {r['cov']:.3f} & {r.cov_min:.3f} & {r.cov_max:.3f} & "
                     f"{f3(r.wgc)} & {f3(r.wgc_min)} & {r.k:.1f} & {r.words:,.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "coverage.tex").write_text("\n".join(fit_width(lines)), encoding="utf-8")
    print(t.round(3).to_string())


def tier_summary(alpha=0.1):
    """Numbers for the text on the QPP-guided depth tiers: coverage of the uncalibrated tiers and depth of the
    calibrated tiers relative to DCRT and DCRT-M (per configuration; across-configuration Wilcoxon tests)."""
    tier = load_tier()
    if tier is None:
        raise FileNotFoundError("tier")
    main = load("main")
    df = pd.concat([main, tier], ignore_index=True)
    df = df[df.alpha == alpha]
    keys = ["dataset", "retriever", "seed"]
    g = df.groupby(["dataset", "retriever", "method"])[["coverage", "mean_k", "words"]].mean().unstack("method")
    cov, k = g["coverage"], g["mean_k"]
    out = {"configs": int(len(k))}
    out["qpp_tier"] = dict(cov_mean=float(cov.qpp_tier.mean()), cov_min=float(cov.qpp_tier.min()),
                           cov_max=float(cov.qpp_tier.max()), below=int((cov.qpp_tier < 1 - alpha - 0.01).sum()),
                           k_mean=float(k.qpp_tier.mean()), longer_than_dcrt=int((k.qpp_tier > k.dcrt_p).sum()),
                           gm_vs_dcrt=float(np.exp(np.mean(np.log(k.qpp_tier / k.dcrt_p)))))
    for ours in ("dcrt_p", "dcrt_pm"):
        x, y = k[ours], k.qpp_tier_cal
        wide = df[df.method.isin([ours, "qpp_tier_cal"])].pivot_table(index=keys, columns="method", values="mean_k")
        out[f"{ours}_vs_tier_cal"] = dict(
            shorter=int((x < y).sum()), mean_red=float(1 - np.mean(x / y)), max_red=float(1 - np.min(x / y)),
            min_red=float(1 - np.max(x / y)), gm=float(np.exp(np.mean(np.log(y / x)))),
            p=float(wilcoxon(x, y, alternative="less").pvalue),
            split_win=float((wide[ours] < wide.qpp_tier_cal).mean()))
    out["qpp_tier_cal"] = dict(cov_mean=float(cov.qpp_tier_cal.mean()), cov_min=float(cov.qpp_tier_cal.min()),
                               k_mean=float(k.qpp_tier_cal.mean()),
                               gm_vs_dcrt=float(np.exp(np.mean(np.log(k.qpp_tier_cal / k.dcrt_p)))),
                               gm_vs_normthr=float(np.exp(np.mean(np.log(k.qpp_tier_cal / k.cn_thr)))))
    per = pd.DataFrame({"cov_tier": cov.qpp_tier, "k_tier": k.qpp_tier, "k_tier_cal": k.qpp_tier_cal,
                        "k_dcrt": k.dcrt_p, "k_dcrt_m": k.dcrt_pm, "k_normthr": k.cn_thr}).round(3)
    per.to_csv(TAB / "tier_per_config.csv")
    (TAB / "tier_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(per.to_string())


# ----------------------------------------------------------------------------- figures
def fig_alpha(tag="main", retriever="bge"):
    df = load(tag)
    df = df[df.retriever == retriever]
    ms = ["cf_k", "aps", "cn_thr", "dcrt_p"]
    fig, axes = plt.subplots(2, 4, figsize=(5.6, 3.5))
    for ax, ds in zip(axes.ravel(), DATASETS):
        s = df[df.dataset == ds].groupby(["method", "alpha"])[["coverage", "mean_k"]].mean().reset_index()
        if s.empty:
            ax.set_visible(False)
            continue
        for m in ms:
            t = s[s.method == m].sort_values("alpha")
            ax.plot(t.mean_k, t.coverage, "-o", color=MCOL[m], ms=3.5, lw=1.5, label=PLAIN[m])
        for a in sorted(df.alpha.unique()):
            ax.axhline(1 - a, color=AXIS, lw=0.8, ls=":")
        ax.set_title(NICE_DS[ds])
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.tick_params(labelsize=7)
    ax = axes.ravel()[-1]
    ax.axis("off")
    h, l = axes.ravel()[0].get_legend_handles_labels()
    ax.legend(h, l, loc="center", fontsize=8, title=f"Retriever: {NICE_R[retriever]}", title_fontsize=8)
    fig.supxlabel("Mean depth (passages)", fontsize=8, color=INK2)
    fig.supylabel("Test coverage", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / f"alpha_tradeoff_{retriever}.pdf"); fig.savefig(FIG / f"alpha_tradeoff_{retriever}.png", dpi=150)
    plt.close(fig)


def load_groups():
    """Fixed-partition coverage experiments: the original rules (groups_*) and CQR-QPP plus the uncalibrated
    learned RLT regressors (groups2_*); both use the same seeds and hence the same splits."""
    parts = []
    for tag in ("groups", "groups2"):
        try:
            parts.append(load(tag))
        except FileNotFoundError:
            pass
    return pd.concat(parts, ignore_index=True) if parts else None


def worst_group(df, name):
    """Per configuration and method: average each group's coverage over splits, then take the worst group."""
    cols = [c for c in df.columns if c.startswith(f"cv_{name}_")]
    g = df.groupby(["dataset", "retriever", "method"])[cols].mean()
    return g.min(axis=1).rename(f"wg_{name}").reset_index()


def fig_groups(tag="groups", alpha=0.1):
    df = load_groups()
    df = df[df.alpha == alpha]
    ms = ["cf_k", "cs_thr", "cn_thr", "aps", "dcrt", "cr_abs", "dcrt_p", "dcrt_pm"]
    parts = {"wg_qlen": "Query length", "wg_s1": "Top score", "wg_agree": "Agreement"}
    g = None
    for p in ("qlen", "s1", "agree"):
        w = worst_group(df, p)
        g = w if g is None else g.merge(w, on=["dataset", "retriever", "method"])
    g.to_csv(TAB / "worst_group.csv", index=False)
    print(g.groupby("method")[list(parts)].agg(["mean", "min"]).round(3).to_string())
    if "cv_group_0" in df.columns:  # CQADupStack forums
        fg = worst_group(df[df.dataset == "cqadupstack"], "group")
        print("CQADupStack worst forum (split-averaged):\n", fg.pivot(index="retriever", columns="method",
                                                                       values="wg_group").round(3).to_string())
        fg.to_csv(TAB / "forum.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(5.6, 2.5), sharey=True)
    for ax, (col, title) in zip(axes, parts.items()):
        vals = [g[g.method == m][col].to_numpy() for m in ms]
        pos = np.arange(len(ms))
        for i, (m, v) in enumerate(zip(ms, vals)):
            ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.18, 0.18, len(v)), v, s=8,
                       color=MCOL[m], alpha=0.55, linewidths=0)
            ax.plot([i - 0.3, i + 0.3], [np.mean(v)] * 2, color=INK, lw=1.5)
        ax.axhline(1 - alpha, color=INK2, lw=0.8, ls="--")
        ax.set_xticks(pos)
        ax.set_xticklabels([PLAIN[m] for m in ms], rotation=35, ha="right", fontsize=7)
        ax.set_title(f"Worst {title.lower()} tertile")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Worst-group coverage")
    fig.tight_layout()
    fig.savefig(FIG / "worst_group.pdf"); fig.savefig(FIG / "worst_group.png", dpi=150)
    plt.close(fig)


def fig_pdiff(tag="main", alpha=0.1):
    """Coverage and depth per predicted-difficulty group (easy / medium / hard), averaged over configurations."""
    df = load(tag)
    df = df[(df.alpha == alpha)].dropna(subset=["cov_pd0"])
    ms = ["cf_k", "cs_thr", "cn_thr", "aps", "dcrt", "cr_abs", "dcrt_p", "dcrt_pm"]
    g = df.groupby(["dataset", "retriever", "method"])[[f"cov_pd{b}" for b in range(3)] +
                                                       [f"k_pd{b}" for b in range(3)]].mean().reset_index()
    rows = []
    for m in ms:
        s = g[g.method == m]
        rows.append([m] + [s[f"cov_pd{b}"].mean() for b in range(3)] + [s[f"k_pd{b}"].mean() for b in range(3)] +
                    [s["cov_pd2"].min(), s[[f"cov_pd{b}" for b in range(3)]].min(axis=1).min()])
    t = pd.DataFrame(rows, columns=["method", "cov_easy", "cov_mid", "cov_hard", "k_easy", "k_mid", "k_hard",
                                    "cov_hard_min", "cov_anygroup_min"])
    t.to_csv(TAB / "pdiff.csv", index=False)
    print(t.round(3).to_string())
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.7))
    w = 0.8 / len(ms)
    labels = ["Easy", "Medium", "Hard"]
    for i, m in enumerate(ms):
        x = np.arange(3) + (i - (len(ms) - 1) / 2) * w
        axes[0].bar(x, t.loc[i, ["cov_easy", "cov_mid", "cov_hard"]], width=w * 0.92, color=MCOL[m], label=PLAIN[m])
        axes[1].bar(x, t.loc[i, ["k_easy", "k_mid", "k_hard"]], width=w * 0.92, color=MCOL[m])
    axes[0].axhline(1 - alpha, color=INK, lw=0.9, ls="--")
    axes[0].set_ylim(0.6, 1.0)
    axes[0].set_ylabel("Test coverage")
    axes[1].set_ylabel("Mean depth (passages)")
    for ax in axes:
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{l}\n(predicted)" for l in labels])
        ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=(len(ms) + 1) // 2 if len(ms) > 7 else len(ms), fontsize=7,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(FIG / "pdiff.pdf"); fig.savefig(FIG / "pdiff.png", dpi=150)
    plt.close(fig)
    return t


def fig_ncal(tag="ncal"):
    df = load(tag)
    ms = ["cf_k", "cn_thr", "dcrt_p", "dcrt_pm"]
    s = df.groupby(["n_cal", "method"]).agg(cov_sd=("coverage", "std"), cov=("coverage", "mean"),
                                           k=("mean_k", "mean")).reset_index()
    # normalise depth per configuration by DCRT at the largest calibration size
    ref = df[(df.method == "dcrt_p") & (df.n_cal == df.n_cal.max())].groupby(["dataset", "retriever"]).mean_k.mean()
    df = df.join(ref.rename("ref"), on=["dataset", "retriever"])
    df["k_rel"] = df.mean_k / df.ref
    s2 = df.groupby(["n_cal", "method"]).k_rel.mean().reset_index()
    sd = df.groupby(["dataset", "retriever", "n_cal", "method"]).coverage.std().reset_index().groupby(
        ["n_cal", "method"]).coverage.mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(5.6, 2.3))
    for m in ms:
        t = s[s.method == m]
        axes[0].plot(t.n_cal, t["cov"], "-o", ms=3.5, color=MCOL[m], label=PLAIN[m], lw=1.5)
        t2 = sd[sd.method == m]
        axes[1].plot(t2.n_cal, t2.coverage, "-o", ms=3.5, color=MCOL[m], lw=1.5)
        t3 = s2[s2.method == m]
        axes[2].plot(t3.n_cal, t3.k_rel, "-o", ms=3.5, color=MCOL[m], lw=1.5)
    axes[0].axhline(0.9, color=INK2, lw=0.8, ls="--")
    axes[0].set_ylabel("Mean test coverage")
    axes[1].set_ylabel("Std. of coverage over splits")
    axes[2].set_ylabel(f"Depth relative to DCRT ($n$={df.n_cal.max()})")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Calibration queries $n$")
        ax.set_xticks(sorted(df.n_cal.unique()))
        ax.set_xticklabels([str(x) for x in sorted(df.n_cal.unique())])
        ax.minorticks_off()
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "calibration_size.pdf"); fig.savefig(FIG / "calibration_size.png", dpi=150)
    plt.close(fig)


def table_ablation(tag="ablation", alpha=0.1):
    df = load(tag)
    df = df[df.alpha == alpha]
    try:  # single-retriever signals (run_experiments.py --featset single), restricted to the ablation's seeds
        sg = load("single")
        sg = sg[(sg.alpha == alpha) & (sg.method == "dcrt_p") & sg.retriever.isin(RETRIEVERS)]
        nseed = df.groupby("dataset").seed.max() + 1
        sg = sg[sg.seed < sg.dataset.map(nseed)].assign(method="dcrt_p_single")
        df = pd.concat([df, sg], ignore_index=True)
    except FileNotFoundError:
        pass
    order = ["dcrt_p", "dcrtp_no_pre", "dcrtp_no_score", "dcrtp_no_coh", "dcrtp_no_agree", "dcrt_p_single", "dcrt_p0",
             "dcrt_p_ext", "dcrt_p_free", "dcrt_p_rel", "cn_thr"]
    label = {"dcrt_p": "DCRT (full)", "dcrtp_no_pre": "-- pre-retrieval QPP", "dcrtp_no_score": "-- score-based QPP",
             "dcrtp_no_coh": "-- coherence", "dcrtp_no_agree": "-- cross-retriever agreement",
             "dcrt_p_single": "Single-retriever signals only$^\\ast$",
             "dcrt_p0": "-- all query-level features",
             "dcrt_p_ext": "Extended query features (79)", "dcrt_p_free": "No monotonicity constraints",
             "dcrt_p_rel": "Relevance instead of stopping-depth target", "cn_thr": "Norm-thr (reference)"}
    g = df.groupby(["dataset", "retriever", "method"]).agg(k=("mean_k", "mean"), cov=("coverage", "mean")).reset_index()
    ref = g[g.method == "dcrt_p"].set_index(["dataset", "retriever"]).k
    g = g.join(ref.rename("ref"), on=["dataset", "retriever"])
    g["delta"] = (g.k / g.ref - 1) * 100
    rets = sorted(g.retriever.unique(), key=RETRIEVERS.index)
    lines = [r"\begin{table}[!htbp]", r"\centering",
             rf"\caption{{Ablation of DCRT ($\alpha={alpha}$, $\gamma=\mathrm{{hit}}$): change in mean depth (\%) relative to the "
             r"full model, averaged over the seven collections (negative is better; 20 random splits per configuration, 10 for "
             r"Quora, so values can differ slightly from those of Tables~\ref{tab:main} and~\ref{tab:single}); all variants "
             r"remain valid. Last column: number of the 28 configurations (7 collections $\times$ 4 retrievers) in which the variant is longer than DCRT. "
             r"$^\ast$Only signals that the pipeline computes anyway: no agreement features, and no coherence features "
             r"for BM25; for the hybrid retriever, agreement between its two component lists (Section~\ref{sec:single}).}",
             r"\label{tab:ablation}", r"\small",
             r"\begin{tabular}{l" + "r" * len(rets) + "r}", r"\toprule",
             "Variant & " + " & ".join(NICE_R[r] for r in rets) + r" & Worse \\", r"\midrule"]
    for m in order:
        s = g[g.method == m]
        if s.empty:
            continue
        cells = [fmt_pct(s[s.retriever == r].delta.mean()) if m != "dcrt_p" else "--" for r in rets]
        worse = (s.delta > 0).sum() if m != "dcrt_p" else 0
        n = len(s)
        lines.append(f"{label[m]} & " + " & ".join(cells) + (f" & {worse}/{n}" if m != "dcrt_p" else " & --") + r" \\")
        if m in ("dcrt_p", "dcrt_p0"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "ablation.tex").write_text("\n".join(fit_width(lines)), encoding="utf-8")
    print(g.groupby(["method", "retriever"]).delta.mean().unstack().round(1).to_string())
    print(g.groupby("method")["cov"].mean().round(3).to_string())


def table_gamma(tag="gamma05", alpha=0.1):
    df = load(tag)
    df = df[df.alpha == alpha]
    ms = ["cf_k", "cs_thr", "cn_thr", "aps", "dcrt", "dcrt_p"]
    g = df.groupby(["dataset", "method"]).agg(k=("mean_k", "mean"), cov=("coverage", "mean")).reset_index()
    lines = [r"\begin{table}[!htbp]", r"\centering",
             rf"\caption{{Recall target $\gamma=0.5$ (at least half of the relevant documents in the pool), $\alpha={alpha}$: "
             r"mean depth averaged over the four retrievers, and mean coverage over all configurations.}",
             r"\label{tab:gamma}", r"\small",
             r"\begin{tabular}{l" + "r" * len(ms) + "}", r"\toprule",
             "Collection & " + " & ".join(NAME[m] for m in ms) + r" \\", r"\midrule"]
    for ds in DATASETS:
        s = g[g.dataset == ds].set_index("method")
        if s.empty:
            continue
        best = s.loc[ms].k.idxmin()
        lines.append(NICE_DS[ds] + " & " + " & ".join(
            (rf"\textbf{{{s.loc[m].k:.1f}}}" if m == best else f"{s.loc[m].k:.1f}") for m in ms) + r" \\")
    cov = df.groupby("method").coverage.mean()
    lines += [r"\midrule", "Coverage & " + " & ".join(f"{cov[m]:.3f}" for m in ms) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "gamma.tex").write_text("\n".join(lines), encoding="utf-8")
    print(g.pivot(index="dataset", columns="method", values="k").round(1).to_string())


def table_crc(tag="crc", alpha=0.1):
    df = load(tag)
    try:  # DCRT-CRC with the evidence-share conformity function (same seeds, hence the same splits)
        df = pd.concat([df, load("crcm")], ignore_index=True)
    except FileNotFoundError:
        pass
    df = df[df.alpha == alpha]
    ms = [m for m in ["fixed_crc", "thr_crc", "nthr_crc", "dcrt_p_crc", "dcrt_p_crc_m"] if m in set(df.method)]
    g = df.groupby(["dataset", "method"]).agg(k=("mean_k", "mean"), loss=("recall_loss", "mean")).reset_index()
    cfg = df.groupby(["dataset", "retriever", "method"]).mean_k.mean().unstack()
    if "dcrt_p_crc_m" in cfg:
        base = cfg[["fixed_crc", "thr_crc", "nthr_crc"]]
        print("DCRT-CRC (share) shortest in", int((cfg.dcrt_p_crc_m < base.min(axis=1)).sum()), "of", len(cfg),
              "; mean reduction vs best baseline", float(1 - (cfg.dcrt_p_crc_m / base.min(axis=1)).mean()),
              "; vs stopping-depth version", float(1 - (cfg.dcrt_p_crc_m / cfg.dcrt_p_crc).mean()))
        print("stopping-depth version shortest in", int((cfg.dcrt_p_crc < base.min(axis=1)).sum()),
              "; mean reduction", float(1 - (cfg.dcrt_p_crc / base.min(axis=1)).mean()))
    lines = [r"\begin{table}[!htbp]", r"\centering",
             rf"\caption{{Conformal risk control of the expected fraction of missed evidence ($\alpha={alpha}$): mean depth "
             r"averaged over retrievers; last two rows: mean and maximum over all configurations of the realised "
             r"expected recall loss (target $\le 0.10$). DCRT-CRC uses the estimated evidence share $\widehat m(k\mid x)$ "
             r"as conformity function (Corollary~\ref{cor:crc}); the ablation in the preceding column (gray) uses the "
             r"stopping-depth pmf for $\gamma=1$ instead. Bold: smallest depth among the other rules.}",
             r"\label{tab:crc}", r"\small",
             r"\begin{tabular}{l" + "r" * len(ms) + "}", r"\toprule",
             "Collection & " + " & ".join(NAME[m] for m in ms) + r" \\", r"\midrule"]
    for ds in DATASETS:
        s = g[g.dataset == ds].set_index("method")
        if s.empty:
            continue
        best = s.loc[[m for m in ms if m != "dcrt_p_crc"]].k.idxmin()  # the gamma=1 variant is an ablation (gray)

        def cell(m):
            v = f"{s.loc[m].k:.1f}"
            if m == "dcrt_p_crc":
                return rf"\textcolor{{gray}}{{{v}}}"
            return rf"\textbf{{{v}}}" if m == best else v
        lines.append(NICE_DS[ds] + " & " + " & ".join(cell(m) for m in ms) + r" \\")
    loss = df.groupby("method").recall_loss.mean()
    lmax = df.groupby(["dataset", "retriever", "method"]).recall_loss.mean().groupby("method").max()
    lines[lines.index(r"\begin{tabular}{l" + "r" * len(ms) + "}") + 2] = (
        "Collection & " + " & ".join(NAME[m].replace(" (stopping depth)", r" ($\gamma{=}1$ pmf)") for m in ms) + r" \\")
    lines += [r"\midrule", "Recall loss (mean) & " + " & ".join(f"{loss[m]:.3f}" for m in ms) + r" \\",
              "Recall loss (max) & " + " & ".join(f"{lmax[m]:.3f}" for m in ms) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "crc.tex").write_text("\n".join(fit_width(lines)), encoding="utf-8")
    print(g.pivot(index="dataset", columns="method", values="k").round(1).to_string())
    print(loss.round(4).to_string())


def table_transfer(alpha=0.1):
    df = pd.read_parquet(EXP / "transfer.parquet")
    g = df.groupby(["ncal", "method"]).agg(cov=("coverage", "mean"), k=("mean_k", "mean")).reset_index()
    main = load("main")
    main = main[(main.alpha == alpha) & (main.method == "dcrt_p")].groupby(["dataset", "retriever"]).mean_k.mean()
    ms = ["cf_k", "aps", "cn_thr", "dcrt_transfer"]
    lab = {"cf_k": "CF-$k$", "aps": "APS", "cn_thr": "Norm-thr", "dcrt_transfer": "DCRT (transferred)"}
    lines = [r"\begin{table}[!htbp]", r"\centering",
             rf"\caption{{Cross-domain transfer ($\alpha={alpha}$): the DCRT model is trained on the six other collections "
             r"and only $n$ in-domain queries are used for calibration. Mean coverage and mean depth over 28 "
             r"configurations and 50 calibration draws. In-domain DCRT (Table~\ref{tab:main}) has a mean depth of "
             + f"{main.mean():.1f}" + r".}", r"\label{tab:transfer}", r"\small",
             r"\begin{tabular}{l" + "rr" * len(ms) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{lab[m]}}}" for m in ms) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(ms))),
             "$n$ & " + " & ".join(["Cov. & Depth"] * len(ms)) + r" \\", r"\midrule"]
    for n in sorted(g.ncal.unique()):
        s = g[g.ncal == n].set_index("method")
        lines.append(f"{n} & " + " & ".join(f"{s.loc[m]['cov']:.3f} & {s.loc[m].k:.1f}" for m in ms) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "transfer.tex").write_text("\n".join(lines), encoding="utf-8")
    print(g.pivot(index="ncal", columns="method", values=["cov", "k"]).round(3).to_string())


def table_gteq(alpha=0.1):
    """Robustness to strong LLM-based retrievers (gte-Qwen2-1.5B-instruct and Qwen3-Embedding-8B)."""
    import json
    eff = pd.read_csv(ROOT / "results" / "first_stage_effectiveness.csv")
    ms = ["cf_k", "cs_thr", "cn_thr", "aps", "dcrt", "cr_abs", "dcrt_p", "dcrt_pm"]
    long_name = {"gteq": "gte-Qwen2-1.5B-instruct", "q3e": "Qwen3-Embedding-8B"}
    rets = []
    for r in STRONG:
        try:
            d = load(r)
            rets.append((r, d[d.alpha == alpha]))
        except FileNotFoundError:
            continue
    ncol = 2 + len(ms) + 2
    lines = [r"\begin{table}[!htbp]", r"\centering",
             rf"\caption{{Robustness to strong LLM-based retrievers: mean truncation depth with gte-Qwen2-1.5B-instruct and "
             rf"Qwen3-Embedding-8B ($\alpha={alpha}$, $\gamma=\mathrm{{hit}}$; 100 splits, 50 for Quora). Bold: smallest "
             r"depth among rules with a marginal guarantee; $^\dagger$/$^\ddagger$: DCRT significantly shorter than the best "
             r"baseline (corrected resampled $t$-test, Holm-adjusted over the 14 configurations, $p<0.05$/$p<0.001$). Win: "
             r"percentage of splits in which DCRT is shorter than the best baseline. Last column: mean coverage of DCRT.}",
             r"\label{tab:gteq}", r"\small",
             r"\begin{tabular}{lr" + "r" * len(ms) + "rr}", r"\toprule",
             "Collection & nDCG@10 & " + " & ".join(NAME[m] for m in ms) + r" & Win & Cov. \\"]
    pv, cells = [], []
    for r, df in rets:
        for ds in DATASETS:
            s = df[df.dataset == ds]
            if s.empty:
                continue
            means = s.groupby("method").mean_k.mean()
            bb = means[BASELINES].idxmin()
            a = s[s.method == "dcrt_p"].sort_values("seed").mean_k.to_numpy()
            b = s[s.method == bb].sort_values("seed").mean_k.to_numpy()
            pv.append(nb_test(a, b, test_ratio(s)))
            cells.append((r, ds, means, s[s.method == "dcrt_p"].coverage.mean(), float(np.mean(a < b))))
    padj = holm(pv)
    summary = {}
    for r, _ in rets:
        sel = [i for i, c in enumerate(cells) if c[0] == r]
        xd = np.array([cells[i][2]["dcrt_p"] for i in sel])
        xb = np.array([cells[i][2][BASELINES].min() for i in sel])
        red = 1 - xd / xb
        e = eff[eff.retriever == r].set_index("dataset")
        summary[r] = dict(n=len(sel), shortest=int((xd < xb).sum()), red_mean=float(red.mean()),
                          red_min=float(red.min()), red_max=float(red.max()),
                          wilcoxon_p=float(wilcoxon(xd, xb, alternative="less").pvalue),
                          win_mean=float(np.mean([cells[i][4] for i in sel])),
                          win_min=float(np.min([cells[i][4] for i in sel])),
                          win_max=float(np.max([cells[i][4] for i in sel])),
                          sig=[cells[i][1] for i in sel if padj[i] < 0.05 and xd[sel.index(i)] < xb[sel.index(i)]],
                          cov_min=float(np.min([cells[i][3] for i in sel])),
                          red_by_ds={cells[i][1]: float(red[j]) for j, i in enumerate(sel)},
                          ndcg={d: float(e.loc[d, "ndcg10"]) for d in e.index if d in DATASETS},
                          depth_dcrt_mean=float(xd.mean()))
    if len(cells) > 1:
        xd = np.array([c[2]["dcrt_p"] for c in cells])
        xb = np.array([c[2][BASELINES].min() for c in cells])
        summary["all"] = dict(n=len(cells), shortest=int((xd < xb).sum()), red_mean=float(np.mean(1 - xd / xb)),
                              wilcoxon_p=float(wilcoxon(xd, xb, alternative="less").pvalue))
    print("strong retrievers:", json.dumps(summary, indent=1))
    (TAB / "gteq_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    current = None
    for (r, ds, means, cov, win), p in zip(cells, padj):
        if r != current:
            current = r
            lines += [r"\midrule", rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{{long_name[r]}}}}} \\"]
        e = eff[eff.retriever == r].set_index("dataset")
        best = means[[m for m in ms if m != "dcrt_pm"]].idxmin()
        row = [NICE_DS[ds], f"{e.loc[ds, 'ndcg10']:.3f}" if ds in e.index else "--"]
        for m in ms:
            v = fmt_depth(means[m], ds)
            if m == best:
                v = rf"\textbf{{{v}}}"
            if m == "dcrt_p" and best == "dcrt_p":
                v += r"$^\ddagger$" if p < 0.001 else (r"$^\dagger$" if p < 0.05 else "")
            if m == "dcrt_pm":
                v = rf"\textcolor{{gray}}{{{v}}}"
            row.append(v)
        row += [f"{100 * win:.0f}", f"{cov:.3f}"]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "gteq.tex").write_text("\n".join(fit_width(lines)), encoding="utf-8")


def table_importance():
    """Gain share of each feature group in the DCRT model (fitted on 70% of the queries, seed 0)."""
    import dcrt as D
    from run_experiments import COMPACT, COMPACT_GROUPS, load_config
    rows = []
    for ds in DATASETS:
        for r in RETRIEVERS:
            try:
                X, S, K, CW, parts, meta, rr, nr = load_config(ds, r, "hit")
            except FileNotFoundError:
                continue
            cc = [i for i, c in enumerate(meta["cols"]) if c in COMPACT]
            names = [meta["cols"][i] for i in cc] + [f"rank{j}" for j, _ in D.MONO_RANK]
            perm = np.random.default_rng(0).permutation(len(K))
            n = int(0.7 * len(K))
            sp = D.Split(X, S, K, perm[:n], perm[n:n + 1], perm[n + 1:n + 2])
            rm = D.RelModel(sp, rr, 0, cols=cc)
            gain = rm.model.booster_.feature_importance("gain")
            gain = gain / gain.sum()
            share = {g: sum(gain[i] for i, nm in enumerate(names) if nm in cols) for g, cols in COMPACT_GROUPS.items()}
            share["rank"] = sum(gain[i] for i, nm in enumerate(names) if nm.startswith("rank"))
            top = sorted(zip(names, gain), key=lambda x: -x[1])[:5]
            rows.append(dict(dataset=ds, retriever=r, **share, top=", ".join(f"{a}:{b:.2f}" for a, b in top)))
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "importance.csv", index=False)
    print(df.round(3).to_string())
    g = df.groupby("retriever")[["pre", "score", "coh", "agree", "rank"]].mean().loc[
        [r for r in RETRIEVERS if r in df.retriever.unique()]]
    lab = {"pre": "Pre-retrieval QPP", "score": "Score-based QPP", "coh": "Coherence", "agree": "Agreement",
           "rank": "Rank-level features"}
    lines = [r"\begin{table}[!htbp]", r"\centering",
             r"\caption{Share of the total split gain of the DCRT model attributed to each feature group "
             r"(averaged over the seven collections).}", r"\label{tab:importance}", r"\small",
             r"\begin{tabular}{l" + "r" * len(g) + "}", r"\toprule",
             "Feature group & " + " & ".join(NICE_R[r] for r in g.index) + r" \\", r"\midrule"]
    for col in ["rank", "score", "agree", "coh", "pre"]:
        lines.append(lab[col] + " & " + " & ".join(f"{100 * g.loc[r, col]:.1f}\\%" for r in g.index) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "importance.tex").write_text("\n".join(lines), encoding="utf-8")


def table_single(alpha=0.1):
    """DCRT and the learned baselines restricted to the signals of a single-retriever pipeline."""
    sg = load("single")
    sg = sg[sg.alpha == alpha]
    refs = [load("main")]
    for r in STRONG:
        try:
            refs.append(load(r))
        except FileNotFoundError:
            pass
    ref = pd.concat(refs, ignore_index=True)
    ref = ref[ref.alpha == alpha]
    nonlearned = ["cf_k", "cs_thr", "cn_thr", "aps"]
    rets = [r for r in RETRIEVERS + STRONG if r in set(sg.retriever)]
    rows, pv, keys = [], [], []
    for (ds, r), s in sg.groupby(["dataset", "retriever"]):
        f = ref[(ref.dataset == ds) & (ref.retriever == r)]
        if f.empty:  # main experiment of this configuration not run yet
            continue
        means = f[f.method.isin(nonlearned + ["dcrt_p"])].groupby("method").mean_k.mean()
        ms = s.groupby("method").mean_k.mean()
        cand = {m: means[m] for m in nonlearned}
        cand.update({"dcrt_s": ms["dcrt"], "cr_abs_s": ms["cr_abs"]})
        bb = min(cand, key=cand.get)
        a = s[s.method == "dcrt_p"].sort_values("seed").mean_k.to_numpy()
        src = s if bb.endswith("_s") else f
        b = src[src.method == bb.replace("_s", "")].sort_values("seed").mean_k.to_numpy()
        pv.append(nb_test(a, b, test_ratio(s)))
        keys.append((ds, r))
        rows.append(dict(dataset=ds, retriever=r, cn_thr=means["cn_thr"], cqr=ms["dcrt"], crrlt=ms["cr_abs"],
                         dcrt=ms["dcrt_p"], dcrt_m=ms["dcrt_pm"], dcrt_multi=means["dcrt_p"], best=cand[bb], best_name=bb,
                         win=float(np.mean(a < b)), cov=s[s.method == "dcrt_p"].coverage.mean(),
                         cov_m=s[s.method == "dcrt_pm"].coverage.mean()))
    t = pd.DataFrame(rows)
    t["padj"] = holm(pv)
    t["shortest"] = t.dcrt < t.best
    t["red"] = 1 - t.dcrt / t.best
    t["sig"] = t.shortest & (t.padj < 0.05)
    t.to_csv(TAB / "single.csv", index=False)
    lines = [r"\begin{table}[!htbp]", r"\centering",
             rf"\caption{{Single-retriever DCRT ($\alpha={alpha}$, $\gamma=\mathrm{{hit}}$; 100 splits, 50 for Quora): mean depth "
             r"averaged over the seven collections when DCRT and the learned baselines (CQR-QPP, CR-RLT) use only signals "
             r"that the retrieval pipeline computes anyway (no other retriever is run). DCRT (all) is the default "
             r"multi-retriever feature set of Tables~\ref{tab:main} and~\ref{tab:gteq}. Signals: scores and term statistics for BM25; in addition, "
             r"the retriever's own embeddings for the dense and the two LLM-based retrievers; for the hybrid retriever, BGE embeddings "
             r"and the agreement between its BM25 and BGE components. Shortest: configurations in which single-retriever DCRT "
             r"is shorter than every baseline (CF-$k$, Score-thr, Norm-thr, APS and the single-retriever learned "
             r"baselines); Red.: mean reduction relative to the best of them; Win: percentage of splits in which it is "
             r"shorter than that baseline.}", r"\label{tab:single}", r"\small",
             r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r"Retriever & Norm-thr & CQR-QPP & CR-RLT & DCRT & DCRT (all) & Shortest & Red. & Win & Cov. \\",
             r"\midrule"]
    for r in rets:
        s = t[t.retriever == r]
        lines.append(f"{NICE_R[r]} & {s.cn_thr.mean():.1f} & {s.cqr.mean():.1f} & {s.crrlt.mean():.1f} & "
                     f"\\textbf{{{s.dcrt.mean():.1f}}} & {s.dcrt_multi.mean():.1f} & {int(s.shortest.sum())}/{len(s)} & "
                     f"{100 * s.red.mean():.1f}\\% & {100 * s.win.mean():.0f} & {s['cov'].mean():.3f} \\\\")
    lines += [r"\midrule", f"All & {t.cn_thr.mean():.1f} & {t.cqr.mean():.1f} & {t.crrlt.mean():.1f} & "
              f"\\textbf{{{t.dcrt.mean():.1f}}} & {t.dcrt_multi.mean():.1f} & {int(t.shortest.sum())}/{len(t)} & "
              f"{100 * t.red.mean():.1f}\\% & {100 * t.win.mean():.0f} & {t['cov'].mean():.3f} \\\\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "single.tex").write_text("\n".join(fit_width(lines)), encoding="utf-8")
    print(t.round(3).to_string())
    print("single: shortest", int(t.shortest.sum()), "/", len(t), "sig (NB, Holm)", int(t.sig.sum()),
          "mean red", t.red.mean(), "rel. to multi", (t.dcrt / t.dcrt_multi - 1).groupby(t.retriever).mean().to_dict(),
          "vs Norm-thr", (1 - t.dcrt / t.cn_thr).groupby(t.retriever).mean().to_dict(),
          "DCRT-M single cov", t.cov_m.mean())


def table_unans(alpha=0.1):
    """Context size on unanswerable queries and expected context size over all queries."""
    df = load("unans")
    ms = ["fixed_10", "cf_k", "cs_thr", "cn_thr", "aps", "dcrt", "cr_abs", "dcrt_p", "dcrt_pm"]
    g = df.groupby(["dataset", "retriever", "method"]).mean(numeric_only=True).reset_index()
    g["k_all"] = g.p_ans * g.k_ans + (1 - g.p_ans) * g.k_unans.fillna(0)
    g["w_all"] = g.p_ans * g.w_ans + (1 - g.p_ans) * g.w_unans.fillna(0)
    ref = g[g.method == "dcrt_p"].set_index(["dataset", "retriever"])
    g = g.join(ref[["k_all", "k_ans"]].rename(columns={"k_all": "ref_all", "k_ans": "ref_ans"}), on=["dataset", "retriever"])
    has_u = g.p_ans < 1
    rows = []
    for m in ms:
        s = g[g.method == m]
        su = s[s.n_unans >= 10]  # every configuration has at least 12 unanswerable queries
        rows.append(dict(method=m, k_ans=s.k_ans.mean(), k_unans=su.k_unans.mean(), at_n=su.unans_at_N.mean(),
                         k_all=s.k_all.mean(), w_all=s.w_all.mean(), rel_all=np.exp(np.log(s.k_all / s.ref_all).mean()),
                         rel_ans=np.exp(np.log(s.k_ans / s.ref_ans).mean())))
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "unans.csv", index=False)
    cfg = g.pivot_table(index=["dataset", "retriever"], columns="method", values="k_all")
    base = cfg[["cf_k", "cs_thr", "cn_thr", "aps", "dcrt", "cr_abs"]]
    print("all-query depth: DCRT shortest in", int((cfg.dcrt_p < base.min(axis=1)).sum()), "of", len(cfg),
          "; mean reduction vs best", float(1 - (cfg.dcrt_p / base.min(axis=1)).mean()),
          "; vs Norm-thr", float(1 - (cfg.dcrt_p / cfg.cn_thr).mean()))
    frac_u = 1 - g[g.method == "dcrt_p"].p_ans
    lines = [r"\begin{table}[!htbp]", r"\centering",
             rf"\caption{{Context size including unanswerable queries ($\alpha={alpha}$; 30 splits, 15 for Quora). The rules are "
             r"trained and calibrated on answerable queries as before and applied to every query, since answerability is "
             r"unknown at deployment. Unanswerable: mean depth on queries without a relevant document in the top-100 "
             r"(" + f"{100 * frac_u.mean():.1f}" + r"\% of the queries on average; every configuration has at least "
             + f"{int(g[g.method == 'dcrt_p'].n_unans.min())}" + r"), and fraction of them that receive the "
             r"full list ($\hat T=N$). All columns are averaged over the same 28 configurations, so a constant-depth rule "
             r"has the same depth in every column. All queries: expected depth and words over the full query distribution; "
             r"Rel.: geometric-mean ratio to DCRT.}", r"\label{tab:unans}", r"\small",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & Answerable & \multicolumn{2}{c}{Unanswerable} & \multicolumn{3}{c}{All queries} \\",
             r"\cmidrule(lr){2-2}\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
             r"Rule & Depth & Depth & $\hat T{=}N$ & Depth & Words & Rel. \\", r"\midrule"]
    for _, r in t.iterrows():
        if r.method == "cf_k":
            lines.append(r"\midrule")
        lines.append(f"{NAME[r.method]} & {r.k_ans:.1f} & {r.k_unans:.1f} & {r.at_n:.2f} & {r.k_all:.1f} & "
                     f"{r.w_all:,.0f} & {r.rel_all:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "unans.tex").write_text("\n".join(lines), encoding="utf-8")
    print(t.round(3).to_string())


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"datasets": table_datasets, "main": lambda: (table_main(), table_coverage()),
           "groups": fig_groups, "pdiff": fig_pdiff, "alpha": lambda: [fig_alpha(r=r) if False else fig_alpha("main", r) for r in RETRIEVERS],
           "ncal": fig_ncal, "ablation": table_ablation, "gamma": table_gamma, "crc": table_crc,
           "transfer": table_transfer, "importance": table_importance, "gteq": table_gteq,
           "single": table_single, "unans": table_unans, "tier": tier_summary}
    for k, f in fns.items():
        if what in (k, "all"):
            try:
                f()
            except FileNotFoundError as e:
                print("skip", k, e)

