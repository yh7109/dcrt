"""Tables for the end-to-end RAG study (results/rag/*.parquet -> outputs/tables/rag_*.tex)."""
import sys

import numpy as np
import pandas as pd

from analyze import NAME, TAB, fit_width
from common import ROOT, NICE_R

RAG = ROOT / "results" / "rag"
ORDER = ["no_retrieval", "fixed_5", "fixed_10", "fixed_20", "cf_k", "cn_thr", "aps", "dcrt_p", "dcrt_pm", "cn_thr_f5", "dcrt_p_f5",
         "dcrt_pm_f5", "oracle"]
LAB = dict(NAME, no_retrieval="No retrieval", oracle="Oracle evidence", cn_thr_f5=r"Norm-thr, min.\ 5",
           dcrt_p_f5=r"DCRT, min.\ 5", dcrt_pm_f5=r"DCRT-M, min.\ 5")
MODELS = {"qwen3.5-9b": "Qwen3.5-9B", "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B"}


def paired_boot(df, model, a, b, metric, reps=2000):
    """Bootstrap CI of the mean per-query difference metric(a) - metric(b), pairing on (seed, query)."""
    x = df[(df.model == model) & (df.method == a)].set_index(["seed", "qid"])[metric]
    y = df[(df.model == model) & (df.method == b)].set_index(["seed", "qid"])[metric]
    d = (x - y.reindex(x.index)).to_numpy()
    rng = np.random.default_rng(0)
    bs = [rng.choice(d, len(d)).mean() for _ in range(reps)]
    return d.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def table(files, task, label, caption):
    df = pd.concat([pd.read_parquet(RAG / f) for f in files], ignore_index=True)
    metrics = ["acc", "nei"] if task == "verify" else ["em", "f1", "acc"]
    mnames = {"acc": "Acc.", "em": "EM", "f1": "F1", "nei": "NEI"}
    no_bold = {"nei"}
    models = [m for m in MODELS if m in set(df.model)]
    rets = list(dict.fromkeys(df.retriever))
    lines = [r"\begin{table}[!htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\small",
             r"\begin{tabular}{" + ("ll" if len(rets) > 1 else "l") + "rrr" +
             "".join("r" * len(metrics) for _ in models) + "}", r"\toprule"]
    head1 = (" & " if len(rets) > 1 else "") + " & & & & " + " & ".join(
        rf"\multicolumn{{{len(metrics)}}}{{c}}{{{MODELS[m]}}}" for m in models) + r" \\"
    lines.append(head1)
    off = 6 if len(rets) > 1 else 5
    lines.append(" ".join(rf"\cmidrule(lr){{{off + i * len(metrics)}-{off + (i + 1) * len(metrics) - 1}}}"
                          for i in range(len(models))))
    lines.append(("Retriever & " if len(rets) > 1 else "") + "Rule & Cov. & Passages & Tokens & " +
                 " & ".join(mnames[x] for m in models for x in metrics) + r" \\")
    lines.append(r"\midrule")
    summ_rows = []
    for r in rets:
        dr = df[df.retriever == r]
        best = {}
        for m in models:
            g = dr[dr.model == m].groupby("method")[metrics].mean()
            for x in metrics:
                best[(m, x)] = g.loc[[o for o in ORDER if o not in ("oracle", "no_retrieval") and o in g.index], x].max()
        for o in ORDER:
            s = dr[dr.method == o]
            if s.empty:
                continue
            ref = s[s.model == models[-1]]
            cov = "--" if o == "no_retrieval" else f"{ref.covered.mean():.3f}"
            k = "0" if o == "no_retrieval" else f"{(ref.k if o != 'oracle' else ref.k.clip(lower=0)).mean():.1f}" \
                if o != "oracle" else "--"
            tok = f"{ref.ptok.mean():,.0f}"
            cells = []
            for m in models:
                sm = s[s.model == m]
                for x in metrics:
                    v = sm[x].mean()
                    txt = f"{100 * v:.1f}"
                    if x not in no_bold and o not in ("oracle", "no_retrieval") and abs(v - best[(m, x)]) < 1e-12:
                        txt = rf"\textbf{{{txt}}}"
                    cells.append(txt)
                    summ_rows.append(dict(retriever=r, method=o, model=m, metric=x, value=v))
            pre = (NICE_R.get(r, r) if o == ORDER[0] else "") + " & " if len(rets) > 1 else ""
            if o in ("fixed_5", "cf_k", "cn_thr_f5", "oracle"):
                lines.append(r"\addlinespace[1pt]")
            lines.append(pre + f"{LAB[o]} & {cov} & {k} & {tok} & " + " & ".join(cells) + r" \\")
        if r != rets[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / f"{label.split(':')[1]}.tex").write_text("\n".join(fit_width(lines)), encoding="utf-8")
    # paired comparisons and coverage-conditioned accuracy
    main_metric = "acc"
    if task == "verify":  # abstention analysis: accuracy among decided outputs, and NEI vs DCRT depth (paired)
        dec = df[df.nei == 0].groupby(["model", "method"]).acc.mean().unstack(0).round(3)
        print("accuracy among non-NEI outputs:\n", dec.to_string())
        for m in models:
            p = df[df.model == m].pivot_table(index=["seed", "qid"], columns="method", values=["nei", "acc", "k"])
            kb = pd.cut(p[("k", "dcrt_p")], [0, 2, 4, 100], labels=["k<=2", "3-4", ">=5"])
            out = pd.DataFrame({"kb": kb, "nei_dcrt": p[("nei", "dcrt_p")], "nei_top": p[("nei", "dcrt_p_f5")],
                                "acc_dcrt": p[("acc", "dcrt_p")], "acc_top": p[("acc", "dcrt_p_f5")]})
            print(m, "NEI/acc by DCRT depth (same claims, DCRT vs certified top-up):\n",
                  out.groupby("kb", observed=True).agg(["mean", "size"]).round(3).to_string())
    print(df.groupby(["retriever", "model", "method"])[metrics + ["k", "ptok", "covered"]].mean().round(3).to_string())
    for r in rets:
        dr = df[df.retriever == r]
        for m in models:
            for ours in ["dcrt_p", "dcrt_p_f5"]:
                for b in ["fixed_5", "fixed_10", "fixed_20", "cf_k", "cn_thr", "aps", "cn_thr_f5"]:
                    d, lo, hi = paired_boot(dr, m, ours, b, main_metric)
                    print(f"{r} {m} {ours} - {b}: {100 * d:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] ({main_metric})")
            rules = dr[(dr.model == m) & dr.method.isin(["fixed_5", "fixed_10", "fixed_20", "cf_k", "cn_thr", "aps",
                                                          "dcrt_p", "dcrt_pm"])]
            print(f"{r} {m}: {main_metric} when evidence covered {rules[rules.covered][main_metric].mean():.3f} "
                  f"vs missed {rules[~rules.covered][main_metric].mean():.3f}")
    return df


def figure():
    """Accuracy vs prompt tokens for each rule: SciFact (BGE) and NQ (gte-Qwen2 re-ranked), two readers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyze import AXIS, C, FIG, INK, INK2, MUTED  # noqa: F401  (rcParams are set on import)
    panels = [("scifact_bge_gold.parquet", "acc", "SciFact verification"), ("nq_gteq.parquet", "acc", "NQ question answering")]
    show = {"fixed_5": ("Fixed-5", MUTED, "s"), "fixed_10": ("Fixed-10", MUTED, "s"), "fixed_20": ("Fixed-20", MUTED, "s"),
            "cf_k": ("CF-k", C["yellow"], "o"), "cn_thr": ("Norm-thr", C["orange"], "o"), "aps": ("APS", C["aqua"], "o"),
            "dcrt_p": ("DCRT", C["blue"], "D"), "dcrt_pm": ("DCRT-M", C["violet"], "D"),
            "dcrt_p_f5": ("DCRT, min. 5", C["blue"], "^")}
    fig, axes = plt.subplots(2, 2, figsize=(5.6, 4.6))
    for col, (f, metric, title) in enumerate(panels):
        if not (RAG / f).exists():
            continue
        df = pd.read_parquet(RAG / f)
        for row, model in enumerate(MODELS):
            ax = axes[row, col]
            dm = df[df.model == model]
            g = dm.groupby("method")[[metric, "ptok"]].mean()
            se = dm.groupby("method")[metric].agg(lambda v: v.std(ddof=1) / np.sqrt(len(v)))
            for m, (lab, color, mk) in show.items():
                if m in g.index:
                    ax.errorbar(g.loc[m, "ptok"], 100 * g.loc[m, metric], yerr=196 * se[m], color=color, lw=0.8,
                                capsize=0, zorder=2, alpha=0.6)
                    ax.scatter(g.loc[m, "ptok"], 100 * g.loc[m, metric], color=color, marker=mk, s=28, zorder=3,
                               edgecolors="white", linewidths=0.6, label=lab if not m.startswith("fixed") else None)
                    if m.startswith("fixed"):  # label above the highest error bar nearby, so it covers no other mark
                        xr = g.ptok.max() - g.ptok.min()
                        near = [o for o in show if o in g.index and abs(g.loc[o, "ptok"] - g.loc[m, "ptok"]) < 0.08 * xr]
                        top = max(100 * g.loc[o, metric] + 196 * se[o] for o in near)
                        ax.annotate(lab, (g.loc[m, "ptok"], top), fontsize=6, color=INK2, ha="center", va="bottom",
                                    xytext=(0, 2), textcoords="offset points",
                                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
            ax.margins(x=0.12, y=0.12)
            ax.set_title(f"{title}\n{MODELS[model]}", fontsize=7.5)
            ax.set_xlabel("Mean prompt tokens", fontsize=7)
            ax.set_ylabel("Accuracy (%)", fontsize=7)
            ax.tick_params(labelsize=6.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=6.5, bbox_to_anchor=(0.5, -0.01), handletextpad=0.2,
               columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "rag_tradeoff.pdf")
    fig.savefig(FIG / "rag_tradeoff.png", dpi=150)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("scifact", "all"):
        table(["scifact_bge_gold.parquet"], "verify", "tab:rag_scifact",
              r"End-to-end claim verification on SciFact (BGE retriever, $\alpha=0.1$; rules trained, calibrated and "
              r"evaluated on the claims with a gold verdict; test claims of five splits): evidence coverage, mean number "
              r"of passages and prompt tokens, verification accuracy (\%) and rate of NOT ENOUGH INFO outputs (NEI, \%, "
              r"counted as errors) of two LLM readers. Bold: best truncation rule per reader.")
        table(["scifact_bge.parquet"], "verify", "tab:rag_scifact_all",
              r"End-to-end claim verification on SciFact when the rules are trained and calibrated on \emph{all} SciFact "
              r"queries but evaluated on the claims with a gold verdict (BGE retriever, $\alpha=0.1$, test claims of five "
              r"splits). The evaluated claims are easier than the calibration population, so every certified rule "
              r"over-covers. Columns as in Table~\ref{tab:rag_scifact}.")
    if what in ("fig", "all"):
        figure()
    if what in ("nq", "all"):
        files = [f for f in ("nq_gteq.parquet", "nq_rrf.parquet") if (RAG / f).exists()]
        if files:
            table(files, "qa", "tab:rag_nq",
                  r"End-to-end open-domain QA on NQ ($\alpha=0.1$, test questions of five splits): evidence coverage, "
                  r"mean number of passages and prompt tokens, and exact match, F1 and answer accuracy (\%) of two LLM "
                  r"readers. Bold: best truncation rule per reader and metric. The two halves evaluate different samples "
                  r"of questions, since answerability depends on the list; this is why the no-retrieval rows differ "
                  r"(on the 662 questions in both samples, no-retrieval accuracy is 27.5\% vs.\ 27.5\% for Qwen3.5-9B "
                  r"and 37.2\% vs.\ 36.7\% for Qwen3.6-35B-A3B).")
