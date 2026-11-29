"""End-to-end RAG evaluation: truncation rule -> top-k passages -> LLM reader -> task metric.

Tasks
  verify : SciFact claim verification (SUPPORT / CONTRADICT; NOT ENOUGH INFO counts as wrong)
  qa     : open-domain QA (exact match, token F1, answer-containment accuracy)
For every split, the cut-offs of all rules are computed exactly as in the main protocol; the LLM output is
cached per (model, dataset, retriever, query, k), so rules that select the same depth share one call.
"""
import argparse
import json
import re
import string
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import dcrt as D
from common import DATA, ROOT
from llm_client import client
from run_experiments import COMPACT, load_config

OUT = ROOT / "results" / "rag"
OUT.mkdir(parents=True, exist_ok=True)
DOC_CHARS = 1500
METHODS = ["fixed_5", "fixed_10", "fixed_20", "cf_k", "cn_thr", "aps", "dcrt_p", "dcrt_pm"]


# ----------------------------------------------------------------------------- labels / answers
def scifact_labels():
    lab = {}
    for f in ("claims_train.jsonl", "claims_dev.jsonl"):
        for line in (DATA / "raw_scifact" / f).read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            votes = [s["label"] for ev in c["evidence"].values() for s in ev]
            if votes:
                lab[str(c["id"])] = max(set(votes), key=votes.count)
    return lab


def nq_answers():
    return json.loads((DATA / "nq" / "answers.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- prompts
def passages_block(docs):
    return "\n\n".join(f"[{i + 1}] {d[:DOC_CHARS]}" for i, d in enumerate(docs))


def prompt(task, query, docs):
    if task == "verify":
        if not docs:
            return (f"Claim: {query}\n\nBased on your scientific knowledge, is the claim supported or contradicted "
                    "by the scientific literature? Answer with exactly one of: SUPPORT, CONTRADICT, NOT ENOUGH INFO.")
        return (f"Evidence passages:\n{passages_block(docs)}\n\nClaim: {query}\n\n"
                "Based only on the evidence passages, does the evidence SUPPORT the claim, CONTRADICT it, or provide "
                "NOT ENOUGH INFO? Answer with exactly one of: SUPPORT, CONTRADICT, NOT ENOUGH INFO.")
    if not docs:
        return f"Question: {query}\n\nAnswer the question with a short answer (a few words), without explanation."
    return (f"Passages:\n{passages_block(docs)}\n\nQuestion: {query}\n\n"
            "Answer the question using the passages. Give a short answer (a few words), without explanation.")


def parse_verdict(text):
    t = (text or "").upper()
    if "CONTRADICT" in t or "REFUTE" in t:
        return "CONTRADICT"
    if "SUPPORT" in t:
        return "SUPPORT"
    return "NEI"


def norm_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_scores(pred, golds):
    p = norm_answer(pred or "")
    em = max(float(p == norm_answer(g)) for g in golds)
    acc = max(float(norm_answer(g) in p) for g in golds if norm_answer(g))
    f1s = []
    for g in golds:
        pt, gt = p.split(), norm_answer(g).split()
        common = sum((Counter(pt) & Counter(gt)).values())
        f1s.append(0.0 if common == 0 else 2 * common / (len(pt) + len(gt)))
    return em, max(f1s), acc


# ----------------------------------------------------------------------------- cached LLM calls
class Cache:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        self.d = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.d[r["key"]] = r

    def get(self, key):
        return self.d.get(key)

    def put(self, rec):
        with self.lock:
            self.d[rec["key"]] = rec
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_calls(jobs, model, cache, workers=12):
    c = client(timeout=600)

    def one(job):
        key, text = job
        if cache.get(key):
            return
        for attempt in range(5):
            try:
                t = time.time()
                r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": text}],
                                              max_tokens=32, temperature=0,
                                              extra_body={"chat_template_kwargs": {"enable_thinking": False}})
                cache.put(dict(key=key, out=r.choices[0].message.content, ptok=r.usage.prompt_tokens,
                               sec=time.time() - t))
                return
            except Exception:  # noqa: BLE001
                time.sleep(min(60, 5 * (attempt + 1)))
        failed.append(key)  # never cache a failure: it would be scored as a wrong answer

    failed = []
    todo = [j for j in jobs if not cache.get(j[0]) or cache.get(j[0]).get("error")]
    print(f"{model}: {len(todo)} new calls ({len(jobs) - len(todo)} cached)", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(one, todo)):
            if i % 500 == 0 and i:
                print(f"  {i}/{len(todo)} calls, {time.time() - t0:.0f}s", flush=True)
    if failed:
        print(f"WARNING: {len(failed)} calls failed and were not cached; re-run to complete them", flush=True)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--retriever", required=True)
    ap.add_argument("--task", choices=["verify", "qa"], required=True)
    ap.add_argument("--models", default="qwen3.6-35b-a3b,qwen3.5-9b")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--max_eval", type=int, default=0, help="subsample evaluation queries per split (0 = all)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--subset", default="all", choices=["all", "gold"],
                    help="gold: restrict training, calibration and test to queries with a gold label, so that the "
                         "calibration queries are exchangeable with the evaluated ones")
    a = ap.parse_args()
    ds, r = a.dataset, a.retriever
    X, S, K, CW, parts, meta, rr, nr = load_config(ds, r, "hit")
    F = pd.read_parquet(ROOT / "results" / "features" / ds / f"{r}.parquet")
    F = F[np.isfinite(D.target_depth(F.rel_ranks.tolist(), F.n_rel_pool.to_numpy(), "hit"))].reset_index(drop=True)
    qids = F.qid.tolist()
    from common import load_run
    run_q, run_idx, _ = load_run(ds, r)
    pos = {q: i for i, q in enumerate(run_q)}
    I = run_idx[[pos[q] for q in qids]]
    corpus = pd.read_parquet(DATA / ds / "corpus.parquet").text.tolist()
    qtext = pd.read_parquet(DATA / ds / "queries.parquet").set_index("qid").text
    gold = scifact_labels() if a.task == "verify" else nq_answers()
    has_gold = np.array([q in gold for q in qids])
    if a.subset == "gold":
        keep = np.where(has_gold)[0]
        X, S, K, I = X[keep], S[keep], K[keep], I[keep]
        rr, nr = [rr[i] for i in keep], nr[keep]
        qids = [qids[i] for i in keep]
        has_gold = has_gold[keep]
        print(f"gold subset: {len(keep)} queries", flush=True)
    cc = [i for i, c in enumerate(meta["cols"]) if c in COMPACT]

    # cut-offs per split and rule
    cuts = []
    for seed in range(a.splits):
        perm = np.random.default_rng(seed).permutation(len(K))
        n_tr, n_ca = int(0.4 * len(K)), int(0.3 * len(K))
        sp = D.Split(X, S, K, perm[:n_tr][:2500], perm[n_tr:n_tr + n_ca], perm[n_tr + n_ca:])
        rm = D.RelModel(sp, rr, seed, cols=cc)
        ks = {"fixed_5": D.m_fixed(sp, a.alpha, 5), "fixed_10": D.m_fixed(sp, a.alpha, 10),
              "fixed_20": D.m_fixed(sp, a.alpha, 20), "cf_k": D.m_cf_k(sp, a.alpha), "cn_thr": D.m_cn_thr(sp, a.alpha),
              "aps": D.m_aps(sp, a.alpha), "dcrt_p": D.m_dcrt_p(sp, a.alpha, rm), "dcrt_pm": D.m_dcrt_pm(sp, a.alpha, rm)}
        # certified top-up of a default depth: max(5, rule) keeps the guarantee (sets only grow)
        for b in ("dcrt_p", "dcrt_pm", "cn_thr"):
            ks[f"{b}_f5"] = np.maximum(ks[b], 5)
        te = np.where(has_gold[sp.te])[0]
        if a.max_eval:
            te = np.random.default_rng(100 + seed).permutation(te)[:a.max_eval]
        for m, k in ks.items():
            for j in te:
                i = sp.te[j]
                cuts.append(dict(seed=seed, method=m, i=int(i), k=int(max(1, min(k[j], D.N)))))
        for j in te:  # reference conditions
            i = sp.te[j]
            cuts.append(dict(seed=seed, method="no_retrieval", i=int(i), k=0))
            cuts.append(dict(seed=seed, method="oracle", i=int(i), k=-1))
    cuts = pd.DataFrame(cuts)
    cuts["qid"] = [qids[i] for i in cuts.i]
    print(f"{ds}/{r}: {cuts.qid.nunique()} evaluation queries, {len(cuts[['i', 'k']].drop_duplicates())} "
          f"distinct (query, depth) pairs", flush=True)

    def docs_for(i, k):
        if k == 0:
            return []
        if k == -1:  # oracle: the relevant documents of the pool, in rank order
            return [corpus[I[i, rk - 1]] for rk in sorted(rr[i])]
        return [corpus[d] for d in I[i, :k] if d >= 0]

    rows = []
    for model in a.models.split(","):
        cache = Cache(OUT / f"cache_{model}.jsonl")
        jobs = {}
        for i, k in cuts[["i", "k"]].drop_duplicates().itertuples(index=False):
            key = f"{model}|{ds}|{r}|{qids[i]}|{k}"
            jobs[key] = prompt(a.task, qtext[qids[i]], docs_for(i, k))
        run_calls(list(jobs.items()), model, cache, a.workers)
        for row in cuts.itertuples(index=False):
            rec = cache.get(f"{model}|{ds}|{r}|{row.qid}|{row.k}")
            if not rec or rec.get("error"):
                continue  # missing output (failed call): excluded rather than scored as wrong
            out = rec["out"]
            res = dict(model=model, dataset=ds, retriever=r, seed=row.seed, method=row.method, qid=row.qid,
                       k=row.k, ptok=rec["ptok"] if rec else np.nan, covered=bool(K[row.i] <= row.k) if row.k > 0
                       else row.k == -1)
            if a.task == "verify":
                pred = parse_verdict(out)
                res.update(acc=float(pred == gold[row.qid]), nei=float(pred == "NEI"))
            else:
                em, f1, acc = qa_scores(out, gold[row.qid])
                res.update(em=em, f1=f1, acc=acc)
            rows.append(res)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / f"{ds}_{r}{'' if a.subset == 'all' else '_' + a.subset}.parquet", index=False)
    metric = ["acc", "nei"] if a.task == "verify" else ["em", "f1", "acc"]
    summ = df.groupby(["model", "method"])[metric + ["k", "ptok", "covered"]].mean().round(3)
    print(summ.to_string())


if __name__ == "__main__":
    main()
