"""Download BEIR datasets from the HuggingFace hub and convert to a uniform layout.

Layout: data/<dataset>/corpus.parquet (doc_id, text), queries.parquet (qid, text, [group]),
        qrels.parquet (qid, doc_id, rel)
All qrels splits are merged: our protocol re-splits queries randomly into train/cal/test.
"""
import io
import json
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1] / "data"
HF = "https://huggingface.co/datasets/{repo}/resolve/main/{file}"

BEIR = {
    "scifact": ["train", "test"],
    "nfcorpus": ["train", "dev", "test"],
    "fiqa": ["train", "dev", "test"],
    "arguana": ["test"],
    "scidocs": ["test"],
    "quora": ["dev", "test"],
    "nq": ["test"],
}
CQA_FORUMS = ["android", "english", "gaming", "gis", "mathematica", "physics",
              "programmers", "stats", "tex", "unix", "webmasters", "wordpress"]


def fetch(repo, file):
    url = HF.format(repo=repo, file=file)
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=600)
            r.raise_for_status()
            return r.content
        except Exception as e:  # noqa: BLE001
            print("retry", url, e, file=sys.stderr)
    raise RuntimeError(url)


def doc_text(title, text):
    title = (title or "").strip()
    text = (text or "").strip()
    return f"{title}. {text}" if title else text


def read_qrels_tsv(raw):
    df = pd.read_csv(io.BytesIO(raw), sep="\t", dtype=str)
    df.columns = ["qid", "doc_id", "rel"]
    df["rel"] = df["rel"].astype(int)
    return df


def save(name, corpus, queries, qrels):
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    qrels = qrels[qrels.rel > 0].drop_duplicates(["qid", "doc_id"])
    qrels = qrels[qrels.doc_id.isin(set(corpus.doc_id))]
    queries = queries[queries.qid.isin(set(qrels.qid))].drop_duplicates("qid")
    corpus.to_parquet(out / "corpus.parquet", index=False)
    queries.to_parquet(out / "queries.parquet", index=False)
    qrels.to_parquet(out / "qrels.parquet", index=False)
    print(f"{name}: docs={len(corpus):,} queries={len(queries):,} qrels={len(qrels):,} "
          f"rel/q={len(qrels)/max(len(queries),1):.2f}")


def beir(name, splits):
    if (ROOT / name / "qrels.parquet").exists():
        print("skip", name)
        return
    c = pd.read_parquet(io.BytesIO(fetch(f"BeIR/{name}", "corpus/corpus-00000-of-00001.parquet")))
    q = pd.read_parquet(io.BytesIO(fetch(f"BeIR/{name}", "queries/queries-00000-of-00001.parquet")))
    corpus = pd.DataFrame({"doc_id": c["_id"].astype(str), "text": [doc_text(a, b) for a, b in zip(c["title"], c["text"])]})
    queries = pd.DataFrame({"qid": q["_id"].astype(str), "text": q["text"].astype(str)})
    qrels = pd.concat([read_qrels_tsv(fetch(f"BeIR/{name}-qrels", f"{s}.tsv")) for s in splits])
    save(name, corpus, queries, qrels)


def cqadupstack():
    name = "cqadupstack"
    if (ROOT / name / "qrels.parquet").exists():
        print("skip", name)
        return
    cs, qs, rs = [], [], []
    for f in CQA_FORUMS:
        repo = f"mteb/cqadupstack-{f}"
        corpus = [json.loads(l) for l in fetch(repo, "corpus.jsonl").decode("utf-8").splitlines() if l.strip()]
        queries = [json.loads(l) for l in fetch(repo, "queries.jsonl").decode("utf-8").splitlines() if l.strip()]
        qrels = read_qrels_tsv(fetch(repo, "qrels/test.tsv"))
        # Prefix ids with the forum: each forum is its own retrieval collection.
        cs.append(pd.DataFrame({"doc_id": [f"{f}/{d['_id']}" for d in corpus],
                                "text": [doc_text(d.get("title"), d.get("text")) for d in corpus]}))
        qs.append(pd.DataFrame({"qid": [f"{f}/{d['_id']}" for d in queries],
                                "text": [d["text"] for d in queries], "group": f}))
        qrels["qid"] = f + "/" + qrels["qid"]
        qrels["doc_id"] = f + "/" + qrels["doc_id"]
        rs.append(qrels)
        print("forum", f, len(corpus), len(queries), file=sys.stderr)
    save(name, pd.concat(cs), pd.concat(qs), pd.concat(rs))


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(BEIR) + ["cqadupstack"]
    for n in wanted:
        if n == "cqadupstack":
            cqadupstack()
        else:
            beir(n, BEIR[n])
