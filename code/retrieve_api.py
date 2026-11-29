"""Dense retrieval with LLM-based embedding models served by OpenAI-compatible endpoints:
  gteq  gte-Qwen2-1.5B-instruct (credentials in ../.llm_config.json)
  q3e   Qwen3-Embedding-8B      (credentials in ../.embedding_api_config.json)

Documents are embedded without instruction (truncated to 2,000 characters); queries with the task instruction
recommended for the model (MTEB-style instructions per collection). Embeddings are L2-normalised and searched
exactly (in blocks, so that large corpora fit in memory).
Usage: python retrieve_api.py [--key gteq|q3e] <dataset> [<dataset> ...]
Output: results/runs/<dataset>/<key>.npz (same format as retrieve.py).
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from llm_client import client
from retrieve import DATA, N_RAW, RUNS, load, save_run

MODELS = {
    "gteq": dict(model="gte_Qwen2-1.5B-instruct", provider=None, bs=32, query="Instruct: {i}\nQuery: {q}"),
    "q3e": dict(model="qwen3-embedding-8b", provider="embedding_api", bs=32, query="Instruct: {i}\nQuery:{q}"),
}
INSTR = {
    "scifact": "Given a scientific claim, retrieve documents that support or refute the claim",
    "nfcorpus": "Given a question, retrieve relevant documents that best answer the question",
    "fiqa": "Given a financial question, retrieve user replies that best answer the question",
    "arguana": "Given a claim, find documents that refute the claim",
    "scidocs": "Given a scientific paper title, retrieve paper abstracts that are cited by the given paper",
    "quora": "Given a question, retrieve questions that are semantically equivalent to the given question",
    "cqadupstack": "Given a question, retrieve detailed question descriptions from Stackexchange that are "
                   "duplicates to the given question",
    "nq": "Given a question, retrieve Wikipedia passages that answer the question",
}
MAX_CHARS = 2000  # documents are truncated to bound the cost (about 400-500 tokens)
KEY = "gteq"
WORKERS = int(os.environ.get("EMB_WORKERS", 4))
TOKENS = [0]


class Rejected(RuntimeError):
    """Raised when some texts cannot be embedded; they are listed in data/<ds>/<key>_rejected.txt (and, with the
    exact input strings, in <key>_rejected.jsonl). They are never replaced by a shortened text: embed the listed
    strings with the same model (e.g. with embed_rejected.py) and put the vectors in data/<ds>/<key>_fill.npz
    (arrays "ids" and "emb"); the next run picks them up."""


def model_cfg():
    """Model settings; the served model name can be overridden by a "model" field in the credentials file."""
    import json
    from llm_client import _ROOT
    cfg = dict(MODELS[KEY])
    f = _ROOT / (f".{cfg['provider']}_config.json" if cfg["provider"] else ".llm_config.json")
    if f.exists() and cfg["provider"]:
        cfg["model"] = json.loads(f.read_text()).get("model", cfg["model"])
    return cfg


def as_input(t):
    """The exact string sent to the endpoint for a text."""
    return t[:MAX_CHARS] if t.strip() else "empty"


def embed(texts, ids=None, desc="", ds=None, allow_missing=False, dim=None):
    """L2-normalised embeddings; with allow_missing, texts that cannot be embedded get NaN rows instead of raising."""
    cfg = model_cfg()
    c = client(timeout=300, provider=cfg["provider"])
    bs = int(os.environ.get("EMB_BS", cfg["bs"]))
    ids = ids if ids is not None else [str(i) for i in range(len(texts))]
    batches = [(texts[i:i + bs], ids[i:i + bs]) for i in range(0, len(texts), bs)]
    rejected = []

    def call(inputs, tries):
        for attempt in range(tries):
            try:
                r = c.with_options(max_retries=0).embeddings.create(model=cfg["model"], input=inputs)
                if len(r.data) != len(inputs):
                    raise RuntimeError("wrong number of embeddings")
                if getattr(r, "usage", None) is not None:
                    TOKENS[0] += r.usage.total_tokens or 0
                return np.asarray([d.embedding for d in sorted(r.data, key=lambda d: d.index)], dtype=np.float32)
            except Exception:  # noqa: BLE001
                time.sleep(min(60, 5 * (attempt + 1)))
        return None

    def one(batch):
        b, bid = batch
        inputs = [as_input(t) for t in b]
        e = call(inputs, 6)
        if e is not None:
            return list(e)
        rows = []  # embed the batch one by one to isolate the texts that fail
        for t, i in zip(inputs, bid):
            v = call([t], 4)
            if v is None:
                rejected.append(i)
                rows.append(None)
            else:
                rows.append(v[0])
        return rows

    out, t0 = [], time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, e in enumerate(ex.map(one, batches)):
            out += e
            if i % 200 == 0:
                print(f"  {desc} {min((i + 1) * bs, len(texts)):,}/{len(texts):,} ({time.time() - t0:.0f}s, "
                      f"{TOKENS[0] / 1e6:.2f}M tokens so far)", flush=True)
    if rejected and not allow_missing:
        with open(DATA / ds / f"{KEY}_rejected.txt", "a", encoding="utf-8") as f:
            f.write("\n".join(map(str, rejected)) + "\n")
        raise Rejected(f"{len(rejected)} texts could not be embedded ({desc}); see {KEY}_rejected.txt")
    dim = next((len(r) for r in out if r is not None), dim)
    if dim is None:
        raise Rejected(f"no text could be embedded ({desc})")
    E = np.vstack([r if r is not None else np.full(dim, np.nan, dtype=np.float32) for r in out])
    if rejected:
        print(f"  {desc}: {len(rejected)} texts could not be embedded (left as NaN rows)", flush=True)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def complete(path, texts, ids, ds, desc, prefix=""):
    """Fill the NaN rows of the saved matrix `path`: take vectors from <key>_fill.npz, then retry the endpoint.
    Returns (id, exact input string) of the texts that are still missing; ids carry `prefix` ("query:" for
    queries, whose ids may coincide with document ids)."""
    E = np.load(path)
    miss = np.flatnonzero(np.isnan(E).any(axis=1))
    if len(miss) == 0:
        return []
    fill = DATA / ds / f"{KEY}_fill.npz"
    if fill.exists():
        f = np.load(fill, allow_pickle=False)
        lut = {str(i): v for i, v in zip(f["ids"], f["emb"])}
        for j in miss:
            key = prefix + str(ids[j])
            if key in lut:
                v = np.asarray(lut[key], dtype=np.float32)
                E[j] = v / np.linalg.norm(v)
        miss = np.flatnonzero(np.isnan(E).any(axis=1))
    if len(miss):
        E[miss] = embed([texts[j] for j in miss], [ids[j] for j in miss], desc=f"{desc} retry", ds=ds,
                        allow_missing=True, dim=E.shape[1]).astype(E.dtype)
        miss = np.flatnonzero(np.isnan(E).any(axis=1))
    np.save(path, E)
    return [(prefix + str(ids[j]), as_input(texts[j])) for j in miss]


def report_missing(ds, missing):
    """List the texts that could not be embedded (ids, and the exact input strings for embed_rejected.py)."""
    import json
    (DATA / ds / f"{KEY}_rejected.txt").write_text("\n".join(str(i) for i, _ in missing) + "\n", encoding="utf-8")
    with open(DATA / ds / f"{KEY}_rejected.jsonl", "w", encoding="utf-8") as f:
        for i, t in missing:
            f.write(json.dumps({"id": str(i), "input": t}, ensure_ascii=False) + "\n")
    raise Rejected(f"{len(missing)} texts of {ds} could not be embedded; see {KEY}_rejected.txt")


def encode_corpus(ds, corpus, chunk=int(os.environ.get("EMB_CHUNK", 20000))):
    """Document embeddings (memory-mapped), or None and the list of documents that could not be embedded."""
    cache = DATA / ds / f"emb_{KEY}.npy"
    if cache.exists():
        return np.load(cache, mmap_mode="r"), []
    files = []
    texts, ids = corpus.text.tolist(), corpus.doc_id.tolist()
    for s in range(0, len(texts), chunk):
        pf = DATA / ds / f"emb_{KEY}_part{s // chunk:03d}.npy"
        files.append(pf)
        if not pf.exists():
            np.save(pf, embed(texts[s:s + chunk], ids[s:s + chunk], desc=f"{ds} docs {s}", ds=ds,
                              allow_missing=True).astype(np.float16))
    missing = []
    for k, pf in enumerate(files):
        s = k * chunk
        missing += complete(pf, texts[s:s + chunk], ids[s:s + chunk], ds, f"{ds} docs {s}")
    if missing:
        return None, missing
    dim = np.load(files[0], mmap_mode="r").shape[1]
    E = np.lib.format.open_memmap(cache.with_suffix(".tmp.npy"), mode="w+", dtype=np.float16, shape=(len(texts), dim))
    s = 0
    for pf in files:  # assemble on disk: a 4,096-dimensional Quora matrix does not fit in memory twice
        p = np.load(pf)
        E[s:s + len(p)] = p
        s += len(p)
    E.flush()
    del E
    os.replace(cache.with_suffix(".tmp.npy"), cache)
    for pf in files:
        pf.unlink()
    return np.load(cache, mmap_mode="r"), []


def search(Q, D, rows, block_d=20000, block_q=2048):
    """Exact inner-product top-N_RAW of queries Q over the documents D[rows], in blocks."""
    best_i = np.full((len(Q), 0), -1, dtype=np.int64)
    best_s = np.full((len(Q), 0), -np.inf, dtype=np.float32)
    for ds_ in range(0, len(rows), block_d):
        r = rows[ds_:ds_ + block_d]
        Dc = np.asarray(D[r], dtype=np.float32)
        ci, cs = [], []
        for qs in range(0, len(Q), block_q):
            S = Q[qs:qs + block_q] @ Dc.T
            n = min(N_RAW, S.shape[1])
            part = np.argpartition(-S, n - 1, axis=1)[:, :n]
            ci.append(r[part])
            cs.append(np.take_along_axis(S, part, axis=1))
        cat_i = np.hstack([best_i, np.vstack(ci)])
        cat_s = np.hstack([best_s, np.vstack(cs)])
        n = min(N_RAW, cat_s.shape[1])
        part = np.argpartition(-cat_s, n - 1, axis=1)[:, :n]
        best_i = np.take_along_axis(cat_i, part, axis=1)
        best_s = np.take_along_axis(cat_s, part, axis=1)
    order = np.argsort(-best_s, axis=1, kind="stable")
    return np.take_along_axis(best_i, order, axis=1), np.take_along_axis(best_s, order, axis=1)


def run(ds):
    if (RUNS / ds / f"{KEY}.npz").exists():
        print("skip", ds)
        return
    t = time.time()
    corpus, queries = load(ds)
    demb, missing = encode_corpus(ds, corpus)
    qcache = DATA / ds / f"qemb_{KEY}.npy"
    if not qcache.exists():
        fmt = model_cfg()["query"]
        qtexts, qids_ = [fmt.format(i=INSTR[ds], q=q) for q in queries.text], queries.qid.tolist()
        qpart = DATA / ds / f"qemb_{KEY}_partial.npy"
        if not qpart.exists():
            np.save(qpart, embed(qtexts, qids_, desc=f"{ds} queries", ds=ds, allow_missing=True).astype(np.float16))
        qmissing = complete(qpart, qtexts, qids_, ds, f"{ds} queries", prefix="query:")
        if not qmissing:
            os.replace(qpart, qcache)
        missing += qmissing
    if missing:
        report_missing(ds, missing)
    for f in (DATA / ds / f"{KEY}_rejected.txt", DATA / ds / f"{KEY}_rejected.jsonl"):
        f.unlink(missing_ok=True)
    qemb = np.load(qcache).astype(np.float32)
    qids, all_idx, all_sc = [], [], []
    for g, cg in corpus.groupby("group", sort=False):
        qmask = (queries.group == g).to_numpy()
        if not qmask.any():
            continue
        idx, top = search(qemb[qmask], demb, cg.index.to_numpy())
        all_idx.append(idx)
        all_sc.append(top)
        qids += queries.qid[qmask].tolist()
    save_run(ds, KEY, qids, np.vstack(all_idx), np.vstack(all_sc), corpus.doc_id.to_numpy())
    print(f"done {ds} {KEY} in {time.time() - t:.0f}s ({TOKENS[0] / 1e6:.2f}M tokens embedded in this process)",
          flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--key":
        KEY, args = args[1], args[2:]
    for ds in args:
        run(ds)
