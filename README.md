# DCRT: Difficulty-aware Conformal Ranked List Truncation

Code and results for the paper *Difficulty-aware conformal ranked list truncation for retrieval-augmented
generation*.

A retrieval-augmented generation (RAG) system has to decide how many retrieved passages to pass to the language
model. DCRT chooses this depth per query so that, with probability at least 1 - alpha, the context contains the
evidence, while keeping the context short. It estimates the conditional distribution of the stopping depth from
query performance predictors and rank-level score features with monotone gradient boosting and calibrates it
conformally on a few hundred labelled queries. Variants give group-conditional coverage (DCRT-M) and control the
expected fraction of missed evidence (DCRT-CRC).

## Repository layout

```
code/      experiment code
scripts/   end-to-end reproduction (reproduce.sh, reproduce.ps1)
results/   per-split results of every experiment, LLM reader outputs, retrieval effectiveness, timings
outputs/   tables and figures written by the analysis scripts
config/    templates for the endpoint settings of the LLM-based retrievers and readers
data/      created by the download scripts (not tracked)
```

## Installation

Python 3.12. Everything except the two LLM-based retrievers and the LLM readers runs on a CPU.

```bash
pip install -r requirements.txt
```

## Tables and figures from the released results

`results/exp/` and `results/rag/` contain the outputs of all runs, so most tables and figures can be rebuilt without
running any experiment:

```bash
cd code
python analyze.py all      # tables -> outputs/tables, figures -> outputs/figures
python rag_analyze.py      # end-to-end RAG tables and figure
```

The dataset table, the feature-importance table and Figure 1 (`fig_overview.py`) additionally need the downloaded
collections, run files and features (steps 1 and 2 below); `analyze.py` skips them when these files are missing.

## Full reproduction

```bash
bash scripts/reproduce.sh                                  # Linux / macOS
powershell -File scripts\reproduce.ps1                     # Windows
WITH_LLM_RETRIEVERS=1 WITH_RAG=1 bash scripts/reproduce.sh # including the parts that need LLM endpoints
```

| Step | Script | Output |
|---|---|---|
| 1. Download the seven BEIR collections; BM25, BGE-small, MiniLM and RRF hybrid retrieval (top 100) | `download.py`, `retrieve.py`, `eval_runs.py` | `data/<collection>/`, `results/runs/<collection>/<retriever>.npz`, `results/first_stage_effectiveness.csv` |
| 2. QPP and rank features, stopping depths | `features.py`, `agree_components.py` | `results/features/<collection>/<retriever>.parquet` |
| 3. Main protocol (100 random splits) and secondary experiments: ablation, recall target, risk control, calibration size, fixed partitions, single-retriever features, unanswerable queries, cross-domain transfer, timing | `run_experiments.py`, `run_unans.py`, `transfer.py`, `timing.py`, `timing_aux.py` | `results/exp/*.parquet`, `results/timing*.json` |
| 4. LLM-based embedding retrievers gte-Qwen2-1.5B-instruct (`gteq`) and Qwen3-Embedding-8B (`q3e`), optional | `retrieve_api.py`, `embed_rejected.py` | `results/runs/<collection>/{gteq,q3e}.npz`, `results/exp/{gteq,q3e,single_q3e}_*.parquet` |
| 5. End-to-end RAG on SciFact and Natural Questions with two LLM readers, optional | `prepare_nq.py`, `rag_eval.py`, `rag_analyze.py` | `data/nq/`, `results/rag/` |
| 6. Tables and figures | `analyze.py`, `fig_overview.py` | `outputs/` |

Split seeds are `0..S-1`; the results do not depend on the number of parallel jobs. Hyper-parameters are fixed in
`code/dcrt.py` (`REL_PARAMS`, `LGB_PARAMS`).

## LLM endpoints

Steps 4 and 5 use OpenAI-compatible endpoints, for example models served with vLLM. Copy the templates in `config/`
to the repository root and fill in the address and key (both files are ignored by git):

* `.llm_config.json`: the gte-Qwen2-1.5B-instruct embedding model (served as `gte_Qwen2-1.5B-instruct`) and the LLM
  readers (served as `qwen3.5-9b` and `qwen3.6-35b-a3b`; other names can be passed with `rag_eval.py --models`).
  The environment variables `LLM_BASE_URL` and `LLM_API_KEY` override the file.
* `.embedding_api_config.json`: the Qwen3-Embedding-8B model; the optional `model` field sets the served model name.

If some texts cannot be embedded after several retries, `retrieve_api.py` lists them with their exact input strings
in `data/<collection>/<key>_rejected.jsonl` and stops; texts are never shortened. Embed them with the same model
(`embed_rejected.py`), put the resulting `<key>_fill.npz` in `data/<collection>/` and run `retrieve_api.py` again.

## Methods

The truncation rules are implemented in `code/dcrt.py`; `run_experiments.py --methods` takes the codes below.

| Code | Paper name | Guarantee |
|---|---|---|
| `fixed_5`, `fixed_10`, `fixed_20` | Fixed-k | none |
| `gap_k` | Gap-k (largest score gap) | none |
| `rlt_uncal`, `qr_uncal` | RLT regressor, RLT quantile regressor (uncalibrated) | none |
| `qpp_tier` | QPP tiers: depths 20 / 30 / 50 for the predicted easy, medium and hard thirds (QPP-guided RAG) | none |
| `cf_k` | CF-k (conformal fixed depth) | marginal |
| `cs_thr` | Score-thr (global score threshold) | marginal |
| `cn_thr` | Norm-thr (normalised score threshold) | marginal |
| `aps` | APS (cumulative softmax mass) | marginal |
| `dcrt` | CQR-QPP (conformalised quantile regression of the depth) | marginal |
| `cr_abs` | CR-RLT (conformalised RLT regression) | marginal |
| `qpp_tier_cal` | QPP tiers, calibrated (conformal fixed depth within each tier) | group-conditional |
| `dcrt_p` | **DCRT** | marginal |
| `dcrt_pm` | **DCRT-M** (three predicted-difficulty groups) | group-conditional |
| `dcrt_pmg` | DCRT-M over the CQADupStack forums | group-conditional |
| `dcrt_p_crc_m` | **DCRT-CRC** (evidence-share conformity function) | expected recall |
| `fixed_crc`, `thr_crc`, `nthr_crc` | risk-control baselines | expected recall |

Ablations of DCRT: `dcrtp_no_{pre,score,coh,agree}` (without one group of query features), `dcrt_p0` (no query
features), `dcrt_p_ext` (79 query features), `dcrt_p_free` (no monotonicity constraints), `dcrt_p_rel` (relevance
target), `dcrt_pm2` / `dcrt_pm5` (two or five groups), `dcrt_p_crc` (risk control with the stopping-depth model).

## Result files

* `results/exp/<experiment>_<collection>.parquet`: one row per method, split and error level, with the test
  coverage (`coverage`), the mean, median and 90th-percentile depth (`mean_k`, `median_k`, `p90_k`), the mean
  number of words passed on (`words`), per-group coverage on the evaluation partitions (`cv_<partition>_<group>`,
  worst group `wc_<partition>`), coverage and depth per predicted-difficulty group (`cov_pd*`, `k_pd*`), the
  recall loss for risk control (`recall_loss`) and the configuration (`dataset`, `retriever`, `gamma`, `seed`).
  Experiments: `main`, `tier`, `ablation`, `gamma05`, `crc`, `crcm`, `ncal_<n>`, `groups`, `groups2`, `single`,
  `single_q3e`, `gteq`, `q3e`, `unans`, and `transfer.parquet`.
* `results/rag/<dataset>_<retriever>[_gold].parquet`: per-query results of the LLM readers for every rule and split.
* `results/rag/cache_<model>.jsonl`: raw reader outputs, keyed by `model|dataset|retriever|query|depth`, with the
  number of prompt tokens.

Run files and features (about 240 MB) are not tracked; steps 1, 2 and 4 recreate them.

## Data

The experiments use the public BEIR collections (SciFact, NFCorpus, FiQA-2018, ArguAna, SCIDOCS, Quora,
CQADupStack), Natural Questions with the NQ-open answers, and the models named above, each under its own licence.

## Citation

```bibtex
@article{dcrt,
  title   = {Difficulty-aware conformal ranked list truncation for retrieval-augmented generation},
  author  = {<AUTHORS>},
  journal = {<JOURNAL>},
  year    = {<YEAR>}
}
```

## Licence

MIT, see `LICENSE`.
