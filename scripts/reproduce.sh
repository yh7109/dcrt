#!/usr/bin/env bash
# Reproduce the experiments of the paper. Run from the repository root:
#   bash scripts/reproduce.sh
# Optional parts (both need OpenAI-compatible endpoints, see README):
#   WITH_LLM_RETRIEVERS=1  gte-Qwen2-1.5B-instruct and Qwen3-Embedding-8B retrievers
#   WITH_RAG=1             end-to-end RAG with the LLM readers (needs the gte-Qwen2 endpoint for NQ)
# JOBS sets the number of parallel splits (default 4). Split seeds are 0..S-1, so results do not depend on JOBS.
set -euo pipefail
cd "$(dirname "$0")/../code"

JOBS=${JOBS:-4}
DATASETS="scifact nfcorpus arguana scidocs fiqa quora cqadupstack"
RETS=bm25,bge,minilm,rrf
MAIN=fixed_5,fixed_10,fixed_20,gap_k,cf_k,cs_thr,cn_thr,aps,cr_abs,dcrt,dcrt_p,dcrt_pm
ABL=cn_thr,dcrt_p,dcrtp_no_pre,dcrtp_no_score,dcrtp_no_coh,dcrtp_no_agree,dcrt_p0,dcrt_p_ext,dcrt_p_free,dcrt_p_rel,dcrt_pm2,dcrt_pm5
GROUPS=cf_k,cs_thr,cn_thr,aps,cr_abs,dcrt_p,dcrt_pm
SINGLE=dcrt,cr_abs,dcrt_p,dcrt_pm

exp() { python run_experiments.py --jobs "$JOBS" "$@"; }

# 1. Data and first-stage retrieval (top-100 lists)
python download.py
for r in bm25 bge minilm rrf; do
  python retrieve.py $DATASETS --retrievers "$r"
done

# 2. QPP / rank features and stopping depths
for ds in $DATASETS; do
  python features.py "$ds" "$RETS"
done
python agree_components.py

# 3. Main protocol and the secondary experiments (100 / 20 / 30 splits; half as many for Quora)
for ds in $DATASETS; do
  s_main=100; s_abl=20; s_sec=30
  if [ "$ds" = quora ]; then s_main=50; s_abl=10; s_sec=15; fi
  m=$MAIN; g=$GROUPS
  if [ "$ds" = cqadupstack ]; then m="$MAIN,dcrt_pmg"; g="$GROUPS,dcrt_pmg"; fi
  exp --datasets "$ds" --retrievers "$RETS" --alphas 0.05,0.1,0.2 --splits "$s_main" --methods "$m" --tag "main_$ds"
  exp --datasets "$ds" --retrievers "$RETS" --alphas 0.1 --splits "$s_main" --methods qpp_tier,qpp_tier_cal --tag "tier_$ds"
  exp --datasets "$ds" --retrievers "$RETS" --alphas 0.1 --splits "$s_abl" --methods "$ABL" --tag "ablation_$ds"
  exp --datasets "$ds" --retrievers "$RETS" --alphas 0.1 --splits "$s_sec" --gamma 0.5 \
      --methods cf_k,cs_thr,cn_thr,aps,dcrt,dcrt_p,dcrt_pm --tag "gamma05_$ds"
  exp --datasets "$ds" --retrievers "$RETS" --alphas 0.1 --splits "$s_sec" --gamma 1.0 --crc \
      --methods fixed_crc,thr_crc,nthr_crc,dcrt_p_crc --tag "crc_$ds"
  exp --datasets "$ds" --retrievers "$RETS" --alphas 0.1 --splits "$s_sec" --gamma 1.0 --crc \
      --methods dcrt_p_crc_m --tag "crcm_$ds"
  for n in 50 100 200 400; do
    exp --datasets "$ds" --retrievers "$RETS" --alphas 0.1 --splits "$s_sec" --frac "0.4,$n" \
        --methods cf_k,cn_thr,aps,dcrt_p,dcrt_pm --tag "ncal_${n}_$ds"
  done
  exp --datasets "$ds" --retrievers "$RETS" --alphas 0.1 --splits "$s_sec" --methods "$g" --tag "groups_$ds"
  exp --datasets "$ds" --retrievers "$RETS" --alphas 0.1 --splits "$s_sec" --methods dcrt,qr_uncal,rlt_uncal \
      --tag "groups2_$ds"
  exp --datasets "$ds" --retrievers "$RETS" --alphas 0.1 --splits "$s_main" --featset single --methods "$SINGLE" \
      --tag "single_$ds"
  python run_unans.py --datasets "$ds" --splits "$s_sec" --jobs "$JOBS" --tag "unans_$ds"
done
python transfer.py --reps 30
python timing.py
python timing_aux.py

# 4. Optional: LLM-based embedding retrievers
if [ "${WITH_LLM_RETRIEVERS:-0}" = 1 ]; then
  for key in gteq q3e; do
    for ds in $DATASETS; do
      s=100
      if [ "$ds" = quora ]; then s=50; fi
      python retrieve_api.py --key "$key" "$ds"
      python features.py "$ds" "$key"
      exp --datasets "$ds" --retrievers "$key" --alphas 0.05,0.1,0.2 --splits "$s" --methods "$MAIN" --tag "${key}_$ds"
      exp --datasets "$ds" --retrievers "$key" --alphas 0.1 --splits "$s" --featset single --methods "$SINGLE" \
          --tag "single_${key}_$ds"
    done
  done
fi
python eval_runs.py

# 5. Optional: end-to-end RAG with LLM readers
if [ "${WITH_RAG:-0}" = 1 ]; then
  python prepare_nq.py
  python retrieve_api.py --key gteq nq
  python retrieve.py nq --retrievers rrf
  python features.py nq gteq,rrf
  python rag_eval.py --dataset scifact --retriever bge --task verify
  python rag_eval.py --dataset scifact --retriever bge --task verify --subset gold
  python rag_eval.py --dataset nq --retriever gteq --task qa
  python rag_eval.py --dataset nq --retriever rrf --task qa
  python rag_analyze.py
fi

# 6. Tables and figures (written to outputs/)
python analyze.py all
python fig_overview.py
