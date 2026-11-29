# Reproduce the experiments of the paper (Windows PowerShell). Run from the repository root:
#   powershell -File scripts\reproduce.ps1 [-Jobs 4] [-WithLlmRetrievers] [-WithRag]
# -WithLlmRetrievers  gte-Qwen2-1.5B-instruct and Qwen3-Embedding-8B retrievers (needs embedding endpoints, see README)
# -WithRag            end-to-end RAG with the LLM readers (needs the LLM endpoint and the gte-Qwen2 endpoint for NQ)
# Split seeds are 0..S-1, so results do not depend on -Jobs.
param([int]$Jobs = 4, [switch]$WithLlmRetrievers, [switch]$WithRag)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\code")

$datasets = @("scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "quora", "cqadupstack")
$rets = "bm25,bge,minilm,rrf"
$main = "fixed_5,fixed_10,fixed_20,gap_k,cf_k,cs_thr,cn_thr,aps,cr_abs,dcrt,dcrt_p,dcrt_pm"
$abl = "cn_thr,dcrt_p,dcrtp_no_pre,dcrtp_no_score,dcrtp_no_coh,dcrtp_no_agree,dcrt_p0,dcrt_p_ext,dcrt_p_free,dcrt_p_rel,dcrt_pm2,dcrt_pm5"
$groups = "cf_k,cs_thr,cn_thr,aps,cr_abs,dcrt_p,dcrt_pm"
$single = "dcrt,cr_abs,dcrt_p,dcrt_pm"

function Run { python @args; if ($LASTEXITCODE -ne 0) { throw "failed: python $args" } }
function Exp { Run run_experiments.py --jobs $Jobs @args }

# 1. Data and first-stage retrieval (top-100 lists)
Run download.py
foreach ($r in @("bm25", "bge", "minilm", "rrf")) { Run retrieve.py @datasets --retrievers $r }

# 2. QPP / rank features and stopping depths
foreach ($ds in $datasets) { Run features.py $ds $rets }
Run agree_components.py

# 3. Main protocol and the secondary experiments (100 / 20 / 30 splits; half as many for Quora)
foreach ($ds in $datasets) {
    $sMain = 100; $sAbl = 20; $sSec = 30
    if ($ds -eq "quora") { $sMain = 50; $sAbl = 10; $sSec = 15 }
    $m = $main; $g = $groups
    if ($ds -eq "cqadupstack") { $m = "$main,dcrt_pmg"; $g = "$groups,dcrt_pmg" }
    Exp --datasets $ds --retrievers $rets --alphas "0.05,0.1,0.2" --splits $sMain --methods $m --tag "main_$ds"
    Exp --datasets $ds --retrievers $rets --alphas 0.1 --splits $sMain --methods "qpp_tier,qpp_tier_cal" --tag "tier_$ds"
    Exp --datasets $ds --retrievers $rets --alphas 0.1 --splits $sAbl --methods $abl --tag "ablation_$ds"
    Exp --datasets $ds --retrievers $rets --alphas 0.1 --splits $sSec --gamma 0.5 --methods "cf_k,cs_thr,cn_thr,aps,dcrt,dcrt_p,dcrt_pm" --tag "gamma05_$ds"
    Exp --datasets $ds --retrievers $rets --alphas 0.1 --splits $sSec --gamma 1.0 --crc --methods "fixed_crc,thr_crc,nthr_crc,dcrt_p_crc" --tag "crc_$ds"
    Exp --datasets $ds --retrievers $rets --alphas 0.1 --splits $sSec --gamma 1.0 --crc --methods dcrt_p_crc_m --tag "crcm_$ds"
    foreach ($n in @(50, 100, 200, 400)) {
        Exp --datasets $ds --retrievers $rets --alphas 0.1 --splits $sSec --frac "0.4,$n" --methods "cf_k,cn_thr,aps,dcrt_p,dcrt_pm" --tag "ncal_$($n)_$ds"
    }
    Exp --datasets $ds --retrievers $rets --alphas 0.1 --splits $sSec --methods $g --tag "groups_$ds"
    Exp --datasets $ds --retrievers $rets --alphas 0.1 --splits $sSec --methods "dcrt,qr_uncal,rlt_uncal" --tag "groups2_$ds"
    Exp --datasets $ds --retrievers $rets --alphas 0.1 --splits $sMain --featset single --methods $single --tag "single_$ds"
    Run run_unans.py --datasets $ds --splits $sSec --jobs $Jobs --tag "unans_$ds"
}
Run transfer.py --reps 30
Run timing.py
Run timing_aux.py

# 4. Optional: LLM-based embedding retrievers
if ($WithLlmRetrievers) {
    foreach ($key in @("gteq", "q3e")) {
        foreach ($ds in $datasets) {
            $s = 100; if ($ds -eq "quora") { $s = 50 }
            Run retrieve_api.py --key $key $ds
            Run features.py $ds $key
            Exp --datasets $ds --retrievers $key --alphas "0.05,0.1,0.2" --splits $s --methods $main --tag "$($key)_$ds"
            Exp --datasets $ds --retrievers $key --alphas 0.1 --splits $s --featset single --methods $single --tag "single_$($key)_$ds"
        }
    }
}
Run eval_runs.py

# 5. Optional: end-to-end RAG with LLM readers
if ($WithRag) {
    Run prepare_nq.py
    Run retrieve_api.py --key gteq nq
    Run retrieve.py nq --retrievers rrf
    Run features.py nq "gteq,rrf"
    Run rag_eval.py --dataset scifact --retriever bge --task verify
    Run rag_eval.py --dataset scifact --retriever bge --task verify --subset gold
    Run rag_eval.py --dataset nq --retriever gteq --task qa
    Run rag_eval.py --dataset nq --retriever rrf --task qa
    Run rag_analyze.py
}

# 6. Tables and figures (written to outputs\)
Run analyze.py all
Run fig_overview.py
