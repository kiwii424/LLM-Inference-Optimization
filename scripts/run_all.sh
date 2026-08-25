#!/usr/bin/env bash
# Reproduce every measurement in the report.
#
#   bash scripts/run_all.sh --dry-run        print the plan, run nothing
#   bash scripts/run_all.sh --route a        kernel ladder only
#   bash scripts/run_all.sh --route b        inference logbook only
#
# Route B needs two environments because vLLM pins its own torch. Set
# LLMPERF_HF_PY and LLMPERF_VLLM_PY to their interpreters, or run each route
# from the matching venv.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

DRY_RUN=0
ROUTE="all"
HF_PY="${LLMPERF_HF_PY:-python3}"
VLLM_PY="${LLMPERF_VLLM_PY:-python3}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --route) ROUTE="$2"; shift 2 ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

DRY_FLAG=""
if [[ $DRY_RUN -eq 1 ]]; then
    DRY_FLAG="--dry-run"
    echo "dry run: printing the plan, running nothing"
    echo
fi

run_step() {
    local interpreter="$1"; shift
    echo "--- $* ---"
    "$interpreter" "$@" $DRY_FLAG
    echo
}

if [[ "$ROUTE" == "a" || "$ROUTE" == "all" ]]; then
    echo "=== route a: attention kernel ladder ==="
    run_step "$HF_PY" inference/a0_kernel_ladder.py --mode correctness
    run_step "$HF_PY" inference/a0_kernel_ladder.py --mode timing --compare-sdpa
fi

if [[ "$ROUTE" == "b" || "$ROUTE" == "all" ]]; then
    echo "=== route b: inference logbook (hf stack) ==="
    run_step "$HF_PY" inference/b0_hf_baseline.py --quantizations bf16 int8 nf4
    run_step "$HF_PY" inference/b0_hf_baseline.py --quantizations bf16 --attn-impls sdpa eager
    run_step "$HF_PY" inference/b1_kv_cache.py
    for quant in bf16 int8 nf4; do
        run_step "$HF_PY" inference/eval_mcqa.py --quantization "$quant"
    done

    echo "=== route b: inference logbook (vllm stack) ==="
    run_step "$VLLM_PY" inference/b2_vllm.py --mode single
    run_step "$VLLM_PY" inference/b2_vllm.py --mode batch-sweep
    run_step "$VLLM_PY" inference/b2_vllm.py --mode specdec
fi

if [[ $DRY_RUN -eq 0 ]]; then
    echo "checking that every documented number still resolves"
    "$HF_PY" scripts/check_traceability.py
fi
