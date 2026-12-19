#!/usr/bin/env bash
# pip install -r requirements.txt
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DEVICE="${DEVICE:-cuda:0}"
MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"
BASELINE_PATH="${BASELINE_PATH:-${REPO_ROOT}/data/baseline/reference_corpus.json}"
RESULTS_DIR="${RESULTS_DIR:-${SCRIPT_DIR}/results}"
mkdir -p "${RESULTS_DIR}"

export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true

echo "---------------------------PC-Sampler (UNCODE)---------------------------"

echo "---------------------------Eval HumanEval---------------------------"

python "${SCRIPT_DIR}/eval.py" \
    --task 'humaneval' \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 256 \
    --steps 256 \
    --block_length 256 \
    --mode pc_sampler \
    --lambd 0.25 \
    --alpha 10 \
    --baseline_name "${BASELINE_PATH}" \
    --data_path "${REPO_ROOT}/data/humaneval.jsonl" \
    --result_path "${RESULTS_DIR}/humaneval_pc_sampler"

python "${REPO_ROOT}/utils/judge_python_code.py" \
    --folder_path "${RESULTS_DIR}/humaneval_pc_sampler" \
    --output_path "${RESULTS_DIR}/humaneval_pc_sampler.txt"

echo "---------------------------Eval MBPP---------------------------"

python "${SCRIPT_DIR}/eval.py" \
    --task 'mbpp' \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 128 \
    --steps 128 \
    --block_length 128 \
    --mode pc_sampler \
    --lambd 0.25 \
    --alpha 10 \
    --baseline_name "${BASELINE_PATH}" \
    --data_path "${REPO_ROOT}/data/sanitized-mbpp.json" \
    --result_path "${RESULTS_DIR}/mbpp_pc_sampler"

python "${REPO_ROOT}/utils/judge_python_code.py" \
    --folder_path "${RESULTS_DIR}/mbpp_pc_sampler" \
    --output_path "${RESULTS_DIR}/mbpp_pc_sampler.txt"

echo "---------------------------Eval MATH-500---------------------------"

python "${SCRIPT_DIR}/eval.py" \
    --task 'math500' \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 1024 \
    --steps 1024 \
    --block_length 1024 \
    --mode pc_sampler \
    --lambd 0.25 \
    --alpha 10 \
    --baseline_name "${BASELINE_PATH}" \
    --data_path "${REPO_ROOT}/data/math500.jsonl" \
    --result_path "${RESULTS_DIR}/math500_pc_sampler.txt"

echo "---------------------------Eval Sudoku---------------------------"

python "${SCRIPT_DIR}/eval.py" \
    --task 'sudoku' \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 128 \
    --steps 128 \
    --block_length 128 \
    --mode pc_sampler \
    --lambd 0.0 \
    --alpha 10 \
    --baseline_name "${BASELINE_PATH}" \
    --data_path "${REPO_ROOT}/data/sudoku.csv" \
    --result_path "${RESULTS_DIR}/sudoku_pc_sampler.txt"

echo "---------------------------Eval Countdown---------------------------"

python "${SCRIPT_DIR}/eval.py" \
    --task 'countdown' \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 128 \
    --steps 128 \
    --block_length 128 \
    --mode pc_sampler \
    --lambd 0.5 \
    --alpha 10 \
    --baseline_name "${BASELINE_PATH}" \
    --data_path "${REPO_ROOT}/data/countdown.jsonl" \
    --result_path "${RESULTS_DIR}/countdown_pc_sampler.txt"

echo "---------------------------Eval GSM8k---------------------------"

accelerate launch "${SCRIPT_DIR}/eval_llada.py" \
    --tasks gsm8k \
    --num_fewshot 4 \
    --model llada_dist \
    --confirm_run_unsafe_code \
    --model_args "model_path=${MODEL_NAME},gen_length=256,steps=256,block_length=256,lambd=0.25,alpha=10,baseline_name=${BASELINE_PATH},mode=pc_sampler"

echo "---------------------------Eval GPQA---------------------------"

accelerate launch "${SCRIPT_DIR}/eval_llada.py" \
    --tasks gpqa \
    --num_fewshot 5 \
    --model llada_dist \
    --confirm_run_unsafe_code \
    --model_args "model_path=${MODEL_NAME},gen_length=256,steps=256,block_length=256,lambd=0.25,alpha=10,baseline_name=${BASELINE_PATH},mode=pc_sampler"
