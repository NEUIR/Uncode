#!/usr/bin/env bash
# pip install -r requirements.txt
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DEVICE="${DEVICE:-cuda:0}"
MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"
RESULTS_DIR="${RESULTS_DIR:-${SCRIPT_DIR}/results}"
INIT_UNMASK_RATIO="${INIT_UNMASK_RATIO:-0.75}"
LOOP_STEPS="${LOOP_STEPS:-128}"
UNMASK_K="${UNMASK_K:-1}"
mkdir -p "${RESULTS_DIR}"

export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true

echo "---------------------------ReMDM---------------------------"

echo "---------------------------Eval HumanEval---------------------------"

python "${SCRIPT_DIR}/eval_remdm.py" \
    --task 'humaneval' \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 256 \
    --init_unmask_ratio "${INIT_UNMASK_RATIO}" \
    --loop_steps "${LOOP_STEPS}" \
    --unmask_k "${UNMASK_K}" \
    --data_path "${REPO_ROOT}/data/humaneval.jsonl" \
    --result_path "${RESULTS_DIR}/humaneval_remdm"

python "${REPO_ROOT}/utils/judge_python_code.py" \
    --folder_path "${RESULTS_DIR}/humaneval_remdm" \
    --output_path "${RESULTS_DIR}/humaneval_remdm.txt"

echo "---------------------------Eval MBPP---------------------------"

python "${SCRIPT_DIR}/eval_remdm.py" \
    --task 'mbpp' \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 128 \
    --init_unmask_ratio "${INIT_UNMASK_RATIO}" \
    --loop_steps "${LOOP_STEPS}" \
    --unmask_k "${UNMASK_K}" \
    --data_path "${REPO_ROOT}/data/sanitized-mbpp.json" \
    --result_path "${RESULTS_DIR}/mbpp_remdm"

python "${REPO_ROOT}/utils/judge_python_code.py" \
    --folder_path "${RESULTS_DIR}/mbpp_remdm" \
    --output_path "${RESULTS_DIR}/mbpp_remdm.txt"

echo "---------------------------Eval MATH-500---------------------------"

python "${SCRIPT_DIR}/eval_remdm.py" \
    --task 'math500' \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 1024 \
    --init_unmask_ratio "${INIT_UNMASK_RATIO}" \
    --loop_steps "${LOOP_STEPS}" \
    --unmask_k "${UNMASK_K}" \
    --data_path "${REPO_ROOT}/data/math500.jsonl" \
    --result_path "${RESULTS_DIR}/math500_remdm.txt"

echo "---------------------------Eval Sudoku---------------------------"

python "${SCRIPT_DIR}/eval_remdm.py" \
    --task 'sudoku' \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 128 \
    --init_unmask_ratio "${INIT_UNMASK_RATIO}" \
    --loop_steps "${LOOP_STEPS}" \
    --unmask_k "${UNMASK_K}" \
    --data_path "${REPO_ROOT}/data/sudoku.csv" \
    --result_path "${RESULTS_DIR}/sudoku_remdm.txt"

echo "---------------------------Eval Countdown---------------------------"

python "${SCRIPT_DIR}/eval_remdm.py" \
    --task 'countdown' \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 128 \
    --init_unmask_ratio "${INIT_UNMASK_RATIO}" \
    --loop_steps "${LOOP_STEPS}" \
    --unmask_k "${UNMASK_K}" \
    --data_path "${REPO_ROOT}/data/countdown.jsonl" \
    --result_path "${RESULTS_DIR}/countdown_remdm.txt"

echo "---------------------------Eval GSM8k---------------------------"

accelerate launch "${SCRIPT_DIR}/eval_llada_remdm.py" \
    --tasks gsm8k \
    --num_fewshot 4 \
    --model llada_dist \
    --confirm_run_unsafe_code \
    --model_args "model_path=${MODEL_NAME},gen_length=256,init_unmask_ratio=${INIT_UNMASK_RATIO},unmask_k=${UNMASK_K},loop_steps=${LOOP_STEPS}"

echo "---------------------------Eval GPQA---------------------------"

accelerate launch "${SCRIPT_DIR}/eval_llada_remdm.py" \
    --tasks gpqa \
    --num_fewshot 5 \
    --model llada_dist \
    --confirm_run_unsafe_code \
    --model_args "model_path=${MODEL_NAME},gen_length=256,init_unmask_ratio=${INIT_UNMASK_RATIO},unmask_k=${UNMASK_K},loop_steps=${LOOP_STEPS}"
