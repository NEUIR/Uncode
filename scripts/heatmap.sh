#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DEVICE="${DEVICE:-cuda:0}"
MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"
SAMPLES_NUM="${SAMPLES_NUM:-200}"

cd "${SCRIPT_DIR}"
mkdir -p heatmap_params heatmap_results

python method_comparison_heatmap.py \
    --task humaneval \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 256 \
    --steps 256 \
    --block_length 256 \
    --data_path "${REPO_ROOT}/data/humaneval.jsonl" \
    --samples_num "${SAMPLES_NUM}"

python paint_heatmap.py \
    --task humaneval \
    --data_path heatmap_params/humaneval.json

python method_comparison_heatmap.py \
    --task mbpp \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 128 \
    --steps 128 \
    --block_length 128 \
    --data_path "${REPO_ROOT}/data/sanitized-mbpp.json" \
    --samples_num "${SAMPLES_NUM}"

python paint_heatmap.py \
    --task mbpp \
    --data_path heatmap_params/mbpp.json

python method_comparison_heatmap.py \
    --task math500 \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 1024 \
    --steps 1024 \
    --block_length 1024 \
    --data_path "${REPO_ROOT}/data/math500.jsonl" \
    --samples_num "${SAMPLES_NUM}"

python paint_heatmap.py \
    --task math500 \
    --data_path heatmap_params/math500.json

python method_comparison_heatmap.py \
    --task sudoku \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 128 \
    --steps 128 \
    --block_length 128 \
    --data_path "${REPO_ROOT}/data/sudoku.csv" \
    --samples_num "${SAMPLES_NUM}"

python paint_heatmap.py \
    --task sudoku \
    --data_path heatmap_params/sudoku.json

python method_comparison_heatmap.py \
    --task countdown \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 128 \
    --steps 128 \
    --block_length 128 \
    --data_path "${REPO_ROOT}/data/countdown.jsonl" \
    --samples_num "${SAMPLES_NUM}"

python paint_heatmap.py \
    --task countdown \
    --data_path heatmap_params/countdown.json

python method_comparison_heatmap.py \
    --task gsm8k \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 256 \
    --steps 256 \
    --block_length 256 \
    --data_path "${REPO_ROOT}/data/gsm8k.jsonl" \
    --samples_num "${SAMPLES_NUM}"

python paint_heatmap.py \
    --task gsm8k \
    --data_path heatmap_params/gsm8k.json

python method_comparison_heatmap.py \
    --task gpqa \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --gen_length 256 \
    --steps 256 \
    --block_length 256 \
    --data_path "${REPO_ROOT}/data/gpqa.jsonl" \
    --samples_num "${SAMPLES_NUM}"

python paint_heatmap.py \
    --task gpqa \
    --data_path heatmap_params/gpqa.json
