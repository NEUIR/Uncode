import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from collections import Counter
from queue import Queue
from typing import Any, Dict, List, Optional, Tuple

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional dependency fallback
    def tqdm(iterable=None, **kwargs):
        return iterable

try:
    from transformers import AutoTokenizer, PreTrainedTokenizer
except ImportError:  # pragma: no cover - optional dependency fallback
    AutoTokenizer = None
    PreTrainedTokenizer = Any

# --- Smart Chunk Configuration ---
# Multiplier for tasks per CPU core. For example, 4 means 4 tasks per core to keep CPUs busy
CHUNKS_PER_WORKER = 4
# Minimum and maximum chunk sizes to prevent extreme cases with very small or large files
MIN_CHUNK_SIZE = 100
MAX_CHUNK_SIZE = 20000


def process_chunk(
    lines_chunk: List[str],
    tokenizer: PreTrainedTokenizer,
    keys_to_process: List[str],
    pos_queue: Queue,
    show_progress: bool = True,
) -> Tuple[Counter, int]:
    """Process a chunk of lines from a JSONL file.

    Args:
        lines_chunk: List of lines from the JSONL file.
        tokenizer: Tokenizer exposing ``encode(text, add_special_tokens=False)``.
        keys_to_process: List of JSON keys to extract text from.
        pos_queue: Queue to manage progress bar positions.
        show_progress: Whether to display tqdm worker progress bars.

    Returns:
        Tuple containing ``(token_counts, total_tokens)``.
    """
    position = pos_queue.get()
    try:
        local_token_counts: Counter = Counter()
        local_total_tokens = 0

        iterable = (
            tqdm(
                lines_chunk,
                desc=f"Worker {position:02d}",
                position=position,
                leave=False,
                dynamic_ncols=True,
            )
            if show_progress
            else lines_chunk
        )

        for line in iterable:
            line = line.strip()
            if not line:
                continue
            try:
                data_obj = json.loads(line)
                combined_text = "".join(
                    f"{data_obj[key]} "
                    for key in keys_to_process
                    if key in data_obj and isinstance(data_obj[key], str)
                )
                if combined_text:
                    token_ids = tokenizer.encode(combined_text, add_special_tokens=False)
                    local_token_counts.update(token_ids)
                    local_total_tokens += len(token_ids)
            except json.JSONDecodeError:
                if show_progress and hasattr(iterable, "write"):
                    iterable.write("Warning: Could not decode JSON line")
            except Exception as e:
                if show_progress and hasattr(iterable, "write"):
                    iterable.write(f"Warning: Error processing line - {str(e)}")
    finally:
        pos_queue.put(position)

    return local_token_counts, local_total_tokens


def compute_token_frequencies(
    tokenizer: PreTrainedTokenizer,
    jsonl_file_path: str,
    keys_to_process: List[str],
    output_json_path: Optional[str] = None,
    num_workers: Optional[int] = None,
    max_samples: Optional[int] = None,
    model_name: str = "",
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Compute (and optionally save/accumulate) token frequencies from a JSONL corpus."""
    if not os.path.exists(jsonl_file_path):
        raise FileNotFoundError(f"Dataset file '{jsonl_file_path}' not found.")

    if num_workers is None or num_workers < 1:
        num_workers = os.cpu_count() or 4

    total_tokens: int = 0
    token_counts: Counter = Counter()

    if output_json_path and os.path.exists(output_json_path):
        try:
            with open(output_json_path, "r", encoding="utf-8") as f:
                existing_data: Dict[str, Any] = json.load(f)
            existing_dict = existing_data.get("p_baseline_dict") or existing_data.get("token_frequency_dict")
            if "num_token" in existing_data and isinstance(existing_dict, dict):
                total_tokens = int(existing_data.get("num_token", 0))
                token_counts = Counter({int(k): v for k, v in existing_dict.items()})
                print(
                    f"Loaded historical data. Current total tokens: {total_tokens:,}, "
                    f"Token types: {len(token_counts):,}"
                )
            else:
                print(f"Warning: '{output_json_path}' has unexpected format. Starting fresh.")
        except (json.JSONDecodeError, OSError, ValueError) as e:
            print(f"Warning: Could not read historical file '{output_json_path}'. Starting fresh. Error: {e}")

    lines: List[str] = []
    with open(jsonl_file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            lines.append(line)
            if max_samples is not None and len(lines) >= max_samples:
                break

    total_lines = len(lines)
    if total_lines == 0:
        raise ValueError(f"The input file '{jsonl_file_path}' is empty.")

    target_num_chunks = num_workers * CHUNKS_PER_WORKER
    calculated_chunk_size = math.ceil(total_lines / target_num_chunks)
    chunk_size = max(MIN_CHUNK_SIZE, min(calculated_chunk_size, MAX_CHUNK_SIZE))
    if total_lines < chunk_size:
        chunk_size = total_lines

    pos_queue: Queue = Queue()
    for i in range(num_workers):
        pos_queue.put(i + 1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(
                process_chunk,
                lines[start : start + chunk_size],
                tokenizer,
                keys_to_process,
                pos_queue,
                show_progress,
            )
            for start in range(0, total_lines, chunk_size)
        ]

        completed = concurrent.futures.as_completed(futures)
        if show_progress:
            completed = tqdm(completed, total=len(futures), desc="Overall Progress", position=0, dynamic_ncols=True)

        for future in completed:
            local_counts, local_total = future.result()
            token_counts.update(local_counts)
            total_tokens += local_total

    final_output: Dict[str, Any] = {
        "num_token": total_tokens,
        "p_baseline_dict": {str(token_id): count for token_id, count in token_counts.items()},
        "metadata": {
            "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_used": model_name,
            "processed_keys": keys_to_process,
            "samples_processed": total_lines,
        },
    }

    if output_json_path:
        parent_dir = os.path.dirname(os.path.abspath(output_json_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(final_output, f, indent=4, ensure_ascii=False)
        print(f"Results successfully saved to: '{output_json_path}'")
        print(f"Final total tokens: {total_tokens:,}")
        print(f"Final token types: {len(token_counts):,}")

    return final_output


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(
        description="Calculate background token frequency prior (p_baseline) from a JSONL corpus."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Hugging Face tokenizer / model name (e.g. 'GSAI-ML/LLaDA-8B-Instruct').",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to the input JSONL dataset file.",
    )
    parser.add_argument(
        "--keys",
        type=str,
        default="prompt,response",
        help="Comma-separated JSON keys to extract text from (default: 'prompt,response').",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(repo_root, "data", "baseline", "custom_reference_corpus.json"),
        help="Path to save the output baseline JSON file (accumulates if exists).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 4,
        help="Number of parallel worker threads.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on the number of JSONL samples to process.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    return parser


def calculate_token_frequencies(argv: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
    """CLI / interactive entrypoint for calculating reference corpus token frequencies.

    When ``--model`` and ``--dataset`` are provided via CLI flags, runs non-interactively.
    When invoked with no arguments, preserves the original interactive prompt workflow.
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    model_name = args.model
    jsonl_file_path = args.dataset
    output_json_path = args.output
    keys_to_process_str = args.keys
    num_workers = args.workers
    max_samples = args.max_samples

    # Interactive fallback when required CLI args are not provided
    if model_name is None and jsonl_file_path is None:
        print("--- Token Frequency Calculator (Smart Chunking Version) ---")
        model_name = input("Enter Hugging Face model name (e.g., 'GSAI-ML/LLaDA-8B-Instruct'): ")
        jsonl_file_path = input("Enter full path to the dataset JSONL file: ")
        keys_to_process_str = input("Enter keys to process, separated by commas (e.g., 'prompt,response'): ")
        output_json_path = input("Enter path to save results JSON file (will accumulate if exists): ")
        default_workers = os.cpu_count() or 4
        num_workers_str = input(f"Enter number of workers (default: {default_workers}): ")
        try:
            num_workers = int(num_workers_str) if num_workers_str else default_workers
        except ValueError:
            print(f"Invalid input, using default number of workers: {default_workers}")
            num_workers = default_workers
    elif not model_name or not jsonl_file_path:
        parser.error("Both --model and --dataset must be provided when running non-interactively.")

    if AutoTokenizer is None:
        raise ImportError(
            "transformers is required to load Hugging Face tokenizers. Install it via `pip install transformers`."
        )

    print(f"Loading tokenizer: '{model_name}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    print("Tokenizer loaded successfully.")

    keys_to_process = [key.strip() for key in keys_to_process_str.split(",") if key.strip()]
    return compute_token_frequencies(
        tokenizer=tokenizer,
        jsonl_file_path=jsonl_file_path,
        keys_to_process=keys_to_process,
        output_json_path=output_json_path,
        num_workers=num_workers,
        max_samples=max_samples,
        model_name=model_name,
        show_progress=not args.no_progress,
    )


if __name__ == "__main__":
    calculate_token_frequencies()
