import argparse
import os
import random
import sys

import numpy as np
import torch

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional dependency fallback
    def tqdm(iterable=None, **kwargs):
        return iterable

try:
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
except ImportError:  # pragma: no cover - optional dependency fallback
    AutoModel = AutoModelForCausalLM = AutoTokenizer = None

current_script_path = os.path.abspath(__file__)
scripts_dir = os.path.dirname(current_script_path)
REPO_ROOT = os.path.dirname(scripts_dir)
project_root = REPO_ROOT
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.llama_template import llama_prompt
from utils.eval_utils import eval, load_dataset, query_extract


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_dtype(dtype_str: str):
    mapping = {
        'bfloat16': torch.bfloat16,
        'float16': torch.float16,
        'float32': torch.float32,
        'auto': 'auto',
    }
    if dtype_str not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_str}'. Choose from {list(mapping.keys())}.")
    return mapping[dtype_str]


def _default_device() -> str:
    return 'cuda:0' if torch.cuda.is_available() else 'cpu'


def _default_baseline_path() -> str:
    llada_path = os.path.join(REPO_ROOT, 'data', 'baseline', 'reference_corpus_llada.json')
    if os.path.exists(llada_path):
        return llada_path
    return os.path.join(REPO_ROOT, 'data', 'baseline', 'reference_corpus.json')


def _format_mbpp_answer(answer: str, sample: dict, extract_code_fence: bool = False) -> str:
    if extract_code_fence and '```python' in answer:
        answer = answer.split('```python')[1].split('```')[0]
    answer = answer.replace('```python', '\n').replace('```', '\n')
    entry_point = sample.get('entry_point')
    if entry_point and 'prompt' in sample:
        answer = sample['prompt'].replace(entry_point, entry_point + '_prompt') + answer
    return answer


def generate(
    model,
    tokenizer,
    input,
    task,
    steps,
    gen_length,
    block_length,
    temperature,
    mode,
    lambd,
    alpha,
    baseline_name,
    thread,
    gamma,
    num_remask_tokens,
    mask_id=126336,
    init_unmask_ratio=0.75,
    loop_steps=256,
    unmask_k=1,
):
    query = query_extract(input, task)
    m = [{"role": "user", "content": query}]
    user_input = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
    prompt = tokenizer(user_input)['input_ids']
    device = getattr(model, 'device', None)
    if device is None:
        try:
            device = next(model.parameters()).device
        except (AttributeError, StopIteration):
            device = torch.device('cpu')
    prompt = torch.tensor(prompt, device=device).unsqueeze(0)

    if mode == 'original':
        from src.generate import generate as mdm_generate
        out = mdm_generate(
            model, prompt, steps, gen_length, block_length, temperature,
            cfg_scale=0., remasking='low_confidence', mask_id=mask_id,
        )
    elif mode == 'pc_sampler':
        from src.generate import generate_with_pc_sampler
        out = generate_with_pc_sampler(
            model, prompt, steps, gen_length, block_length, lambd, alpha, baseline_name,
            temperature, cfg_scale=0., remasking='low_confidence', mask_id=mask_id,
        )
    elif mode == 'eb_sampler':
        from src.generate import generate_with_eb_sampler
        out = generate_with_eb_sampler(
            model, prompt, gamma, gen_length, temperature, cfg_scale=0., mask_id=mask_id,
        )
    elif mode == 'fast_dllm':
        from src.generate import generate_with_fast_dllm
        out = generate_with_fast_dllm(
            model, prompt, steps, gen_length, block_length, temperature,
            remasking='low_confidence', mask_id=mask_id, threshold=thread,
        )[0]
    elif mode == 'entropy':
        from src.generate import generate_with_entropy
        out = generate_with_entropy(
            model, prompt, steps, gen_length, block_length, temperature,
            cfg_scale=0., remasking='low_confidence', mask_id=mask_id,
        )
    elif mode == 'margin':
        from src.generate import generate_with_margin
        out = generate_with_margin(
            model, prompt, steps, gen_length, block_length, temperature,
            cfg_scale=0., remasking='low_confidence', mask_id=mask_id,
        )
    elif mode == 'linear':
        from src.generate import generate_with_linear_position
        out = generate_with_linear_position(
            model, prompt, steps, gen_length, block_length, lambd, alpha, baseline_name,
            temperature, cfg_scale=0., remasking='low_confidence', mask_id=mask_id,
        )
    elif mode == 'remdm':
        from src.generate import generate_with_remdm
        out = generate_with_remdm(
            model, prompt, gen_length=gen_length, init_unmask_ratio=init_unmask_ratio,
            unmask_k=unmask_k, loop_steps=loop_steps, temperature=temperature,
            cfg_scale=0., remasking='low_confidence', mask_id=mask_id, tokenizer=tokenizer,
        )
    else:
        raise NotImplementedError(f"Mode {mode} not implemented.")

    answer = tokenizer.batch_decode(out[:, prompt.shape[1]:], skip_special_tokens=True)[0]
    return answer


def llama_generate(model, tokenizer, input, task, gen_length):
    query = query_extract(input, task)
    user_input = llama_prompt(query, task)
    input_ids = tokenizer(user_input)['input_ids']
    input_ids = torch.tensor(input_ids).to(model.device).unsqueeze(0)
    prompt = input_ids
    out = model.generate(inputs=prompt, max_length=gen_length + prompt.shape[1], do_sample=False)
    answer = tokenizer.batch_decode(out[:, prompt.shape[1]:], skip_special_tokens=True)[0]
    return answer


def mistral_generate(model, tokenizer, input, task, gen_length):
    query = query_extract(input, task)
    conversation = [{"role": "user", "content": query}]
    inputs = tokenizer.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    prompt = inputs['input_ids']
    out = model.generate(**inputs, max_new_tokens=gen_length, do_sample=False)
    answer = tokenizer.batch_decode(out[:, prompt.shape[1]:], skip_special_tokens=True)[0]
    if task == 'mbpp':
        answer = _format_mbpp_answer(answer, input, extract_code_fence=True)
    return answer


def Qwen_25_generate(model, tokenizer, input, task, gen_length):
    query = query_extract(input, task)
    messages = [{"role": "user", "content": query}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    out = model.generate(**model_inputs, max_new_tokens=gen_length, do_sample=False)
    prompt = model_inputs['input_ids']
    answer = tokenizer.batch_decode(out[:, prompt.shape[1]:], skip_special_tokens=True)[0]
    if task == 'mbpp':
        answer = _format_mbpp_answer(answer, input, extract_code_fence=False)
    return answer


def main(args):
    set_seed(getattr(args, 'seed', 42))

    task = args.task
    model_name = args.model_name
    device = args.device
    gen_length = args.gen_length
    steps = args.steps
    block_length = args.block_length
    temperature = args.temperature
    mode = args.mode
    lambd = args.lambd
    alpha = args.alpha
    baseline_name = args.baseline_name
    thread = args.thread
    gamma = args.gamma
    num_remask_tokens = args.num_remask_tokens
    data_path = args.data_path
    result_path = args.result_path
    mask_id = getattr(args, 'mask_id', 126336)
    init_unmask_ratio = getattr(args, 'init_unmask_ratio', 0.75)
    loop_steps = getattr(args, 'loop_steps', 256)
    unmask_k = getattr(args, 'unmask_k', 1)
    max_samples = getattr(args, 'max_samples', None)
    torch_dtype = _resolve_dtype(getattr(args, 'dtype', 'bfloat16'))

    dataset = load_dataset(data_path, task)
    if max_samples is not None:
        dataset = dataset[:max_samples]

    if AutoTokenizer is None or AutoModel is None or AutoModelForCausalLM is None:
        raise ImportError(
            "transformers is required to run evaluation. Install via `pip install -r requirements.txt`."
        )

    print('----------------- Load model -------------------')

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model_name_lower = model_name.lower()
    if 'llada' in model_name_lower or 'dream' in model_name_lower:
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch_dtype).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch_dtype).to(device)
    model.eval()

    print('----------------- Start Answering -------------------')

    results = []
    for sample in tqdm(dataset):
        if 'llama' in model_name_lower:
            answer = llama_generate(model, tokenizer, sample, task, gen_length)
        elif 'mistral' in model_name_lower:
            answer = mistral_generate(model, tokenizer, sample, task, gen_length)
        elif 'qwen2.5' in model_name_lower:
            answer = Qwen_25_generate(model, tokenizer, sample, task, gen_length)
        else:
            answer = generate(
                model, tokenizer, sample, task, steps, gen_length, block_length,
                temperature, mode, lambd, alpha, baseline_name, thread, gamma, num_remask_tokens,
                mask_id=mask_id, init_unmask_ratio=init_unmask_ratio,
                loop_steps=loop_steps, unmask_k=unmask_k,
            )
        results.append(answer)

    eval(task, results, dataset, result_path, args)

    print('----------------- Finish -------------------')


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='humaneval')
    parser.add_argument('--model_name', type=str, default='GSAI-ML/LLaDA-8B-Instruct')
    parser.add_argument('--device', type=str, default=_default_device())
    parser.add_argument('--gen_length', type=int, default=256)
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--block_length', type=int, default=32)
    parser.add_argument('--temperature', type=float, default=0.)
    parser.add_argument('--mode', type=str, default='original')
    parser.add_argument('--lambd', type=float, default=0.25)
    parser.add_argument('--alpha', type=float, default=10)
    parser.add_argument('--baseline_name', type=str, default=_default_baseline_path())
    parser.add_argument('--thread', type=float, default=0.9)
    parser.add_argument('--gamma', type=float, default=0.01)
    parser.add_argument('--num_remask_tokens', type=int, default=10)
    parser.add_argument('--init_unmask_ratio', type=float, default=0.75)
    parser.add_argument('--loop_steps', type=int, default=256)
    parser.add_argument('--unmask_k', type=int, default=1)
    parser.add_argument('--mask_id', type=int, default=126336)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dtype', type=str, default='bfloat16', choices=['bfloat16', 'float16', 'float32', 'auto'])
    parser.add_argument('--data_path', type=str, default=os.path.join(REPO_ROOT, 'data', 'humaneval.jsonl'))
    parser.add_argument('--result_path', type=str, default=os.path.join(REPO_ROOT, 'results', 'humaneval_results'))
    return parser


if __name__ == '__main__':
    args = build_arg_parser().parse_args()
    main(args)
