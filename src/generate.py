import math
import torch
import numpy as np
import torch.nn.functional as F
import os, sys

current_script_path = os.path.abspath(__file__)
scripts_dir = os.path.dirname(current_script_path)
project_root = os.path.dirname(scripts_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

DEFAULT_LLADA_VOCAB_SIZE = 126464
BASE_LINE = None
_BASELINE_CACHE = {}


def _get_model_device(model, default_device="cpu"):
    if model is None:
        return torch.device(default_device)
    if hasattr(model, "device") and model.device is not None:
        return torch.device(model.device)
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return torch.device(default_device)


def _resolve_baseline_path(baseline_name):
    raw_path = os.fspath(baseline_name)
    candidates = [
        raw_path,
        os.path.join(project_root, raw_path),
        os.path.join(project_root, "data", raw_path),
    ]
    if raw_path.startswith("../data/") or raw_path.startswith("..\\data\\"):
        candidates.append(os.path.join(project_root, raw_path[3:]))
    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    return raw_path


def clear_baseline_cache():
    """Clear the in-memory reference corpus cache."""
    global BASE_LINE
    _BASELINE_CACHE.clear()
    BASE_LINE = None

def entropy_function(probabilities):
    if probabilities.dim() != 3:
        raise ValueError("Input tensor 'probabilities' must be a 3D tensor with shape [batch_size, sequence_len, vocab_size]")
    epsilon = 1e-12
    probs_safe = probabilities.clone() + epsilon
    entropy = torch.sum(probabilities.clone() * torch.log(probs_safe), dim=-1)
    return entropy

def margin_function(probabilities):
    if probabilities.dim() != 3:
        raise ValueError("Input tensor 'probabilities' must be a 3D tensor with shape [batch_size, sequence_len, vocab_size]")
    sorted_probs, _ = torch.sort(probabilities, dim=-1, descending=True)
    top1_probs = sorted_probs[:, :, 0]
    top2_probs = sorted_probs[:, :, 1]
    confidence = top1_probs - top2_probs
    return confidence

def pc_sampler_function(
    probabilities: torch.Tensor,
    token_ids: torch.Tensor,
    lambda_val: float,
    alpha: float,
    bg_freq_tensor: torch.Tensor
) -> torch.Tensor:
    
    if probabilities.shape != token_ids.shape:
        raise ValueError(
            f"probabilities.shape: {probabilities.shape}, token_ids.shape: {token_ids.shape} must be equal"
        )

    device = probabilities.device
    if bg_freq_tensor.device != device:
        bg_freq_tensor = bg_freq_tensor.to(device)
    sequence_len = probabilities.shape[1]
    f_bg_tensor = bg_freq_tensor[token_ids]
    epsilon = 1e-9
    cross_entropy_scores = -probabilities * torch.log(f_bg_tensor + epsilon)
    cross_entropy_scores = torch.clamp(cross_entropy_scores, max=alpha)
    positions = torch.arange(sequence_len, device=device, dtype=torch.float32)
    positional_bias = torch.exp(-lambda_val * positions)
    final_scores = positional_bias * cross_entropy_scores

    return final_scores

def linear_position(
    probabilities: torch.Tensor,
    token_ids: torch.Tensor,
    lambda_val: float,
    alpha: float,
    bg_freq_tensor: torch.Tensor
) -> torch.Tensor:

    if probabilities.shape != token_ids.shape:
        raise ValueError(
            f"probabilities.shape: {probabilities.shape}, token_ids.shape: {token_ids.shape} must be equal"
        )
    device = probabilities.device
    if bg_freq_tensor.device != device:
        bg_freq_tensor = bg_freq_tensor.to(device)
    batch_size, sequence_len = probabilities.shape
    f_bg_tensor = bg_freq_tensor[token_ids]
    epsilon = 1e-9
    cross_entropy_scores = -probabilities * torch.log(f_bg_tensor + epsilon)
    confidence = torch.clamp(cross_entropy_scores, max=alpha)
    conf_max = confidence.max(dim=1, keepdim=True)[0]
    conf_min = confidence.min(dim=1, keepdim=True)[0]
    denom = conf_max - conf_min
    denom[denom < 1e-9] = 1e-9
    confidence_normalized = (confidence - conf_min) / denom
    positions = torch.arange(sequence_len, device=device, dtype=torch.float32)
    positional_bias = (sequence_len - positions) / sequence_len
    final_scores = (1 - lambda_val) * confidence_normalized + lambda_val * positional_bias
    return final_scores

def load_baseline(model, baseline_name, vocab_size=None, device=None):
    """Load background token-frequency prior tensor for UNCODE / PC-Sampler.

    Supports both ``p_baseline_dict`` and ``token_frequency_dict`` JSON keys,
    dynamically sizes the tensor to ``max(vocab_size, max_id + 1)`` (so both
    LLaDA 126k and Dream 152k vocabularies load cleanly), and caches tensors
    per ``(resolved_path, target_vocab_size)``.
    """
    global BASE_LINE
    target_device = torch.device(device) if device is not None else _get_model_device(model)
    resolved_path = _resolve_baseline_path(baseline_name)

    if vocab_size is not None:
        requested_vocab = int(vocab_size)
    else:
        model_vocab = getattr(getattr(model, "config", None), "vocab_size", None)
        requested_vocab = int(model_vocab) if isinstance(model_vocab, int) and model_vocab > 0 else DEFAULT_LLADA_VOCAB_SIZE

    cache_key = (resolved_path, requested_vocab, str(target_device))
    if cache_key in _BASELINE_CACHE:
        BASE_LINE = _BASELINE_CACHE[cache_key]
        return BASE_LINE

    from utils.load_json_or_jsonl import load_json_or_jsonl
    raw_data = load_json_or_jsonl(resolved_path)
    if not isinstance(raw_data, dict):
        raise ValueError(f"Expected JSON object in baseline file '{resolved_path}', got {type(raw_data).__name__}.")

    if "num_token" not in raw_data:
        raise KeyError(f"Baseline file '{resolved_path}' is missing required key 'num_token'.")
    token_num_ = raw_data["num_token"]
    if not isinstance(token_num_, (int, float)) or token_num_ <= 0:
        raise ValueError(f"'num_token' in '{resolved_path}' must be positive, got {token_num_!r}.")

    if "p_baseline_dict" in raw_data:
        raw_freq = raw_data["p_baseline_dict"]
    elif "token_frequency_dict" in raw_data:
        raw_freq = raw_data["token_frequency_dict"]
    else:
        raise KeyError(
            f"Baseline file '{resolved_path}' must contain 'p_baseline_dict' or 'token_frequency_dict'."
        )

    int_keys = [int(k) for k in raw_freq.keys()]
    max_id = max(int_keys) if int_keys else -1
    target_vocab_size = max(requested_vocab, max_id + 1)

    exact_cache_key = (resolved_path, target_vocab_size, str(target_device))
    if exact_cache_key in _BASELINE_CACHE:
        tensor = _BASELINE_CACHE[exact_cache_key]
        _BASELINE_CACHE[cache_key] = tensor
        BASE_LINE = tensor
        return tensor

    tensor = torch.full((target_vocab_size,), 1.0 / token_num_, device=target_device, dtype=torch.float32)
    if int_keys:
        keys = torch.tensor(int_keys, device=target_device, dtype=torch.long)
        values = torch.tensor([v / token_num_ for v in raw_freq.values()], device=target_device, dtype=torch.float32)
        tensor.scatter_(0, keys, values)

    _BASELINE_CACHE[cache_key] = tensor
    _BASELINE_CACHE[exact_cache_key] = tensor
    BASE_LINE = tensor
    return tensor

def add_gumbel_noise(logits, temperature):
    '''
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    '''
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens

def get_transfer_index(logits, temperature, remasking, mask_index, x, num_transfer_tokens, threshold=None):
    logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1) # b, l

    if remasking == 'low_confidence':
        p = F.softmax(logits.to(torch.float64), dim=-1)
        x0_p = torch.squeeze(
            torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
    elif remasking == 'random':
        x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
    else:
        raise NotImplementedError(remasking)
    
    x0 = torch.where(mask_index, x0, x)
    confidence = torch.where(mask_index, x0_p, -np.inf)

    transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
    if threshold is not None:
        num_transfer_tokens = mask_index.sum(dim=1, keepdim=True)
    for j in range(confidence.shape[0]):
        _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j])
        transfer_index[j, select_index] = True
        if threshold is not None:
            for k in range(1, num_transfer_tokens[j]):
                if confidence[j, select_index[k]] < threshold:
                    transfer_index[j, select_index[k]] = False
    return x0, transfer_index

def get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, num_transfer_tokens, factor=1):
    logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1) # b, l
    if remasking == 'low_confidence':
        p = F.softmax(logits.to(torch.float64), dim=-1)
        x0_p = torch.squeeze(
            torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
    elif remasking == 'random':
        x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
    else:
        raise NotImplementedError(remasking)
    
    x0 = torch.where(mask_index, x0, x)
    confidence = torch.where(mask_index, x0_p, -np.inf)

    transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
    num_transfer_tokens = mask_index.sum(dim=1, keepdim=True)
    
    for j in range(confidence.shape[0]):
        ns=list(range(1,num_transfer_tokens[j]+1))
        es=[factor/(n+1) for n in ns]
        threshs=[1-e for e in es]

        # at least one token is transferred
        threshs[0]=-1
        sorted_confidence=torch.sort(confidence[j][mask_index[j]],dim=-1,descending=True)[0]
        assert len(sorted_confidence)==len(threshs)
        for top_i in range(len(threshs)):
            if sorted_confidence[top_i]<threshs[top_i]:
                break

        if top_i == 0 or top_i == len(threshs)-1:
            top_i+=1

        _, select_index = torch.topk(confidence[j], k=top_i)
        transfer_index[j, select_index] = True

    return x0, transfer_index

@torch.no_grad()
def generate(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336, return_order=False):

    device = _get_model_device(model, default_device=prompt.device)
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt.shape[1]] = prompt.to(device).clone()
    prompt_index = (x != mask_id)
    if return_order:
        orders = {}
    
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    
    assert steps % num_blocks == 0
    steps = steps // num_blocks
    
    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length:prompt.shape[1] + (num_block + 1) * block_length] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        for i in range(steps):
            mask_index = (x == mask_id)
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)
            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)
            
            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)
            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
                if return_order:
                    if num_block+1 not in orders:
                        orders[num_block+1] = []
                    orders[num_block+1].append((select_index-prompt.shape[1]).tolist())
            x[transfer_index] = x0[transfer_index]
    if return_order:
        return x, orders        
    return x

@torch.no_grad()
def generate_with_pc_sampler(model, prompt, steps=128, gen_length=128, block_length=128, lambd=1, alpha=1, baseline_name='P_baseline.json', temperature=0.,
                  cfg_scale=0., remasking='low_confidence', mask_id=126336, return_order=False):
    
    device = _get_model_device(model, default_device=prompt.device)
    bg_freq = load_baseline(model, baseline_name, device=device)
    if return_order:
        orders = {}
    
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt.shape[1]] = prompt.to(device).clone()

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        for i in range(steps):
            mask_index = (x == mask_id)
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits

            if logits.shape[-1] > bg_freq.shape[0]:
                bg_freq = load_baseline(model, baseline_name, vocab_size=logits.shape[-1], device=device)

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1) # b, l

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            
            x0_p = pc_sampler_function(
                probabilities=x0_p[:, prompt.shape[1] + num_block * block_length:prompt.shape[1] + (num_block + 1) * block_length],
                token_ids=x0[:, prompt.shape[1] + num_block * block_length:prompt.shape[1] + (num_block + 1) * block_length],
                lambda_val=lambd,
                alpha=alpha,
                bg_freq_tensor=bg_freq
            )
            
            confidence = torch.where(mask_index[:, prompt.shape[1] + num_block * block_length:prompt.shape[1] + (num_block + 1) * block_length], x0_p, -np.inf)
            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index+prompt.shape[1]+num_block*block_length] = True
                if return_order:
                    if num_block+1 not in orders:
                        orders[num_block+1] = []
                    orders[num_block+1].append((select_index + num_block * block_length).tolist())
            x[transfer_index] = x0[transfer_index]
    if return_order:
        return x, orders
    return x

@torch.no_grad()
def generate_with_eb_sampler(model, prompt, gamma=0.1, gen_length=128, temperature=0.,
                       cfg_scale=0., mask_id=126336):
    
    device = _get_model_device(model, default_device=prompt.device)
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt.shape[1]] = prompt.to(device).clone()
    prompt_index = (x != mask_id)

    while (x == mask_id).any():
        
        mask_index = (x == mask_id)
        
        if cfg_scale > 0.:
            un_x = x.clone()
            un_x[prompt_index] = mask_id
            x_ = torch.cat([x, un_x], dim=0)
            logits = model(x_).logits
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
        else:
            logits = model(x).logits

        logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
        predicted_tokens = torch.argmax(logits_with_noise, dim=-1)
        masked_logits = logits[mask_index]
        
        err_proxy = torch.distributions.Categorical(logits=masked_logits).entropy()

        masked_token_indices = mask_index.nonzero(as_tuple=True)[1]
        sorted_err_indices = torch.argsort(err_proxy)
        sorted_indices = masked_token_indices[sorted_err_indices]
        
        sorted_entropies = err_proxy[sorted_err_indices]
        
        acc_entropy = torch.cumsum(sorted_entropies, dim=0)
        cummax_entropy = torch.cummax(sorted_entropies, dim=0).values
        
        k = (acc_entropy - cummax_entropy <= gamma).sum()
        
        num_masks_available = len(sorted_indices)
        k = torch.clamp(k, min=1, max=num_masks_available)

        indices_to_unmask = sorted_indices[:k]
        
        x[0, indices_to_unmask] = predicted_tokens[0, indices_to_unmask]

    return x

@ torch.no_grad()
def generate_with_fast_dllm(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
             remasking='low_confidence', mask_id=126336, threshold=None, factor=None):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence' or 'random'.
        mask_id: The toke id of [MASK] is 126336.
    '''
    device = _get_model_device(model, default_device=prompt.device)
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt.shape[1]] = prompt.to(device).clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0
    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        i = 0
        while True:
            nfe += 1
            mask_index = (x == mask_id)
            logits = model(x).logits
            mask_index[:, prompt.shape[1] + (num_block + 1) * block_length:] = 0
            if factor is None:
                x0, transfer_index = get_transfer_index(logits, temperature, remasking, mask_index, x, num_transfer_tokens[:, i] if threshold is None else None, threshold)
            else:
                x0, transfer_index = get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, None, factor)
            x[transfer_index] = x0[transfer_index]
            i += 1
            if (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length] == mask_id).sum() == 0:
                break
    return x, nfe

@torch.no_grad()
def generate_with_entropy(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
                            cfg_scale=0., remasking='low_confidence', mask_id=126336, return_order=False):
    device = _get_model_device(model, default_device=prompt.device)
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt.shape[1]] = prompt.to(device).clone()
    if return_order:
        orders = {}

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        for i in range(steps):
            mask_index = (x == mask_id)
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)  # b, l

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)  # b, l
            else:
                raise NotImplementedError(remasking)

            x0 = torch.where(mask_index, x0, x)
            x0_p = entropy_function(p[:, prompt.shape[1]:])
            x0_p[:, (num_block + 1) * block_length:] = -np.inf
            confidence = torch.where(mask_index[:, prompt.shape[1]:], x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index + prompt.shape[1]] = True
                if return_order:
                    if num_block+1 not in orders:
                        orders[num_block+1] = []
                    orders[num_block+1].append(select_index.tolist())
            x[transfer_index] = x0[transfer_index]
    if return_order:
        return x, orders
    return x

@torch.no_grad()
def generate_with_margin(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
                            cfg_scale=0., remasking='low_confidence', mask_id=126336, return_order=False):
    device = _get_model_device(model, default_device=prompt.device)
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt.shape[1]] = prompt.to(device).clone()
    if return_order:
        orders = {}

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        for i in range(steps):
            mask_index = (x == mask_id)
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)  # b, l

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)  # b, l
            else:
                raise NotImplementedError(remasking)

            x0 = torch.where(mask_index, x0, x)
            x0_p = margin_function(p[:, prompt.shape[1]:])
            x0_p[:, (num_block + 1) * block_length:] = -np.inf
            confidence = torch.where(mask_index[:, prompt.shape[1]:], x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index + prompt.shape[1]] = True
                if return_order:
                    if num_block+1 not in orders:
                        orders[num_block+1] = []
                    orders[num_block+1].append(select_index.tolist())
            x[transfer_index] = x0[transfer_index]
    if return_order:
        return x, orders
    return x

@torch.no_grad()
def generate_with_linear_position(model, prompt, steps=128, gen_length=128, block_length=128, lambd=1, alpha=1, baseline_name='P_baseline.json', temperature=0.,
                  cfg_scale=0., remasking='low_confidence', mask_id=126336, return_order=False):
    
    device = _get_model_device(model, default_device=prompt.device)
    bg_freq = load_baseline(model, baseline_name, device=device)
    
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt.shape[1]] = prompt.to(device).clone()
    if return_order:
        orders = {}

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        for i in range(steps):
            mask_index = (x == mask_id)
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits

            if logits.shape[-1] > bg_freq.shape[0]:
                bg_freq = load_baseline(model, baseline_name, vocab_size=logits.shape[-1], device=device)

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1) # b, l

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            
            x0_p = linear_position(
                probabilities=x0_p[:, prompt.shape[1] + num_block * block_length:prompt.shape[1] + (num_block + 1) * block_length],
                token_ids=x0[:, prompt.shape[1] + num_block * block_length:prompt.shape[1] + (num_block + 1) * block_length],
                lambda_val=lambd,
                alpha=alpha,
                bg_freq_tensor=bg_freq
            )
            
            confidence = torch.where(mask_index[:, prompt.shape[1] + num_block * block_length:prompt.shape[1] + (num_block + 1) * block_length], x0_p, -np.inf)
            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index+prompt.shape[1]+num_block*block_length] = True
                if return_order:
                    if num_block+1 not in orders:
                        orders[num_block+1] = []
                    orders[num_block+1].append((select_index + num_block * block_length).tolist())
            x[transfer_index] = x0[transfer_index]
    if return_order:
        return x, orders
    return x

@torch.no_grad()
def generate_with_remdm(model, prompt, gen_length=32, init_unmask_ratio=0.875, unmask_k=1, loop_steps=32, temperature=0., cfg_scale=0., remasking='low_confidence', mask_id=126336, tokenizer=None):
    assert 0.0 <= init_unmask_ratio <= 1.0, "init_unmask_ratio must be between 0 and 1"
    num_initial_tokens_float = gen_length * init_unmask_ratio
    assert math.isclose(num_initial_tokens_float, round(num_initial_tokens_float), abs_tol=1e-6), "gen_length * init_unmask_ratio must be an integer"
    num_initial_tokens = int(round(num_initial_tokens_float))
    assert gen_length % unmask_k == 0, "gen_length must be divisible by unmask_k"
    assert num_initial_tokens % unmask_k == 0, "init_unmask_ratio * gen_length must be divisible by unmask_k"
    device = _get_model_device(model, default_device=prompt.device)
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt.shape[1]] = prompt.to(device).clone()
    prompt_index = (x != mask_id)
    num_loops = num_initial_tokens // unmask_k
    for _ in range(num_loops):
        mask_index = (x == mask_id)
        if not mask_index.any():
            break

        if cfg_scale > 0.:
            un_x = x.clone()
            un_x[prompt_index] = mask_id
            x_ = torch.cat([x, un_x], dim=0)
            logits = model(x_).logits
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
        else:
            logits = model(x).logits
        logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
        x0 = torch.argmax(logits_with_noise, dim=-1)
        p = F.softmax(logits, dim=-1)
        x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
        confidence = torch.where(mask_index, x0_p, -torch.inf)
        _, select_indices = torch.topk(confidence, k=unmask_k)
        x[0, select_indices] = x0[0, select_indices]
    for _ in range(loop_steps):
        unmasked_gen_index = (x != mask_id) & (~prompt_index)
        num_unmasked_gen = torch.sum(unmasked_gen_index).item()
        if num_unmasked_gen == 0:
            continue
        current_remask_k = min(unmask_k, num_unmasked_gen)
        if cfg_scale > 0.:
            un_x = x.clone()
            un_x[prompt_index] = mask_id
            x_ = torch.cat([x, un_x], dim=0)
            logits = model(x_).logits
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
        else:
            logits = model(x).logits
        p = F.softmax(logits, dim=-1)
        current_token_p = torch.gather(p, dim=-1, index=x.unsqueeze(-1)).squeeze(-1)
        confidence = torch.where(unmasked_gen_index, current_token_p, torch.inf)
        _, remask_indices = torch.topk(confidence, k=current_remask_k, largest=False)
        x[0, remask_indices] = mask_id
        mask_index_after_remask = (x == mask_id)
        if cfg_scale > 0.:
            un_x = x.clone()
            un_x[prompt_index] = mask_id
            x_ = torch.cat([x, un_x], dim=0)
            logits = model(x_).logits
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
        else:
            logits = model(x).logits
        logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
        x0 = torch.argmax(logits_with_noise, dim=-1)
        p_new = F.softmax(logits, dim=-1)
        x0_p_new = torch.gather(p_new, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
        confidence_for_unmasking = torch.where(mask_index_after_remask, x0_p_new, -torch.inf)
        _, unmask_indices = torch.topk(confidence_for_unmasking, k=current_remask_k)
        x[0, unmask_indices] = x0[0, unmask_indices]
    while (x == mask_id).any():
        mask_index = (x == mask_id)
        num_masked_left = torch.sum(mask_index).item()
        if num_masked_left == 0:
            break
        current_unmask_k = min(unmask_k, num_masked_left)
        if cfg_scale > 0.:
            un_x = x.clone()
            un_x[prompt_index] = mask_id
            x_ = torch.cat([x, un_x], dim=0)
            logits = model(x_).logits
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
        else:
            logits = model(x).logits
        logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
        x0 = torch.argmax(logits_with_noise, dim=-1)
        p = F.softmax(logits, dim=-1)
        x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
        confidence = torch.where(mask_index, x0_p, -torch.inf)
        _, select_indices = torch.topk(confidence, k=current_unmask_k)
        x[0, select_indices] = x0[0, select_indices]
    return x
