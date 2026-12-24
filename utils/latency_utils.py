"""Batch-one cached greedy generation on fixed, non-overlapping WikiText prompts."""

import csv
import json
import math
from pathlib import Path
import statistics

import torch
from transformers.cache_utils import DynamicCache


def _statistics(values):
    ordered = sorted(values)
    if any(not math.isfinite(x) or x <= 0 for x in ordered):
        raise ValueError("Expected finite, positive CUDA timings")
    return {
        "mean": statistics.mean(ordered),
        "median": statistics.median(ordered),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "std": statistics.pstdev(ordered),
    }


def _measure_prompt(model, prompt, output_tokens, events):
    start, first, end = events
    cache = DynamicCache()
    start.record()
    token = prompt
    for step in range(output_tokens):
        # The first call consumes the entire prompt. Subsequent calls consume one
        # generated token each, even if EOS occurs. No token transfers to the CPU.
        output = model(
            input_ids=token, past_key_values=cache, use_cache=True,
            num_logits_to_keep=1, return_dict=True,
        )
        cache = output.past_key_values
        token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        if step == 0:
            first.record()
    end.record()
    end.synchronize()
    if cache is None or cache.get_seq_length() != prompt.shape[1] + output_tokens - 1:
        raise RuntimeError("Unexpected KV cache length after generation")
    return start.elapsed_time(first), first.elapsed_time(end) / (output_tokens - 1)


@torch.inference_mode()
def benchmark_generation(model, input_ids, args):
    length = model.seqlen
    count = args.latency_samples
    warmup = args.latency_warmup
    output_tokens = args.latency_output_tokens
    available = input_ids.numel() // length
    if count > available:
        raise ValueError(f"Requested {count} distinct prompts, only {available} full prompts available")

    # Record the layout actually installed by PTQ, including the final MLP transition.
    slots = [
        module for layer in model.model.layers
        for module in (layer.attn_low_rank_rotation, layer.mlp_low_rank_rotation)
    ]
    installed = [i for i, module in enumerate(slots) if module is not None]
    transitions = [slots[i] for i in installed]
    boundaries = getattr(args, "group_boundaries", None)
    if args.transition_rank and boundaries is not None and installed != boundaries:
        raise RuntimeError(f"Expected transitions after blocks {boundaries}, found {installed}")
    if args.transition_rank and args.layerwise and len(transitions) != 2 * len(model.model.layers):
        raise RuntimeError("Missing layer-wise low-rank transitions")
    if any(module.basis.shape[1] != args.transition_rank for module in transitions):
        raise RuntimeError("Unexpected transition rank")

    prompts = input_ids.flatten()[:count * length].reshape(count, length).cuda()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for i in range(warmup):
        index = i % count
        _measure_prompt(model, prompts[index:index + 1], output_tokens, events)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = [
        _measure_prompt(model, prompts[i:i + 1], output_tokens, events)
        for i in range(count)
    ]
    metrics = {
        "generation_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "gpu": torch.cuda.get_device_name(),
        "batch_size": 1, "prompt_tokens": length, "output_tokens": output_tokens,
        "warmup": warmup, "samples": count, "low_rank_transitions": len(transitions),
        "low_rank_transition_blocks": installed,
        "transition_rank": args.transition_rank,
        "ttft_ms": _statistics([x for x, _ in samples]),
        "ttit_ms_per_token": _statistics([y for _, y in samples]),
    }
    directory = Path(args.latency_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "latency_samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["prompt_index", "ttft_ms", "ttit_ms_per_token"])
        writer.writerows((i, *times) for i, times in enumerate(samples))
    (directory / "latency.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return metrics
