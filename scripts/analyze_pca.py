#!/usr/bin/env python3
"""Prepare shared PCA and contiguous DP layouts before any timed training/evaluation."""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.pca_grouping import optimal_grouping
from utils.single_gpu import configure_single_gpu


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plot_map(path, matrix, labels, groups=None):
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    n = len(labels)
    fig = Figure(figsize=(12, 11), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    fig.colorbar(image, ax=ax, shrink=0.78, label="Subspace similarity")
    ax.set_xticks(range(n), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    ax.set_title("All block pairs" if groups is None else f"DP partition into {len(groups)} groups")
    if groups is not None:
        for index, group in enumerate(groups):
            start, size = group["start"] - 0.5, group["size"]
            ax.add_patch(Rectangle((start, start), size, size, fill=False,
                                   linewidth=1.7, edgecolor="#ff694f", clip_on=False))
            ax.text(start + size / 2, start + size / 2, str(index), ha="center", va="center",
                    fontsize=8, color="white", bbox=dict(fc="black", alpha=0.7, pad=1, ec="none"))
    fig.savefig(path, dpi=160)


def save_analysis(directory, metadata, bases, explained, similarity, groupnums):
    import torch

    n, _, k = bases.shape
    labels = [f"{i} {'Attn' if i % 2 == 0 else 'MLP'} {i // 2}" for i in range(n)]
    metadata.update(num_blocks=n, pca_top_k=k, block_labels=labels,
                    similarity="squared Frobenius norm of Ui.T @ Uj divided by k")
    torch.save({"components": bases, "explained_variance_ratio": explained},
               directory / "pca_components.pt")
    with (directory / "explained_variance.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["block", *[f"pc{i+1}" for i in range(k)], "cumulative_ratio"])
        for label, ratios in zip(labels, explained.tolist()):
            writer.writerow([label, *ratios, sum(ratios)])
    matrix = similarity.tolist()
    with (directory / "similarity_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["block", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row])
    plot_map(directory / "similarity_map.png", matrix, labels)
    save_json(directory / "calibration.json", metadata)
    for count in groupnums:
        start = time.perf_counter()
        grouping = optimal_grouping(matrix, count)
        grouping.update(dp_seconds=time.perf_counter() - start, pca_top_k=k,
                        token_sha256=metadata["token_sha256"], model=metadata["model"])
        folder = directory / f"groupnum_{count}"
        folder.mkdir()
        plot_map(folder / "grouping_map.png", matrix, labels, grouping["groups"])
        save_json(folder / "grouping.json", grouping)
        print(f"{count} groups: {grouping['group_boundaries']} (cost {grouping['dp_cost']:.6g})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--groupnums", type=int, nargs="+", required=True)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = configure_single_gpu()

    import torch
    import transformers
    from eval_utils.modeling_llama import LlamaForCausalLM
    from utils.data_utils import get_wikitext2
    from utils.pca_analysis import collect_components, subspace_similarity

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("PCA calibration requires one visible GPU")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    transformers.set_seed(args.seed)
    config = transformers.AutoConfig.from_pretrained(args.model)
    if not all(1 <= count <= 2 * config.num_hidden_layers for count in args.groupnums):
        parser.error("Each group count must lie between 1 and the number of blocks")
    metadata = {
        "model": args.model, "revision": getattr(config, "_commit_hash", None),
        "cuda_visible_devices": device, "gpu": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__), "transformers_version": transformers.__version__,
        "sites": ["self_attn.q_proj input", "mlp.gate_proj input"],
        "basis": "after fused RMSNorm, before projection, without rotation or quantization",
        "dtype": "bfloat16", "covariance": "centered across all tokens, FP32 scatter, FP64 eigensolve",
    }
    loader = get_wikitext2(model=args.model, nsamples=args.nsamples, seed=args.seed,
                           seqlen=2048, calibration_metadata=metadata)
    model = LlamaForCausalLM.from_pretrained(args.model, config=config, torch_dtype=torch.bfloat16)
    model.cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    bases, explained = collect_components(model, loader, args.top_k)
    similarity = subspace_similarity(bases)
    torch.cuda.synchronize()
    metadata.update(pca_seconds=time.perf_counter() - start,
                    pca_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
    del model
    save_analysis(args.output_dir, metadata, bases, explained, similarity, sorted(set(args.groupnums)))


if __name__ == "__main__":
    main()
