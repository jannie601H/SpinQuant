# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# This code is based on QuaRot(https://github.com/spcl/QuaRot/tree/main/quarot).
# Licensed under Apache License 2.0.

from dataclasses import dataclass, field
from typing import Optional, Tuple

import argparse
import json
from pathlib import Path
import transformers
from utils.rotation_groups import validate_group_boundaries


@dataclass
class ModelArguments:
    input_model: Optional[str] = field(
        default="test-input", metadata={"help": "Input model"}
    )
    output_rotation_path: Optional[str] = field(
        default="test-output", metadata={"help": "Output rotation checkpoint path"}
    )
    optimized_rotation_path: Optional[str] = field(
        default=None, metadata={"help": "Optimized rotation checkpoint path"}
    )
    access_token: Optional[str] = field(
        default=None,
        metadata={"help": "Huggingface access token to access gated repo like Llama"},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    output_dir: Optional[str] = field(default="/tmp/output/")
    model_max_length: Optional[int] = field(
        default=2048,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)"
        },
    )


def parser_gen():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed", type=int, default=0, help="Random Seed for HuggingFace and PyTorch"
    )

    # Rotation Arguments
    parser.add_argument(
        "--rotate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="""Rotate the moodel. This will include online rotation for down-projection and
                        out-projection. Note that this does not apply rotation to the K/Q and they will be rotated
                        if we want to quantize the Keys""",
    )
    parser.add_argument(
        "--rotate_mode", type=str, default="hadamard", choices=["hadamard", "random"]
    )

    rotation_layout = parser.add_mutually_exclusive_group()
    rotation_layout.add_argument(
        "--pca_grouping", type=Path, help="Use the exact boundaries from a PCA grouping.json."
    )
    rotation_layout.add_argument(
        "--group_boundaries", type=int, nargs="*", default=None, metavar="BLOCK",
        help="Zero-based Attention/MLP block indices AFTER which to split, in increasing order. "
             "Example: --group_boundaries 3 4 5 creates four groups. "
             "An empty list creates one group; final output shares the last group.",
    )
    rotation_layout.add_argument(
        "--groupnum",
        type=int,
        default=None,
        help="Number of uniform Attention/MLP rotation groups; must divide 2*num_hidden_layers. "
             "1 is global, 2*num_hidden_layers is block-wise. The final output shares the last group. "
             "If omitted, use checkpoint metadata or the legacy global/layerwise layout.",
    )
    rotation_layout.add_argument(
        "--layerwise", 
        action=argparse.BooleanOptionalAction, 
        default=False, 
        help="Legacy A/B rotations with an independent final output rotation. Use --groupnum for new experiments.",
    )
    parser.add_argument(
        "--transition_rank", type=int, nargs="?", const=32, default=None,
        help="PTQ residual transition rank: omitted=dense, flag alone=32 (ReSpinQuant), 0=identity.",
    )
    
    parser.add_argument(
        "--rotation_seed",
        type=int,
        default=-1,
        help="Random Seed for generating random matrix!!",
    )
    parser.add_argument(
        "--fp32_had",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply Hadamard rotation in FP32 (default: False)",
    )

    # Activation Quantization Arguments
    parser.add_argument(
        "--a_bits",
        type=int,
        default=16,
        help="""Number of bits for inputs of the Linear layers. This will be
                        for all the linear layers in the model (including down-projection and out-projection)""",
    )
    parser.add_argument(
        "--a_groupsize",
        type=int,
        default=-1,
        help="Groupsize for activation quantization. Note that this should be the same as w_groupsize",
    )
    parser.add_argument(
        "--a_asym",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="ASymmetric Activation quantization (default: False)",
    )
    parser.add_argument(
        "--a_clip_ratio",
        type=float,
        default=1.0,
        help="Clip ratio for activation quantization. new_max = max * clip_ratio",
    )

    # Weight Quantization Arguments
    parser.add_argument(
        "--w_bits",
        type=int,
        default=16,
        help="Number of bits for weights of the Linear layers",
    )
    parser.add_argument(
        "--w_groupsize",
        type=int,
        default=-1,
        help="Groupsize for weight quantization. Note that this should be the same as a_groupsize",
    )
    parser.add_argument(
        "--w_asym",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="ASymmetric weight quantization (default: False)",
    )
    parser.add_argument(
        "--w_rtn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Quantize the weights using RtN. If the w_bits < 16 and this flag is not set, we use GPTQ",
    )
    parser.add_argument(
        "--w_clip",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="""Clipping the weight quantization!
                        We do not support arguments for clipping and we find the best clip ratio during the weight quantization""",
    )
    parser.add_argument(
        "--nsamples",
        type=int,
        default=128,
        help="Number of calibration data samples for GPTQ.",
    )
    parser.add_argument(
        "--percdamp",
        type=float,
        default=0.01,
        help="Percent of the average Hessian diagonal to use for dampening.",
    )
    parser.add_argument(
        "--act_order",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="act-order in GPTQ",
    )

    # General Quantization Arguments
    parser.add_argument(
        "--int8_down_proj",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use INT8 for Down Projection! If this set, both weights and activations of this layer will be in INT8",
    )

    # KV-Cache Quantization Arguments
    parser.add_argument(
        "--v_bits",
        type=int,
        default=16,
        help="""Number of bits for V-cache quantization.
                        Note that quantizing the V-cache does not need any other rotation""",
    )
    parser.add_argument("--v_groupsize", type=int, default=-1)
    parser.add_argument(
        "--v_asym",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="ASymmetric V-cache quantization",
    )
    parser.add_argument(
        "--v_clip_ratio",
        type=float,
        default=1.0,
        help="Clip ratio for v-cache quantization. new_max = max * clip_ratio",
    )

    parser.add_argument(
        "--k_bits",
        type=int,
        default=16,
        help="""Number of bits for K-cache quantization.
                        Note that quantizing the K-cache needs another rotation for the keys/queries""",
    )
    parser.add_argument("--k_groupsize", type=int, default=-1)
    parser.add_argument(
        "--k_asym",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="ASymmetric K-cache quantization",
    )
    parser.add_argument(
        "--k_pre_rope",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pre-RoPE quantization for K-cache (not Supported yet!)",
    )
    parser.add_argument(
        "--k_clip_ratio",
        type=float,
        default=1.0,
        help="Clip ratio for k-cache quantization. new_max = max * clip_ratio",
    )

    # Save/Load Quantized Model Arguments
    parser.add_argument(
        "--load_qmodel_path",
        type=str,
        default=None,
        help="Load the quantized model from the specified path!",
    )
    parser.add_argument(
        "--save_qmodel_path",
        type=str,
        default=None,
        help="Save the quantized model to the specified path!",
    )
    parser.add_argument(
        "--export_to_et",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Export the quantized model to executorch and save in save_qmodel_path",
    )

    # Experiments Arguments
    parser.add_argument("--latency_dir", help="Benchmark cached generation and write results here after PPL.")
    parser.add_argument("--latency_samples", type=int, default=100)
    parser.add_argument("--latency_warmup", type=int, default=20)
    parser.add_argument("--latency_output_tokens", type=int, default=128)
    parser.add_argument(
        "--capture_layer_io",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Capture the input and output of the specified decoder layer and dump into a file",
    )
    parser.add_argument(
        "--layer_idx", type=int, default=10, help="Which decoder layer to capture"
    )

    args, unknown = parser.parse_known_args()

    if args.pca_grouping is not None:
        try:
            grouping = json.loads(args.pca_grouping.read_text(encoding="utf-8"))
            args.pca_model = grouping["model"]
            args.group_boundaries = grouping["group_boundaries"]
            validate_group_boundaries(args.group_boundaries, grouping["num_blocks"] // 2)
            if grouping["groupnum"] != len(args.group_boundaries) + 1:
                raise ValueError("PCA group count does not match its boundaries")
            args.pca_token_sha256 = grouping["token_sha256"]
        except (KeyError, OSError, TypeError, ValueError) as error:
            parser.error(f"Invalid PCA grouping {args.pca_grouping}: {error}")
    elif args.group_boundaries is not None:
        try:
            validate_group_boundaries(args.group_boundaries)
        except ValueError as error:
            parser.error(str(error))
    if args.latency_samples < 1 or args.latency_warmup < 0 or args.latency_output_tokens < 2:
        parser.error("Latency needs >=1 prompt, >=0 warmups and >=2 output tokens")
    if args.groupnum is not None and args.groupnum < 1:
        parser.error("--groupnum must be positive")
    if args.transition_rank is not None:
        if args.transition_rank < 0:
            parser.error("--transition_rank must be nonnegative")
        if not args.rotate:
            parser.error("--transition_rank requires --rotate")
        if args.export_to_et:
            parser.error("--transition_rank is not supported by ExecuTorch export")

    # assert (
    #     args.a_groupsize == args.w_groupsize
    # ), "a_groupsize should be the same as w_groupsize!"
    assert args.k_pre_rope is False, "Pre-RoPE quantization is not supported yet!"

    return args, unknown


def process_args_ptq():
    ptq_args, unknown_args = parser_gen()

    parser = transformers.HfArgumentParser((ModelArguments, TrainingArguments))
    model_args, training_args = parser.parse_args_into_dataclasses(args=unknown_args)
    if ptq_args.pca_grouping is not None and ptq_args.pca_model != model_args.input_model:
        parser.error("PCA grouping was computed for a different input model")
    if training_args.fsdp or training_args.deepspeed or training_args.world_size != 1:
        parser.error("SpinQuant requires a single process without distributed training options.")
    if training_args.device.type != "cuda" or training_args.n_gpu != 1:
        parser.error("SpinQuant requires one visible CUDA GPU. Check CUDA_VISIBLE_DEVICES.")
    if model_args.optimized_rotation_path is not None:
        ptq_args.optimized_rotation_path = model_args.optimized_rotation_path
    else:
        ptq_args.optimized_rotation_path = None
    ptq_args.bsz = training_args.per_device_eval_batch_size

    return model_args, training_args, ptq_args
