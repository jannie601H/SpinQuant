# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
from logging import Logger
import re
import time

if __name__ == "__main__":
    from utils.single_gpu import configure_single_gpu

    configure_single_gpu()

import datasets
import torch
from torch import nn
from transformers import LlamaTokenizerFast, Trainer, default_data_collator
import transformers
from train_utils.main import prepare_model
from train_utils.modeling_llama_quant import LlamaForCausalLM as LlamaForCausalLMQuant
from train_utils.optimizer import SGDG
from utils.data_utils import CustomJsonDataset
from utils.hadamard_utils import random_hadamard_matrix
from utils.process_args import process_args_ptq
from utils.rotation_groups import METADATA_KEY, rotation_group_indices, rotation_group_metadata
from utils.utils import get_logger

log: Logger = get_logger("spinquant")


class RotateModule(nn.Module):
    def __init__(self, R_init):
        super(RotateModule, self).__init__()
        self.weight = nn.Parameter(R_init.to(torch.float32).to(torch.device("cuda")))

    def forward(self, x, transpose=False):
        if transpose:
            return x @ self.weight
        else:
            return self.weight @ x


def train() -> None:
    model_args, training_args, ptq_args = process_args_ptq()

    config = transformers.AutoConfig.from_pretrained(
        model_args.input_model, token=model_args.access_token
    )
    group_ids = None
    if ptq_args.groupnum is not None or ptq_args.group_boundaries is not None:
        group_ids = rotation_group_indices(
            config.num_hidden_layers, ptq_args.groupnum, ptq_args.group_boundaries)

    # Llama v3.2 specific: Spinquant is not compatiable with tie_word_embeddings, clone lm_head from embed_tokens
    process_word_embeddings = False
    if config.tie_word_embeddings:
        config.tie_word_embeddings = False
        process_word_embeddings = True
    dtype = torch.bfloat16 if training_args.bf16 else torch.float16
    model = LlamaForCausalLMQuant.from_pretrained(
        pretrained_model_name_or_path=model_args.input_model,
        config=config,
        torch_dtype=dtype,
        token=model_args.access_token,
    )
    if process_word_embeddings:
        model.lm_head.weight.data = model.model.embed_tokens.weight.data.clone()

    model = prepare_model(ptq_args, model)
    for param in model.parameters():
        param.requires_grad = False
    R1 = random_hadamard_matrix(model.config.hidden_size, "cuda")

    if group_ids is not None:
        model.set_group_rotations([
            RotateModule(R1.clone()) for _ in range(group_ids[-1] + 1)
        ], group_boundaries=ptq_args.group_boundaries)
        log.info("Rotation groups: %s groups, block counts %s; final output shares the last group",
                 group_ids[-1] + 1,
                 [group_ids[:-1].count(g) for g in range(group_ids[-1] + 1)])
    elif ptq_args.layerwise:
        # A need 1 more than the number of layers, since the last layer does not have next A
        model.A = nn.ModuleList([
            RotateModule(R1.clone()) for _ in range(model.config.num_hidden_layers + 1)
        ])
        model.B = nn.ModuleList([
            RotateModule(R1.clone()) for _ in range(model.config.num_hidden_layers)
        ])
    else:
        model.R1 = RotateModule(R1)

    for i in range(model.config.num_hidden_layers):
        # Each head dim = 128 for Llama model
        R2 = random_hadamard_matrix(
            model.config.hidden_size // model.config.num_attention_heads, "cuda"
        )
        model.model.layers[i].self_attn.R2 = RotateModule(R2)
    log.info("Model init completed for training %s", model)
    log.info("Start to load tokenizer...")
    tokenizer = LlamaTokenizerFast.from_pretrained(
        pretrained_model_name_or_path=model_args.input_model,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,
        add_eos_token=False,
        add_bos_token=False,
        token=model_args.access_token,
    )
    log.info("Complete tokenizer loading...")
    model.config.use_cache = False
    calibration_datasets = datasets.load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1"
    )
    train_data = CustomJsonDataset(
        calibration_datasets["train"],
        tokenizer,
        block_size=min(training_args.model_max_length, 2048),
    )

    # Register each shared group Parameter exactly once with the optimizer.
    if model.Q is not None:
        trainable_parameters = list(model.Q.parameters())
    elif ptq_args.layerwise:
        trainable_parameters = list(model.A.parameters()) + list(model.B.parameters())
    else:
        trainable_parameters = [model.R1.weight]
    trainable_parameters += [
        model.model.layers[i].self_attn.R2.weight
        for i in range(model.config.num_hidden_layers)
    ]

    model.seqlen = training_args.model_max_length
    optimizer = SGDG(trainable_parameters, lr=training_args.learning_rate, stiefel=True)
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=None,
        data_collator=default_data_collator,
        optimizers=(optimizer, None),
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    end_time = time.perf_counter()

    log.info("Rotation training time is: %s seconds", end_time - start_time)
    log.info("Rotation training peak is: %s GiB", torch.cuda.max_memory_allocated() / 2**30)

    # Save each group once, together with the layout used by training/evaluation.
    R_dict = {
        key.replace(".weight", ""): value
        for key, value in trainer.model.state_dict().items()
        if (
            "R1.weight" in key
            or "self_attn.R2" in key
            or re.search(r"(?:^|\.)[ABQ]\.\d+\.weight$", key)
        )
    }
    if group_ids is not None:
        R_dict[METADATA_KEY] = rotation_group_metadata(
            config.num_hidden_layers, ptq_args.groupnum, ptq_args.group_boundaries)
    os.makedirs(model_args.output_rotation_path, exist_ok=True)
    torch.save(R_dict, os.path.join(model_args.output_rotation_path, "R.bin"))


if __name__ == "__main__":
    train()
