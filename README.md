# SpinQuant

This repository contains the code of SpinQuant introduced in our work: "[SpinQuant: LLM Quantization with Learned Rotations](https://arxiv.org/pdf/2405.16406)"

In this work, we found that 

1. Rotation is a principle way to remove outliers in the LLMs and assist quantization; 
2. Not all rotation helps equally and random rotations produce a large variance in quantized models; 
3. Learning rotation with Cayley optimization greatly enhance the final performance.

As a result, SpinQuant narrows the accuracy gap of W4A4KV4 quantization with full precision to merely 2.9 points for the LLaMA-2 7B model on zero-shot reasoning tasks, surpassing LLM-QAT by 19.1 points and SmoothQuant by 25.0 points.


<div align=center>
<img width=80% src="./SpinQuant.png"/>
</div>

## News
- Oct 24, 2024: 🚀 SpinQuant supported the live demo in Meta Connect [[post](https://ai.meta.com/blog/meta-llama-quantized-lightweight-models/)]. We also made our 4-bit quantized LLaMA SpinQuant model publicly available [[post](https://ai.meta.com/blog/meta-llama-quantized-lightweight-models/)] [[Llama-3.2-1B-Instruct-SpinQuant_INT4](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8)] [[Llama-3.2-3B-Instruct-SpinQuant_INT4](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct-SpinQuant_INT4_EO8)].

https://github.com/user-attachments/assets/e7bebfd5-ef13-440f-8066-7bf9205ad309



## Citation

If you find our code useful for your research, please consider citing:
    
    @article{liu2024spinquant,
        title={SpinQuant--LLM quantization with learned rotations},
        author={Liu, Zechun and Zhao, Changsheng and Fedorov, Igor and Soran, Bilge and Choudhary, Dhruv and Krishnamoorthi, Raghuraman and Chandra, Vikas and Tian, Yuandong and Blankevoort, Tijmen},
        journal={arXiv preprint arXiv:2405.16406},
        year={2024}
    }
    
## Run

### 1. Requirements:
* python 3.9, pytorch >= 2.0
* install pytorch with cuda from https://pytorch.org/get-started/locally/, it is prerequisite for fast-hadamard-transform package.
* pip install -r requirement.txt
* git clone https://github.com/Dao-AILab/fast-hadamard-transform.git  
* cd fast-hadamard-transform  
* pip install .
   
### 2. Steps to run:
For the scripts here, set `output_rotation_path` `output_dir` `logging_dir` `optimized_rotation_path` to your own locations. For gated repo such as meta-llama, you can set your HF token to `access_token`.

All stages use one GPU. Set `CUDA_VISIBLE_DEVICES` to the desired GPU index
or UUID before running. The scripts default to GPU 0 and use only the first
entry of an existing device list. CUDA exposes that GPU as `cuda:0` to Python.
Launch the scripts directly without a distributed launcher. Model weights,
training state and temporary buffers must fit on the selected GPU.

To optimize rotations and evaluate the resulting checkpoint on GPU 1, run

```bash
export CUDA_VISIBLE_DEVICES=1
bash scripts/10_optimize_rotation.sh meta-llama/Llama-3.2-1B 16 4 4
bash scripts/2_eval_ptq.sh meta-llama/Llama-3.2-1B 4 4 4
```

### 3. Export to ExecuTorch
We also support exporting the quantized model to ExecuTorch, which allows us to utilize the quantization kernels and achieve real-time speedup. For more information on kernel implementation details, please see [ExecuTorch](https://pytorch.org/executorch/stable/index.html), and [ExecuTorch with SpinQuant](https://github.com/pytorch/executorch/tree/main/examples/models/llama#spinquant). We currently support 4-bit weight (set group-size to 256 for 8B model and to 32 for smaller model) and 8-bit dynamic activation quantization.

To obtain ExecuTorch-compatible quantized models, you can use the following scripts:

* `bash scripts/31_optimize_rotation_executorch.sh $model_name`
* `bash scripts/32_eval_ptq_executorch.sh $model_name`

We also provide an example [colab notebook](https://colab.research.google.com/gist/zxdmike/abbb2c9b0d1fd1f4ed8cdae8c02180f4) to train and export ExecuTorch compatiable Llama 3.2 models
### Note
* For GPTQ evaluation, optimize rotations with 16-bit weights and the target activation and KV precision.
  
### Arguments 

- `--input_model`: The model name (or path to the weights)
- `--output_rotation_path`: The local path we want to store the oprimized rotation matrix
- `--per_device_train_batch_size`: The batch size for rotation optimization
- `--per_device_eval_batch_size`: The batch size for PPL evaluation
- `--a_bits`: The number of bits for activation quantization
- `--w_bits`: The number of bits for weight quantization
- `--v_bits`: The number of bits for value quantization
- `--k_bits`: The number of bits for key quantization
- `--w_clip`: Whether using the grid search to find best weight clipping range
- `--w_rtn`: Whether we want to use round-to-nearest quantization. If not having `--w_rtn`, we are using GPTQ quantization.
- `--w_groupsize`: The group size for group-wise weight quantization.
- `--rotate`: Whether we want to rotate the model
- `--groupnum`: Number of uniform rotation groups over consecutive Attention/MLP blocks; must divide `2 * num_hidden_layers`. For LLaMA-3.2-1B, use `1, 2, 4, 8, 16, 32`: `1` is global and `32` gives one rotation per block.
- `--optimized_rotation_path`: The checkpoint path of optimized rotation; Use random rotation if path is not given

### Uniform group-wise rotations

Each group owns one learned hidden-dimension rotation. Attention and MLP inputs
are numbered consecutively; the final MLP output shares the last group's rotation.
Only group boundaries require residual basis transitions (`groupnum - 1` total).
Per-layer `R2` rotations are unchanged.

Pass the group count as the fifth argument to both scripts, for example:

```bash
bash scripts/10_optimize_rotation.sh meta-llama/Llama-3.2-1B 16 4 4 8
bash scripts/2_eval_ptq.sh meta-llama/Llama-3.2-1B 4 4 4 8
```

The equivalent Python option is `--groupnum 8`. `R.bin` stores `Q.0`, `Q.1`, ...,
per-layer `R2`, and `_rotation_metadata`. Evaluation can infer the group count
from this checkpoint when `--groupnum` is omitted; an explicit mismatch is rejected.
`scripts/run_experiments.py` uses `groupnum` in each experiment and in `summary.csv`.

The legacy `--layerwise` option remains for old A/B checkpoints with an independent
final rotation (33 matrices for the 1B model). It cannot be combined with
`--groupnum`; new `--groupnum 32` experiments use 32 matrices. With neither option
nor grouped checkpoint metadata, the Python entry points retain legacy global R1.

### ReSpinQuant subspace residual rotation

PTQ supports the inference-time approximation from ReSpinQuant Section 3.3
(Equations 5–11). It computes the leading singular vectors of `T - I`, projects
`T` into that subspace, and obtains an orthogonal factor via polar decomposition.
Only the subspace basis and correction matrix are retained for inference.
The existing full-size rotation training and `R.bin` checkpoint format are used.

Pass `--transition_rank 32` to `ptq.py` together with `--rotate` and the trained
rotation checkpoint. Omitting the option uses the original dense transition;
`--transition_rank 0` uses the identity ablation. The option can also be used
without a value to select the paper's rank 32 default.

The default runner runs 16 Llama-3.2-1B experiments on one GPU. Each row
runs W4A4KV4 followed by W3A3KV3, with independent rotation training for
100 steps at learning rate 15. Each residual transition uses rank 32.
The model has 16 layers and 32 Attention/MLP blocks. The `gsize` suffix
counts blocks per group, while `--groupnum` specifies the number of groups.

| Layout | 4-bit experiment | 3-bit experiment | Layout argument | Transitions |
| --- | --- | --- | --- | ---: |
| Layer-wise | `baseline_1B_4bit` | `baseline_1B_3bit` | `--layerwise` | 32 |
| Uniform, 2 blocks | `uniform_1B_4bit_gsize2` | `uniform_1B_3bit_gsize2` | `--groupnum 16` | 15 |
| Uniform, 4 blocks | `uniform_1B_4bit_gsize4` | `uniform_1B_3bit_gsize4` | `--groupnum 8` | 7 |
| Uniform, 8 blocks | `uniform_1B_4bit_gsize8` | `uniform_1B_3bit_gsize8` | `--groupnum 4` | 3 |
| Global | `global_1B_4bit` | `global_1B_3bit` | `--groupnum 1` | 0 |
| PCA, mean 2 blocks | `pca_1B_4bit_gsize2` | `pca_1B_3bit_gsize2` | DP, 16 groups | 15 |
| PCA, mean 4 blocks | `pca_1B_4bit_gsize4` | `pca_1B_3bit_gsize4` | DP, 8 groups | 7 |
| PCA, mean 8 blocks | `pca_1B_4bit_gsize8` | `pca_1B_3bit_gsize8` | DP, 4 groups | 3 |

Use `--experiments` to select individual configurations.

```bash
python scripts/run_experiments.py --dry-run
python scripts/run_experiments.py --experiments baseline_1B_4bit uniform_1B_4bit_gsize2
python scripts/run_experiments.py --pca-only
python scripts/run_experiments.py
```

### Automatic PCA grouping

Set `"grouping_method": "pca"` and `"groupnum": 8` in an experiment to request
eight contiguous groups of variable size. Omit `grouping_method` for uniform
groups. The runner launches `scripts/analyze_pca.py` once per model and
calibration configuration in each invocation, before the first selected PCA
experiment. Both bit widths share the resulting boundaries for each group
count. Plotting requires Matplotlib (included in `requirement.txt`).

PCA and GPTQ use the same WikiText-2 train sampler, seed and ordered 128
windows of 2048 tokens. GPTQ checks the token digest before quantization.
The analysis process uses an unrotated BF16 model with RMSNorm weights fused.
Forward pre-hooks capture exactly the inputs of `self_attn.q_proj` and
`mlp.gate_proj` after normalization. The code accumulates centered statistics
across all tokens and keeps the top 16 principal components per block.
For bases Ui and Uj, similarity is the squared Frobenius norm of UiᵀUj divided
by 16. Dynamic programming minimizes the sum of group costs. Each cost is the
sum of 1 − similarity over all unordered pairs in the group divided by its size.
Singletons have zero cost. A tie selects the earliest final split at each step.

Under `result/experiment(...)/pca_analysis/<configuration>/`, inspect

- `calibration.json` for the model, seed, token offsets and digest, block order, timing and peak allocation
- `pca_components.pt` and `explained_variance.csv` for the bases and explained variance ratios
- `similarity_matrix.csv` and `similarity_map.png` for the full block matrix
- `groupnum_<G>/grouping.json` and `grouping_map.png` for group ranges, sizes, costs, mean similarities and overlaid boundaries

Boundary indices are zero-based and split **after** the indicated block.
Training and PTQ receive the same `--pca_grouping` file. The layout is also
saved in `R.bin` and checked during evaluation. The analysis process exits
before training. The shared PCA and DP times appear in each associated
`summary.csv` row and should be counted once per analysis and partition,
respectively. PCA timing covers fusion, activation capture, decomposition
and similarity calculation. Model loading, tokenization and plotting are excluded.

### Timing and memory

The training timer covers `trainer.train()`. The evaluation timer covers the
full WikiText-2 test PPL pass, including layer transfers. Both use synchronized
wall time in seconds. GPTQ and generation are outside these timers.
Peak memory in GiB is the maximum live PyTorch CUDA allocation in each phase,
including resident tensors. The runner records the selected GPU in the
stage logs and the `cuda_visible_devices` field of `result.json`.

After PPL, generation runs on a single GPU with batch size 1. CUDA events
measure the first greedy token (TTFT) and mean time per subsequent token
(TTIT) with a fresh KV cache per prompt. Defaults are `--latency-warmup 20`,
`--latency-samples 100` and `--latency-output-tokens 128` (127 decode steps).
The first 100 non-overlapping 2048-token test windows are measured, ignoring
EOS. Generation peak memory excludes warmup. The current implementation
uses fake quantization. Results reflect this execution path.

`latency_samples.csv` holds one row per measured prompt. `latency.json` reports
mean, median, nearest-rank P95 and population standard deviation across prompts.
Use `--no-latency` to skip generation. Direct `ptq.py` runs opt in with
`--latency_dir PATH`.

`EXPERIMENTS` accepts a `rotation_checkpoint` path for evaluation-only runs
or a `learning_rate` for training followed by evaluation. Use `paired_with`
to share a preceding experiment's newly trained rotations in the same run.
If only the paired experiment is selected, it trains its own rotations.
Set `transition_rank`
per experiment or override it with `--transition-rank`. The experiment runner
records the requested rank, checkpoint path, PPL, and timing in `summary.csv`
and `result.json`.

CPU regression checks (using the environment with the project dependencies):
`python -m unittest discover -s tests -v`.

 
## Quantized Models
 | Model | LLaMA-3 8B | | LLaMA-3 70B | | LLaMA-2 7B | | LLaMA-2 13B | | LLaMA-2 70B | | 
 | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
 | **Method** | *Zero-shot* | *Wiki2* | *Zero-shot* | *Wiki2* | *Zero-shot* | *Wiki2* | *Zero-shot* | *Wiki2* | *Zero-shot* | *Wiki2* |
 | FloatingPoint | 69.6 | 6.1 | 74.5 | 2.8 | 66.9 | 5.5 | 68.3 | 5.0 | 72.9 | 3.3 | 
 | *W4A16KV16* | | | | | | | | | | |
 | RTN | 65.4 | 7.8 | 35.5 | 1e5 | 63.6 | 7.2 | 57.9 | 6.4 | 69.2 | 4.6 | 
 | SmoothQuant | 61.0 | 10.7 | 66.9 | 12.0 | 59.1 | 7.5 | 63.3 | 6.1 | 70.2 | 4.1 | 
 | LLM-QAT | 67.7 | 7.1 | -- | -- | 64.9 | 5.9 | -- | -- | -- | -- | 
 | GPTQ | 66.5 | 7.2 | 35.7 | 1e5 | 64.5 | 11.3 | 64.7 | 5.6 | 71.9 | 3.9 | 
 | QuaRot | 68.4 | **6.4** | 70.3 | 7.9 | 65.8 | **5.6** | 68.3 | **5.0** | 72.2 | **3.5** | 
 | SpinQuant | **68.5** | **6.4** | **71.6** | **4.8** | **65.9** | **5.6** | **68.5** | **5.0** | **72.6** | **3.5** | 
 | *W4A4KV16* | | | | | | | | | | |
 | RTN | 38.5 | 9e2 | 35.6 | 1e5 | 35.6 | 2e3 | 35.3 | 7e3 | 35.1 | 2e5 | 
 | SmoothQuant | 40.3 | 8e2 | 55.3 | 18.0 | 41.8 | 2e2 | 44.9 | 34.5 | 64.6 | 57.1 | 
 | LLM-QAT | 44.9 | 42.9 | -- | -- | 47.8 | 12.9 | -- | -- | -- | -- | 
 | GPTQ | 37.0 | 9e2 | 35.3 | 1e5 | 36.8 | 8e3 | 35.3 | 5e3 | 35.5 | 2e6 | 
 | QuaRot | 63.8 | 7.9 | 65.4 | 20.4 | 63.5 | 6.1 | 66.7 | 5.4 | 70.4 | 3.9 | 
 | SpinQuant | **65.8** | **7.1** | **69.5** | **5.5** | **64.1** | **5.9** | **67.2** | **5.2** | **71.0** | **3.8** | 
 | *W4A4KV4* | | | | | | | | | | |
 | RTN | 38.2 | 1e3 | 35.2 | 1e5 | 37.1 | 2e3 | 35.4 | 7e3 | 35.0 | 2e5 | 
 | SmoothQuant | 38.7 | 1e3 | 52.4 | 22.1 | 39.0 | 6e2 | 40.5 | 56.6 | 55.9 | 10.5 | 
 | LLM-QAT | 43.2 | 52.5 | -- | -- | 44.9 | 14.9 | -- | -- | -- | -- | 
 | GPTQ | 37.1 | 1e3 | 35.1 | 1e5 | 36.8 | 9e3 | 35.2 | 5e3 | 35.6 | 1e6 | 
 | QuaRot | 63.3 | 8.0 | 65.1 | 20.2 | 62.5 | 6.4 | 66.2 | 5.4 | 70.3 | 3.9 | 
 | SpinQuant | **65.2** | **7.3** | **69.3** | **5.5** | **64.0** | **5.9** | **66.9** | **5.3** | **71.2** | **3.8** | 

You can download the optimized rotation matrices [here](https://drive.google.com/drive/folders/1R2zix4qeXBjcmgnJN1rny93cguJ4rEE8?usp=sharing).

## Acknowledgement

The results reported in the paper is run with the internal LLaMA codebase in Meta. We reproduced our experiments with HuggingFace codebase and released code here, which partially based on [HuggingFace transformers](https://github.com/huggingface/transformers), [QuaRot](https://github.com/spcl/QuaRot), [QuIP\#](https://github.com/Cornell-RelaxML/quip-sharp) and [Optimization-on-Stiefel-Manifold-via-Cayley-Transform](https://github.com/JunLi-Galios/Optimization-on-Stiefel-Manifold-via-Cayley-Transform/tree/master). SpinQuant is available in [LLMC](https://github.com/ModelTC/llmc/tree/dev_spinquant/configs/quantization/SpinQuant), an Efficient LLM Compression Toolkit. 

## Contact

Zechun Liu, Reality Labs, Meta Inc (zechunliu at meta dot com)

Changsheng Zhao, Reality Labs, Meta Inc (cszhao at meta dot com)

## Relevant Projects

MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases [[Paper](https://arxiv.org/pdf/2402.14905)] [[Code](https://github.com/facebookresearch/MobileLLM)]

LLM-QAT: Data-Free Quantization Aware Training for Large Language Models [[Paper](https://arxiv.org/pdf/2305.17888)] [[Code](https://github.com/facebookresearch/LLM-QAT)]

## License

BiT is CC-BY-NC 4.0 licensed as of now.
