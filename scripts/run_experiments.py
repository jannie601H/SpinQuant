#!/usr/bin/env python3
"""Run explicitly named rotation-training or evaluation-only experiments.

Edit EXPERIMENTS below to specify each experiment's complete conditions.
Use the Python environment containing SpinQuant's dependencies:

    python scripts/run_experiments.py --dry-run
    python scripts/run_experiments.py --pca-only --dry-run
    python scripts/run_experiments.py --experiments baseline_1B_4bit --dry-run

Remove --dry-run to execute. All stages use the first GPU listed in
CUDA_VISIBLE_DEVICES (default 0). Run this script directly with Python.
Without --experiments, run all 16 Llama-3.2-1B experiments (4 and 3 bits):
layer-wise, uniform, global and PCA + DP. Use --no-latency to skip generation.
Each invocation creates result/experiment(YYYYMMDD_HHMMSS), using Korea time.
It contains a subdirectory per experiment and one summary.csv for that invocation.
--results-dir changes the parent directory containing these run folders.
Failures are recorded and execution continues; Ctrl-C/SIGTERM stops the run.
Exit codes: 0 = all succeeded (or dry run), 1 = failures, 130 = interrupted.

Full-model Trainer checkpoints and external metric reporters are disabled;
optimize_rotation.py still saves its final R.bin. Step losses stay in train.log.
Other training/evaluation defaults follow 10_optimize_rotation.sh/2_eval_ptq.sh.
Experiments with rotation_checkpoint reuse that R.bin and only run PTQ.
Rotation training always uses W16; evaluation uses the configured weight bits
with GPTQ (weight quantization is skipped for W16 evaluation).
The existing parser consumes --seed for rotation initialization and PTQ; the
Trainer's separate seed remains its existing default of 42.
"""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
from utils.single_gpu import configure_single_gpu
from utils.rotation_groups import validate_group_boundaries

MAX_STEPS = 100
PCA_TOP_K = 16
CALIBRATION_SAMPLES = 128  # Shared by PCA and GPTQ.
RUN_TIMEZONE = timezone(timedelta(hours=9), "KST")

# 아래 순서대로 실행합니다. gsize는 그룹당 블록 수, groupnum은 그룹 개수입니다.
EXPERIMENTS = {
    # Layer-wise baseline
    "baseline_1B_4bit": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 4,
        "a_bits": 4,
        "kv_bits": 4,
        "layerwise": True,
        "learning_rate": 15,
        "transition_rank": 32,
    },
    "baseline_1B_3bit": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "layerwise": True,
        "learning_rate": 15,
        "transition_rank": 32,
    },

    # Uniform · 2블록씩 16개 그룹
    "uniform_1B_4bit_gsize2": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 4,
        "a_bits": 4,
        "kv_bits": 4,
        "groupnum": 16,
        "learning_rate": 15,
        "transition_rank": 32,
    },
    "uniform_1B_3bit_gsize2": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "groupnum": 16,
        "learning_rate": 15,
        "transition_rank": 32,
    },

    # Uniform · 4블록씩 8개 그룹
    "uniform_1B_4bit_gsize4": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 4,
        "a_bits": 4,
        "kv_bits": 4,
        "groupnum": 8,
        "learning_rate": 15,
        "transition_rank": 32,
    },
    "uniform_1B_3bit_gsize4": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "groupnum": 8,
        "learning_rate": 15,
        "transition_rank": 32,
    },

    # Uniform · 8블록씩 4개 그룹
    "uniform_1B_4bit_gsize8": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 4,
        "a_bits": 4,
        "kv_bits": 4,
        "groupnum": 4,
        "learning_rate": 15,
        "transition_rank": 32,
    },
    "uniform_1B_3bit_gsize8": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "groupnum": 4,
        "learning_rate": 15,
        "transition_rank": 32,
    },

    # Global
    "global_1B_4bit": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 4,
        "a_bits": 4,
        "kv_bits": 4,
        "groupnum": 1,
        "learning_rate": 15,
        "transition_rank": 32,
    },
    "global_1B_3bit": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "groupnum": 1,
        "learning_rate": 15,
        "transition_rank": 32,
    },

    # PCA + DP · 평균 2블록씩 16개 그룹
    "pca_1B_4bit_gsize2": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 4,
        "a_bits": 4,
        "kv_bits": 4,
        "grouping_method": "pca",
        "groupnum": 16,
        "learning_rate": 15,
        "transition_rank": 32,
    },
    "pca_1B_3bit_gsize2": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "grouping_method": "pca",
        "groupnum": 16,
        "learning_rate": 15,
        "transition_rank": 32,
    },

    # PCA + DP · 평균 4블록씩 8개 그룹
    "pca_1B_4bit_gsize4": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 4,
        "a_bits": 4,
        "kv_bits": 4,
        "grouping_method": "pca",
        "groupnum": 8,
        "learning_rate": 15,
        "transition_rank": 32,
    },
    "pca_1B_3bit_gsize4": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "grouping_method": "pca",
        "groupnum": 8,
        "learning_rate": 15,
        "transition_rank": 32,
    },

    # PCA + DP · 평균 8블록씩 4개 그룹
    "pca_1B_4bit_gsize8": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 4,
        "a_bits": 4,
        "kv_bits": 4,
        "grouping_method": "pca",
        "groupnum": 4,
        "learning_rate": 15,
        "transition_rank": 32,
    },
    "pca_1B_3bit_gsize8": {
        "model": "meta-llama/Llama-3.2-1B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "grouping_method": "pca",
        "groupnum": 4,
        "learning_rate": 15,
        "transition_rank": 32,
    },
}

TIMING_LOG_FIELDS = {
    "train.log": {
        "Rotation training time": "rotation_optimize_seconds",
        "Rotation training peak": "rotation_peak_allocated_gib",
    },
    "eval.log": {
        "Rotation fuse time": "rotation_fusion_seconds",
        "Evaluation time": "evaluation_seconds",
        "Evaluation peak": "evaluation_peak_allocated_gib",
    },
}
TIMING_FIELDS = [field for labels in TIMING_LOG_FIELDS.values() for field in labels.values()]

LATENCY_FIELDS = [
    f"{metric}_{stat}" for metric in ("ttft_ms", "ttit_ms_per_token")
    for stat in ("mean", "median", "p95", "std")
] + ["generation_peak_allocated_gib", "low_rank_transitions"]

PCA_FIELDS = [
    "pca_analysis_dir", "pca_grouping_file", "pca_top_k", "pca_seconds", "pca_peak_allocated_gib",
    "dp_seconds", "dp_cost", "uniform_cost", "group_boundaries", "group_sizes",
]

SUMMARY_FIELDS = [
    "experiment", "model", "w_bits", "a_bits", "kv_bits", "groupnum", "layerwise",
    "learning_rate", "max_steps", "seed", "transition_rank", "cuda_visible_devices", "status", "final_ppl",
    "started_at", "finished_at", "duration_seconds", *TIMING_FIELDS, *LATENCY_FIELDS,
    "grouping_method", *PCA_FIELDS, "rotation_path", "result_dir", "error",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pca-only", action="store_true", help="Run only the PCA + DP configurations")
    selection.add_argument(
        "--experiments", nargs="+", choices=list(EXPERIMENTS), metavar="NAME",
        help="Run only these names, in EXPERIMENTS order (default: all entries)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Rotation/PTQ seed (Trainer seed stays 42)")
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--latency", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--latency-samples", type=int, default=100)
    parser.add_argument("--latency-warmup", type=int, default=20)
    parser.add_argument("--latency-output-tokens", type=int, default=128)
    parser.add_argument(
        "--transition-rank", type=int, nargs="?", const=32, default=None,
        help="Override the configured PTQ transition rank (flag alone for rank 32, 0 for identity)",
    )
    parser.add_argument(
        "--kv-groupsize", type=int, default=None,
        help="Default: 64 for Llama-3.2-1B, 128 otherwise. Use -1 for token-wise K.",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=ROOT / "result",
        help="Parent directory for experiment(timestamp) run folders (default: %(default)s)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running or writing files")
    args = parser.parse_args(argv)
    if args.pca_only:
        args.experiments = [name for name, cfg in EXPERIMENTS.items() if cfg.get("grouping_method") == "pca"]
        if not args.experiments:
            parser.error("No PCA experiments configured")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2**32 - 1")
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be positive")
    if args.transition_rank is not None and args.transition_rank < 0:
        parser.error("--transition-rank must be nonnegative")
    if args.latency_samples < 1 or args.latency_warmup < 0 or args.latency_output_tokens < 2:
        parser.error("Latency needs >=1 prompt, >=0 warmups and >=2 output tokens")
    if args.kv_groupsize not in (None, -1) and args.kv_groupsize < 1:
        parser.error("--kv-groupsize must be positive or -1")
    args.results_dir = args.results_dir.resolve()
    return args


def conditions(args):
    required = {"model", "w_bits", "a_bits", "kv_bits"}
    optional = {"transition_rank", "paired_with", "grouping_method"}
    selected = set(args.experiments or EXPERIMENTS)
    if not selected:
        raise ValueError("EXPERIMENTS is empty; define at least one experiment")
    for name, definition in EXPERIMENTS.items():
        if name not in selected:
            continue
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", name):
            raise ValueError(f"Invalid experiment name {name!r}; use 1-32 letters, digits, '-' or '_'")
        if not isinstance(definition, dict):
            raise ValueError(f"{name}: experiment conditions must be a dictionary")
        layouts = set(definition) & {"groupnum", "layerwise"}
        if len(layouts) != 1:
            raise ValueError(f"{name}: specify exactly one of groupnum or layerwise")
        rotation_source = "rotation_checkpoint" if "rotation_checkpoint" in definition else "learning_rate"
        expected = required | layouts | {rotation_source}
        if not expected <= set(definition) <= expected | optional:
            raise ValueError(
                f"{name}: specify {', '.join(sorted(required))}, exactly one of groupnum or layerwise, "
                "exactly one of learning_rate or rotation_checkpoint, and optionally grouping_method, transition_rank or paired_with"
            )
        config = dict(definition, name=name, max_steps=MAX_STEPS if rotation_source == "learning_rate" else None,
                      seed=args.seed)
        rank = getattr(args, "transition_rank", None)
        if rank is None:
            rank = config.get("transition_rank")
        if rank is not None and (type(rank) is not int or rank < 0):
            raise ValueError(f"{name}: transition_rank must be a nonnegative integer or None")
        config["transition_rank"] = rank
        if not isinstance(config["model"], str) or not config["model"].strip():
            raise ValueError(f"{name}: model must be a nonempty model ID or directory")
        for field in ("w_bits", "a_bits", "kv_bits"):
            if type(config[field]) is not int or not 2 <= config[field] <= 16:
                raise ValueError(f"{name}: {field} must be an integer between 2 and 16")
        if "grouping_method" in config and (
            "groupnum" not in config or config["grouping_method"] not in ("uniform", "pca")
        ):
            raise ValueError(f"{name}: grouping_method must be uniform or pca and requires groupnum")
        if "groupnum" in config:
            if type(config["groupnum"]) is not int or config["groupnum"] < 1:
                raise ValueError(f"{name}: groupnum must be a positive integer")
        elif type(config["layerwise"]) is not bool:
            raise ValueError(f"{name}: layerwise must be True or False")
        if rotation_source == "rotation_checkpoint":
            checkpoint = config["rotation_checkpoint"]
            if not isinstance(checkpoint, str) or not checkpoint.strip():
                raise ValueError(f"{name}: rotation_checkpoint must be a nonempty path")
            checkpoint = (ROOT / checkpoint).resolve()
            if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
                raise ValueError(f"{name}: rotation_checkpoint does not exist or is empty: {checkpoint}")
            config["rotation_checkpoint"] = str(checkpoint)
        else:
            rate = config["learning_rate"]
            if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
                raise ValueError(f"{name}: learning_rate must be a finite positive number")
        if "paired_with" in config:
            source = config["paired_with"]
            if not isinstance(source, str) or source not in EXPERIMENTS:
                raise ValueError(f"{name}: paired_with must name an earlier training experiment")
            names = list(EXPERIMENTS)
            source_definition = EXPERIMENTS[source]
            if (names.index(source) >= names.index(name)
                    or not isinstance(source_definition, dict)
                    or "learning_rate" not in source_definition
                    or "paired_with" in source_definition
                    or rotation_source != "learning_rate"):
                raise ValueError(f"{name}: paired_with must name an earlier training experiment")
            eval_only = {"transition_rank", "paired_with"}
            training_fields = set(definition) - eval_only
            if (training_fields != set(source_definition) - eval_only
                    or any(definition[field] != source_definition[field] for field in training_fields)):
                raise ValueError(f"{name}: paired experiments must have matching training conditions")
            if source not in selected:
                # Selecting only this experiment still supports fresh rotation training.
                config.pop("paired_with")
        if Path(config["model"]).is_dir():
            config["model"] = str(Path(config["model"]).resolve())
        config["kv_groupsize"] = args.kv_groupsize or (
            64 if Path(config["model"]).name == "Llama-3.2-1B" else 128
        )
        yield config


def create_run_directory(results_dir, dry_run=False):
    """Reserve a folder per invocation; same-second runs get a numeric suffix."""
    timestamp = datetime.now(RUN_TIMEZONE).strftime("%Y%m%d_%H%M%S")
    index = 1
    while True:
        suffix = "" if index == 1 else f"_{index}"
        directory = results_dir / f"experiment({timestamp}{suffix})"
        if dry_run:
            if not directory.exists():
                return directory
        else:
            try:
                directory.mkdir(parents=True, exist_ok=False)
                return directory
            except FileExistsError:
                pass
        index += 1


def pca_directory(config, run_directory):
    # Seeds and calibration settings are shared by every experiment in a run.
    model = quote(config["model"], safe="")
    return run_directory / "pca_analysis" / f"{model}_seed{config['seed']}_k{PCA_TOP_K}_n{CALIBRATION_SAMPLES}"


def pca_command(config, experiments, run_directory):
    folder = pca_directory(config, run_directory)
    counts = sorted({
        item["groupnum"] for item in experiments
        if item.get("grouping_method") == "pca" and pca_directory(item, run_directory) == folder
    })
    return [
        sys.executable, str(ROOT / "scripts/analyze_pca.py"), "--model", config["model"],
        "--seed", str(config["seed"]), "--top-k", str(PCA_TOP_K),
        "--nsamples", str(CALIBRATION_SAMPLES), "--output-dir", str(folder),
        "--groupnums", *map(str, counts),
    ]


def grouping_path(config, run_directory):
    return pca_directory(config, run_directory) / f"groupnum_{config['groupnum']}" / "grouping.json"


def read_pca_results(config, run_directory):
    folder = pca_directory(config, run_directory)
    calibration = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    grouping = json.loads(grouping_path(config, run_directory).read_text(encoding="utf-8"))
    boundaries = grouping["group_boundaries"]
    validate_group_boundaries(boundaries, calibration["num_blocks"] // 2)
    if (
        calibration["model"] != config["model"] or calibration["seed"] != config["seed"]
        or calibration["pca_top_k"] != PCA_TOP_K or calibration["nsamples"] != CALIBRATION_SAMPLES
        or calibration["seqlen"] != 2048
        or any(grouping[key] != calibration[key] for key in ("model", "num_blocks", "pca_top_k", "token_sha256"))
        or grouping["groupnum"] != config["groupnum"] or len(boundaries) != config["groupnum"] - 1
    ):
        raise ValueError("PCA analysis does not match the requested experiment")
    return {
        "pca_analysis_dir": str(folder),
        "pca_grouping_file": str(grouping_path(config, run_directory)),
        **{key: calibration[key] for key in ("pca_top_k", "pca_seconds", "pca_peak_allocated_gib")},
        **{key: grouping[key] for key in ("dp_seconds", "dp_cost", "uniform_cost", "group_boundaries", "group_sizes")},
    }


def commands(config, directory, args):
    if config.get("grouping_method") == "pca":
        layout = ["--pca_grouping", str(grouping_path(config, directory.parent))]
    elif "groupnum" in config:
        layout = ["--groupnum", str(config["groupnum"])]
    else:
        layout = ["--layerwise" if config["layerwise"] else "--no-layerwise"]
    common = [
        "--input_model", config["model"],
        "--model_max_length", "2048", "--fp16", "False", "--bf16", "True",
        "--save_safetensors", "False", "--seed", str(config["seed"]),
        "--a_bits", str(config["a_bits"]),
        "--k_bits", str(config["kv_bits"]), "--v_bits", str(config["kv_bits"]),
        *layout,
        "--w_clip", "--a_asym", "--k_asym", "--v_asym",
        "--k_groupsize", str(config["kv_groupsize"]), "--v_groupsize", str(config["kv_groupsize"]),
        "--report_to", "none",
    ]
    stages = {}
    rotation = config.get("rotation_checkpoint", directory / "R.bin")
    if "rotation_checkpoint" not in config:
        stages["train"] = [sys.executable, str(ROOT / "optimize_rotation.py")] + common + [
            "--w_bits", "16",
            "--output_rotation_path", str(directory),
            "--output_dir", str(directory / "output"),
            "--logging_dir", str(directory / "logs"),
            "--per_device_train_batch_size", "1",
            "--logging_steps", "1", "--learning_rate", str(config["learning_rate"]),
            "--weight_decay", "0.", "--lr_scheduler_type", "cosine",
            "--gradient_checkpointing", "True", "--max_steps", str(MAX_STEPS),
            "--save_strategy", "no", "--disable_tqdm", "True",
        ]
    evaluate = [sys.executable, str(ROOT / "ptq.py")] + common + [
        "--w_bits", str(config["w_bits"]), "--no-w_rtn", "--nsamples", str(CALIBRATION_SAMPLES),
        "--output_dir", str(directory / "eval_output"),
        "--logging_dir", str(directory / "eval_logs"),
        "--do_train", "False", "--do_eval", "True",
        "--per_device_eval_batch_size", str(args.eval_batch_size),
        "--rotate", "--optimized_rotation_path", str(rotation),
    ]
    if config.get("transition_rank") is not None:
        evaluate += ["--transition_rank", str(config["transition_rank"])]
    if args.latency:
        evaluate += [
            "--latency_dir", str(directory), "--latency_samples", str(args.latency_samples),
            "--latency_warmup", str(args.latency_warmup),
            "--latency_output_tokens", str(args.latency_output_tokens),
        ]
    stages["eval"] = evaluate
    return stages


def now():
    return datetime.now(timezone.utc).isoformat()


def write_result(directory, result):
    temporary = directory / "result.json.tmp"
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(directory / "result.json")


def append_summary(results_dir, result):
    row = {key: result["conditions"].get(key, result.get(key)) for key in SUMMARY_FIELDS}
    # Every invocation owns its run directory and writes rows sequentially.
    with (results_dir / "summary.csv").open("a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=SUMMARY_FIELDS)
        if output.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def code_version():
    def git(*args):
        try:
            return subprocess.check_output(
                ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "commit": git("rev-parse", "HEAD"),
        "tracked_changes": git("status", "--short", "--untracked-files=no"),
    }


def run_stage(command, log_path, stage):
    print(f"  {stage}: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"# started_at: {now()}\n# cwd: {ROOT}\n"
                  f"# CUDA_VISIBLE_DEVICES: {os.environ['CUDA_VISIBLE_DEVICES']}\n"
                  f"# command: {shlex.join(command)}\n\n")
        log.flush()
        environment = dict(os.environ, PYTHONUNBUFFERED="1")
        process = subprocess.Popen(
            command, cwd=ROOT, env=environment, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            return process.wait()
        except BaseException:
            # Stop the stage and any data-loading workers together.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            raise


def read_ppl(log_path):
    # ptq.py emits the full-precision value after evaluator() returns. Do not
    # use evaluator's rounded progress message or a training loss as the PPL.
    value = None
    with log_path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            match = re.search(r"wiki2 ppl is:\s*(\S+)", line, re.IGNORECASE)
            if match:
                value = float(match.group(1))
    if value is None or not math.isfinite(value) or value <= 0:
        raise ValueError("Evaluation did not report a finite positive final 'wiki2 ppl is:' value")
    return value


def read_timings(directory):
    """Read completed intervals only; missing/invalid measurements stay null."""
    timings = dict.fromkeys(TIMING_FIELDS)
    for filename, labels in TIMING_LOG_FIELDS.items():
        path = directory / filename
        if not path.is_file():
            continue
        with path.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                for label, field in labels.items():
                    unit = "GiB" if field.endswith("_gib") else "seconds"
                    match = re.search(re.escape(label) + rf" is:\s*(\S+)\s+{unit}\b", line)
                    if match:
                        try:
                            value = float(match.group(1))
                        except ValueError:
                            continue
                        if math.isfinite(value) and value >= 0:
                            timings[field] = value
    return timings


def run_experiment(config, directory, args, version, pca_error=None):
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    stage_commands = commands(config, directory, args)
    stage = "train" if "train" in stage_commands else "eval"
    result = {
        "experiment": config["name"], "conditions": config,
        "grouping_method": config.get("grouping_method") or (
            "layerwise" if config.get("layerwise") else "global" if config.get("groupnum", 1) == 1 else "uniform"
        ),
        "status": "training" if stage == "train" else "evaluating", "final_ppl": None, "error": None,
        "started_at": now(), "finished_at": None, "duration_seconds": None,
        **dict.fromkeys(TIMING_FIELDS + LATENCY_FIELDS),
        "result_dir": str(directory), "rotation_path": config.get("rotation_checkpoint"),
        "return_codes": {"train": None, "eval": None},
        "commands": stage_commands,
        "evaluation": {
            "dataset": "Salesforce/wikitext", "subset": "wikitext-2-raw-v1",
            "split": "test", "sequence_length": 2048,
            "batch_size": args.eval_batch_size,
            "weight_quantization": "gptq" if config["w_bits"] < 16 else "none",
            "calibration_samples": CALIBRATION_SAMPLES,
        },
        "settings": {"trainer_seed": 42, "kv_groupsize": config["kv_groupsize"]},
        "code": version, "python": sys.executable,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    write_result(directory, result)
    try:
        if config.get("grouping_method") == "pca":
            stage = "pca"
            if pca_error:
                raise RuntimeError(pca_error)
            result.update(read_pca_results(config, directory.parent))
            write_result(directory, result)
            stage = "train" if "train" in stage_commands else "eval"
        if stage == "train":
            code = run_stage(result["commands"][stage], directory / "train.log", stage)
            result["return_codes"][stage] = code
            if code != 0:
                raise RuntimeError(f"Training exited with code {code}; see train.log")
            rotation = directory / "R.bin"
            if not rotation.is_file() or rotation.stat().st_size == 0:
                raise RuntimeError("Training completed without a nonempty R.bin; see train.log")
            result["rotation_path"] = str(rotation)
        stage = "eval"
        rotation = Path(result["rotation_path"])
        if "paired_with" in config:
            source_result = json.loads((rotation.parent / "result.json").read_text(encoding="utf-8"))
            if source_result["return_codes"]["train"] != 0 or source_result["rotation_path"] != str(rotation):
                raise RuntimeError(f"Paired rotation training failed: {config['paired_with']}")
        if not rotation.is_file() or rotation.stat().st_size == 0:
            raise RuntimeError(f"Rotation checkpoint is missing or empty: {rotation}")
        result["status"] = "evaluating"
        result.update(read_timings(directory))
        write_result(directory, result)
        code = run_stage(result["commands"][stage], directory / "eval.log", stage)
        result["return_codes"][stage] = code
        # Preserve a completed PPL if a later generation benchmark fails.
        result["final_ppl"] = read_ppl(directory / "eval.log")
        if code != 0:
            raise RuntimeError(f"Evaluation exited with code {code}; see eval.log")
        if args.latency:
            latency = json.loads((directory / "latency.json").read_text(encoding="utf-8"))
            result["latency"] = latency
            for metric in ("ttft_ms", "ttit_ms_per_token"):
                for stat, value in latency[metric].items():
                    result[f"{metric}_{stat}"] = value
            for field in ("generation_peak_allocated_gib", "low_rank_transitions"):
                result[field] = latency[field]
        result["status"] = "success"
    except KeyboardInterrupt:
        result["status"] = "interrupted"
        result["error"] = f"Interrupted during {stage}"
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        result["status"] = f"{stage}_failed"
        result["error"] = str(error)
    finally:
        result.update(read_timings(directory))
        result["finished_at"] = now()
        result["duration_seconds"] = round(time.monotonic() - started, 3)
        write_result(directory, result)
        append_summary(directory.parent, result)
    print(f"  {result['status']}: PPL={result['final_ppl']}" + (f"; {result['error']}" if result["error"] else ""), flush=True)
    return result["status"]


def main(argv=None):
    args = parse_args(argv)
    device = configure_single_gpu()
    try:
        experiments = list(conditions(args))
    except ValueError as error:
        print(f"Invalid EXPERIMENTS configuration: {error}", file=sys.stderr)
        return 1
    if not args.dry_run and importlib.util.find_spec("torch") is None:
        print("PyTorch is unavailable. Run with the Python environment containing SpinQuant's dependencies.", file=sys.stderr)
        return 1
    version = code_version() if not args.dry_run else None
    run_directory = create_run_directory(args.results_dir, dry_run=args.dry_run)
    print(f"CUDA_VISIBLE_DEVICES={device} | {len(experiments)} experiments | results={run_directory}", flush=True)
    failed = 0
    analyses = {}
    for index, config in enumerate(experiments, 1):
        directory = run_directory / config["name"]
        if "paired_with" in config:
            config = dict(config, rotation_checkpoint=str(run_directory / config["paired_with"] / "R.bin"),
                          max_steps=None)
        print(f"[{index}/{len(experiments)}] {directory.name}", flush=True)
        pca_error = None
        if config.get("grouping_method") == "pca":
            folder = pca_directory(config, run_directory)
            if folder not in analyses:
                command = pca_command(config, experiments, run_directory)
                analyses[folder] = None
                if args.dry_run:
                    print(f"  pca: {shlex.join(command)}")
                else:
                    log_path = folder.parent / f"{folder.name}.log"
                    try:
                        folder.parent.mkdir(exist_ok=True)
                        if run_stage(command, log_path, "pca") != 0:
                            analyses[folder] = f"PCA calibration failed; see {log_path}"
                    except OSError as error:
                        analyses[folder] = str(error)
            pca_error = analyses[folder]
        if args.dry_run:
            for stage, command in commands(config, directory, args).items():
                print(f"  {stage}: {shlex.join(command)}")
            continue
        status = run_experiment(config, directory, args, version, pca_error)
        if status == "interrupted":
            return 130
        failed += status != "success"
    if not args.dry_run:
        print(f"Finished: {len(experiments) - failed} succeeded, {failed} failed. Summary: {run_directory / 'summary.csv'}", flush=True)
    return 1 if failed else 0


def interrupt(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
