#!/usr/bin/env python3
"""Run explicitly named rotation-training or evaluation-only experiments.

Edit EXPERIMENTS below to specify each experiment's complete conditions.
Use the Python environment containing SpinQuant's dependencies:

    python scripts/run_experiments.py --dry-run
    python scripts/run_experiments.py --experiments dense_4bit rank32_4bit --dry-run

Remove --dry-run to execute. CUDA_VISIBLE_DEVICES selects the GPUs. Use
--train-gpus N for FSDP rotation training on N GPUs; PTQ uses one GPU.
Without --experiments, every configured entry runs.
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
from curses import meta
from datetime import datetime, timedelta, timezone
import fcntl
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


ROOT = Path(__file__).resolve().parents[1]
MAX_STEPS = 100
RUN_TIMEZONE = timezone(timedelta(hours=9), "KST")

# 실행할 실험을 아래에 직접 정의합니다. 각 항목은 한 번씩, 작성 순서대로 실행됩니다.
# model은 Hugging Face 모델 ID 또는 로컬 모델 디렉터리입니다.
# groupnum은 Attention/MLP block을 나눌 그룹 개수입니다 (1B: 1, 2, 4, 8, 16, 32).
# groupnum 대신 layerwise를 지정할 수 있습니다: True는 기존 full layer-wise, False는 global.
# groupnum과 layerwise 중 정확히 하나만 지정해야 합니다.
# rotation_checkpoint를 지정하면 기존 R.bin으로 PTQ만 진행합니다.
# paired_with는 같은 실행에서 먼저 학습한 실험의 R.bin을 공유합니다.
# transition_rank: None은 dense, 0은 identity, 양수는 low-rank입니다.
EXPERIMENTS = {
    "3bit_rank0": {
        "model": "meta-llama/Meta-Llama-3-8B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "groupnum": 64,
        "learning_rate": 15,
        "transition_rank": 0,
    },
    "3bit_rank8": {
        "model": "meta-llama/Meta-Llama-3-8B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "groupnum": 64,
        "learning_rate": 15,
        "transition_rank": 8,
    },
    "3bit_rank16": {
        "model": "meta-llama/Meta-Llama-3-8B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "groupnum": 64,
        "learning_rate": 15,
        "transition_rank": 16,
    },
    "3bit_rank32": {
        "model": "meta-llama/Meta-Llama-3-8B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "groupnum": 64,
        "learning_rate": 15,
        "transition_rank": 32,
    },
    "3bit_rank64": {
        "model": "meta-llama/Meta-Llama-3-8B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "groupnum": 64,
        "learning_rate": 15,
        "transition_rank": 64,
    },
    "3bit_rank128": {
        "model": "meta-llama/Meta-Llama-3-8B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "groupnum": 64,
        "learning_rate": 15,
        "transition_rank": 128,
    },
    "3bit_rank4096": {
        "model": "meta-llama/Meta-Llama-3-8B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "groupnum": 64,
        "learning_rate": 15,
        "transition_rank": 4096,
    },
    "3bit_dense": {
        "model": "meta-llama/Meta-Llama-3-8B",
        "w_bits": 3,
        "a_bits": 3,
        "kv_bits": 3,
        "groupnum": 64,
        "learning_rate": 15,
        "transition_rank": None,
    },
}

TIMING_LOG_FIELDS = {
    "train.log": {"Rotation training time": "rotation_optimize_seconds"},
    "eval.log": {
        "Rotation fuse time": "rotation_fusion_seconds",
        "Evaluation time": "evaluation_seconds",
    },
}
TIMING_FIELDS = [field for labels in TIMING_LOG_FIELDS.values() for field in labels.values()]

SUMMARY_FIELDS = [
    "experiment", "model", "w_bits", "a_bits", "kv_bits", "groupnum", "layerwise",
    "learning_rate", "max_steps", "seed", "transition_rank", "status", "final_ppl",
    "started_at", "finished_at", "duration_seconds", *TIMING_FIELDS, "rotation_path", "result_dir", "error",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--experiments", nargs="+", choices=list(EXPERIMENTS), metavar="NAME",
        help="Run only these names, in EXPERIMENTS order (default: all entries)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Rotation/PTQ seed (Trainer seed stays 42)")
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument(
        "--train-gpus", type=int, default=1,
        help="Number of GPUs for rotation training; values greater than 1 enable FSDP",
    )
    parser.add_argument(
        "--transition-rank", type=int, nargs="?", const=32, default=None,
        help="Override the configured PTQ transition rank (flag alone for rank 32, 0 for identity)",
    )
    parser.add_argument(
        "--kv-groupsize", type=int, default=128,
        help="Default: %(default)s. K requires the model head dimension or -1 (token-wise).",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=ROOT / "result",
        help="Parent directory for experiment(timestamp) run folders (default: %(default)s)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running or writing files")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2**32 - 1")
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be positive")
    if args.train_gpus < 1:
        parser.error("--train-gpus must be positive")
    if args.transition_rank is not None and args.transition_rank < 0:
        parser.error("--transition-rank must be nonnegative")
    if args.kv_groupsize != -1 and args.kv_groupsize < 1:
        parser.error("--kv-groupsize must be positive or -1")
    args.results_dir = args.results_dir.resolve()
    return args


def conditions(args):
    required = {"model", "w_bits", "a_bits", "kv_bits"}
    optional = {"transition_rank", "paired_with"}
    selected = set(args.experiments) if args.experiments else set(EXPERIMENTS)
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
                "exactly one of learning_rate or rotation_checkpoint, and optionally transition_rank or paired_with"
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
            training_fields = set(definition) - optional
            if (training_fields != set(source_definition) - optional
                    or any(definition[field] != source_definition[field] for field in training_fields)):
                raise ValueError(f"{name}: paired experiments must have matching training conditions")
            if source not in selected:
                # Selecting only this experiment still supports fresh rotation training.
                config.pop("paired_with")
        if Path(config["model"]).is_dir():
            config["model"] = str(Path(config["model"]).resolve())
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


def commands(config, directory, args):
    # Use this interpreter for both torchrun and its worker, so the active
    # environment supplies all dependencies. --standalone allocates a free port.
    launcher = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc_per_node=1"]
    train_launcher = launcher[:-1] + [f"--nproc_per_node={args.train_gpus}"]
    layout = (
        ["--groupnum", str(config["groupnum"])]
        if "groupnum" in config else
        ["--layerwise" if config["layerwise"] else "--no-layerwise"]
    )
    common = [
        "--input_model", config["model"],
        "--model_max_length", "2048", "--fp16", "False", "--bf16", "True",
        "--save_safetensors", "False", "--seed", str(config["seed"]),
        "--a_bits", str(config["a_bits"]),
        "--k_bits", str(config["kv_bits"]), "--v_bits", str(config["kv_bits"]),
        *layout,
        "--w_clip", "--a_asym", "--k_asym", "--v_asym",
        "--k_groupsize", str(args.kv_groupsize), "--v_groupsize", str(args.kv_groupsize),
        "--report_to", "none",
    ]
    stages = {}
    rotation = config.get("rotation_checkpoint", directory / "R.bin")
    if "rotation_checkpoint" not in config:
        stages["train"] = train_launcher + [str(ROOT / "optimize_rotation.py")] + common + [
            "--w_bits", "16",
            "--output_rotation_path", str(directory),
            "--output_dir", str(directory / "output"),
            "--logging_dir", str(directory / "logs"),
            "--log_on_each_node", "False", "--per_device_train_batch_size", "1",
            "--logging_steps", "1", "--learning_rate", str(config["learning_rate"]),
            "--weight_decay", "0.", "--lr_scheduler_type", "cosine",
            "--gradient_checkpointing", "True", "--max_steps", str(MAX_STEPS),
            "--save_strategy", "no", "--disable_tqdm", "True",
        ]
        if args.train_gpus > 1:
            stages["train"] += [
                "--fsdp", "full_shard auto_wrap",
                "--fsdp_transformer_layer_cls_to_wrap", "LlamaDecoderLayer",
            ]
    evaluate = launcher + [str(ROOT / "ptq.py")] + common + [
        "--w_bits", str(config["w_bits"]), "--no-w_rtn",
        "--output_dir", str(directory / "eval_output"),
        "--logging_dir", str(directory / "eval_logs"),
        "--do_train", "False", "--do_eval", "True",
        "--per_device_eval_batch_size", str(args.eval_batch_size),
        "--rotate", "--optimized_rotation_path", str(rotation),
    ]
    if config.get("transition_rank") is not None:
        evaluate += ["--transition_rank", str(config["transition_rank"])]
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
    with (results_dir / "summary.csv").open("a+", newline="", encoding="utf-8") as output:
        # Keep header and rows intact if separate runners share this directory.
        fcntl.flock(output, fcntl.LOCK_EX)
        output.seek(0)
        reader = csv.DictReader(output)
        previous_fields = reader.fieldnames
        # Preserve old rows and any extra columns when adding timing fields.
        fields = SUMMARY_FIELDS + [key for key in (previous_fields or []) if key not in SUMMARY_FIELDS]
        if previous_fields and previous_fields != fields:
            previous_rows = list(reader)
            if any(None in old_row or any(value is None for value in old_row.values())
                   for old_row in previous_rows):
                raise ValueError("summary.csv has malformed rows; refusing to rewrite it")
            output.seek(0)
            output.truncate()
            migrated_writer = csv.DictWriter(output, fieldnames=fields)
            migrated_writer.writeheader()
            migrated_writer.writerows(previous_rows)
        output.seek(0, os.SEEK_END)
        writer = csv.DictWriter(output, fieldnames=fields)
        if output.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
        output.flush()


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
        log.write(f"# started_at: {now()}\n# cwd: {ROOT}\n# command: {shlex.join(command)}\n\n")
        log.flush()
        environment = dict(os.environ, PYTHONUNBUFFERED="1")
        # PyTorch honors this variable when choosing the worker interpreter.
        environment["PYTHON_EXEC"] = sys.executable
        process = subprocess.Popen(
            command, cwd=ROOT, env=environment, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            return process.wait()
        except BaseException:
            # A terminal interrupt must not leave torchrun/GPU workers running.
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
                    match = re.search(re.escape(label) + r" is:\s*(\S+)\s+seconds\b", line)
                    if match:
                        try:
                            value = float(match.group(1))
                        except ValueError:
                            continue
                        if math.isfinite(value) and value >= 0:
                            timings[field] = value
    return timings


def run_experiment(config, directory, args, version):
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    stage_commands = commands(config, directory, args)
    stage = "train" if "train" in stage_commands else "eval"
    result = {
        "experiment": config["name"], "conditions": config,
        "status": "training" if stage == "train" else "evaluating", "final_ppl": None, "error": None,
        "started_at": now(), "finished_at": None, "duration_seconds": None,
        **dict.fromkeys(TIMING_FIELDS),
        "result_dir": str(directory), "rotation_path": config.get("rotation_checkpoint"),
        "return_codes": {"train": None, "eval": None},
        "commands": stage_commands,
        "evaluation": {
            "dataset": "Salesforce/wikitext", "subset": "wikitext-2-raw-v1",
            "split": "test", "sequence_length": 2048,
            "batch_size": args.eval_batch_size,
            "weight_quantization": "gptq" if config["w_bits"] < 16 else "none",
            "calibration_samples": 128,
        },
        "settings": {"trainer_seed": 42, "kv_groupsize": args.kv_groupsize, "train_gpus": args.train_gpus},
        "code": version, "python": sys.executable,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    write_result(directory, result)
    try:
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
        if code != 0:
            raise RuntimeError(f"Evaluation exited with code {code}; see eval.log")
        result["final_ppl"] = read_ppl(directory / "eval.log")
        result["status"] = "success"
    except KeyboardInterrupt:
        result["status"] = "interrupted"
        result["error"] = f"Interrupted during {stage}"
    except (OSError, ValueError, RuntimeError) as error:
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
    print(f"{len(experiments)} experiments; results={run_directory}", flush=True)
    failed = 0
    for index, config in enumerate(experiments, 1):
        directory = run_directory / config["name"]
        if "paired_with" in config:
            config = dict(config, rotation_checkpoint=str(run_directory / config["paired_with"] / "R.bin"),
                          max_steps=None)
        print(f"[{index}/{len(experiments)}] {directory.name}", flush=True)
        if args.dry_run:
            for stage, command in commands(config, directory, args).items():
                print(f"  {stage}: {shlex.join(command)}")
            continue
        status = run_experiment(config, directory, args, version)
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
