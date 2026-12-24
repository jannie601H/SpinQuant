"""Choose the experiment device before PyTorch or Transformers initializes CUDA."""

import os


def configure_single_gpu() -> str:
    if (
        os.environ.get("WORLD_SIZE", "1") != "1"
        or os.environ.get("LOCAL_WORLD_SIZE", "1") != "1"
        or os.environ.get("LOCAL_RANK", "-1") != "-1"
        or os.environ.get("RANK", "0") != "0"
        or os.environ.get("ACCELERATE_USE_FSDP", "").lower() == "true"
    ):
        raise SystemExit("Distributed launch detected. Run SpinQuant directly with Python on one GPU.")

    # Preserve scheduler assignments, including GPU UUIDs and reordered lists.
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",", 1)[0].strip()
    if device in ("", "-1"):
        raise SystemExit("CUDA_VISIBLE_DEVICES hides all GPUs. Select one CUDA device.")
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    return device
