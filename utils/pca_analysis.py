"""Streaming PCA of the inputs to the fused FP decoder's Q and gate projections."""

from contextlib import ExitStack

import torch

from utils.fuse_norm_utils import fuse_layer_norms


class BlockMoments:
    """Merge batches of centered token observations without retaining activations."""

    def __init__(self, dim, device):
        self.count = 0
        self.mean = torch.zeros(dim, device=device, dtype=torch.float32)
        self.scatter = torch.zeros(dim, dim, device=device, dtype=torch.float32)

    def update(self, module, inputs):
        x = inputs[0].detach()
        if x.ndim != 3 or x.shape[-1] != self.mean.numel():
            raise ValueError(f"Unexpected projection input shape: {tuple(x.shape)}")
        x = x.flatten(0, 1).float()
        batch_size = x.shape[0]
        total = self.count + batch_size
        mean = x.mean(0)
        delta = mean - self.mean
        centered = x - mean  # Never mutate the tensor about to enter the projection.
        self.scatter.addmm_(centered.T, centered)
        self.scatter.addr_(delta, delta, alpha=self.count * batch_size / total)
        self.mean.add_(delta, alpha=batch_size / total)
        self.count = total

    def components(self, top_k):
        if not 1 <= top_k <= min(self.count - 1, self.mean.numel()):
            raise ValueError("Invalid PCA dimension for the observed token count and hidden size")
        # One matrix at a time. Work in FP64 for the symmetric eigensolve.
        covariance = self.scatter.to(device="cpu", dtype=torch.float64) / (self.count - 1)
        if not torch.isfinite(covariance).all():
            raise ValueError("Non-finite activation covariance")
        values, vectors = torch.linalg.eigh(covariance)
        values = values.flip(0).clamp_min_(0)
        if values.sum() <= 0:
            raise ValueError("Cannot compute PCA on constant activations")
        return vectors[:, -top_k:].flip(1).contiguous(), values[:top_k] / values.sum()


@torch.no_grad()
def collect_components(model, loader, top_k):
    """Prepare a fresh unrotated model once, then run only the decoder backbone."""
    if getattr(model.config, "pretraining_tp", 1) != 1:
        raise ValueError("Projection hooks require pretraining_tp=1")
    if getattr(model, "is_quantized", False) or getattr(model.config, "quantization_config", None):
        raise ValueError("PCA requires an unquantized model")
    model.eval()
    # Final-norm fusion must not change the tied input embedding.
    if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone(), requires_grad=False)
    model.config.tie_word_embeddings = False
    fuse_layer_norms(model)

    device = model.model.embed_tokens.weight.device
    moments = []
    total_tokens = 0
    with ExitStack() as hooks:
        for layer in model.model.layers:
            for proj in (layer.self_attn.q_proj, layer.mlp.gate_proj):
                if not isinstance(proj, torch.nn.Linear):
                    raise ValueError("Expected plain FP projection layers before quantization")
                stats = BlockMoments(model.config.hidden_size, device)
                moments.append(stats)
                hooks.callback(proj.register_forward_pre_hook(stats.update).remove)
        for tokens, _ in loader:
            model.model(input_ids=tokens.to(device), use_cache=False)
            total_tokens += tokens.numel()
    if any(stats.count != total_tokens for stats in moments):
        raise RuntimeError("Each projection must see every calibration token exactly once")
    bases, explained = zip(*(stats.components(top_k) for stats in moments))
    return torch.stack(bases), torch.stack(explained)


def subspace_similarity(bases):
    """S[i,j] = ||U_i.T @ U_j||_F^2 / k for a [blocks, hidden, k] tensor."""
    blocks, _, k = bases.shape
    rows = bases.transpose(1, 2).flatten(0, 1)
    gram = rows @ rows.T
    similarity = gram.square().view(blocks, k, blocks, k).sum((1, 3)) / k
    similarity = (similarity + similarity.T) / 2
    return similarity.clamp_(0, 1).fill_diagonal_(1)
