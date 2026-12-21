"""ReSpinQuant subspace residual rotation (Section 3.3, Eqs. 5–11)."""

import torch
from torch import nn


class LowRankResidualRotation(nn.Module):
    def __init__(self, basis, correction):
        super().__init__()
        self.register_buffer("basis", basis.contiguous())
        self.register_buffer("correction", correction.contiguous())

    @classmethod
    @torch.no_grad()
    def from_transition(cls, transition, rank, *, device, dtype):
        """Factor a row-vector transition using the paper's column convention."""
        dim = transition.shape[0]
        if transition.shape != (dim, dim) or not 1 <= rank <= dim:
            raise ValueError("Expected a square transition and 1 <= rank <= hidden size")

        # The decoder applies x @ transition, whereas the paper uses T @ x.
        T = transition.T
        identity = torch.eye(dim, device=T.device, dtype=T.dtype)
        U, _, _ = torch.linalg.svd(T - identity, full_matrices=False)
        Q = U[:, :rank].contiguous()
        T_sub = Q.T @ T @ Q
        U_sub, _, Vh_sub = torch.linalg.svd(T_sub, full_matrices=False)
        M = U_sub @ Vh_sub - torch.eye(rank, device=T.device, dtype=T.dtype)
        return cls(Q.to(device=device, dtype=dtype), M.T.to(device=device, dtype=dtype))

    def forward(self, residual):
        # Row-vector form of Eqs. 9–11. No dense D x D matrix at inference.
        return residual + ((residual @ self.basis) @ self.correction) @ self.basis.T
