"""Model components that use the forest-p device dispatcher."""

from . import residual_rms_norm
from ._optional import require_torch

torch = require_torch()


class ResidualRMSNorm(torch.nn.RMSNorm):
    """RMSNorm over a residual sum. Returns (normalized, sum) without in-place updates."""

    def __init__(self, width: int, eps: float | None = 1e-6, *, enabled: bool = True, **kwargs):
        super().__init__(width, eps=eps, **kwargs)
        self.enabled = enabled

    @classmethod
    def from_rms_norm(cls, norm: torch.nn.RMSNorm, *, enabled: bool = True):
        """Use the existing parameter so optimizers and state_dict keys remain valid."""
        if len(norm.normalized_shape) != 1:
            raise ValueError("ResidualRMSNorm normalizes one trailing dimension.")
        result = cls(norm.normalized_shape[0], eps=norm.eps, enabled=enabled,
                     elementwise_affine=False)
        result.elementwise_affine = norm.elementwise_affine
        result.weight = norm.weight
        return result.train(norm.training)

    def forward(self, x: torch.Tensor, residual: torch.Tensor):
        if self.weight is None or self.eps is None:
            # Delegate PyTorch's dtype-dependent default epsilon and unweighted variant.
            summed = x + residual
            norm = torch.nn.functional.rms_norm(summed, self.normalized_shape, self.weight, self.eps)
            return norm.to(summed.dtype), summed
        return residual_rms_norm(x, residual, self.weight, self.eps, enabled=self.enabled)
