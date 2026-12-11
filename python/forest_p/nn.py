"""Model components that use the forest-p device dispatcher."""

from . import residual_rms_norm
from ._optional import require_torch

torch = require_torch()

if torch.backends.mps.is_built():
    from . import _mps_token_embedding
    from ._torch_ops import _uses_autograd_transforms
else:
    _mps_token_embedding = None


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


class TokenEmbedding(torch.nn.Embedding):
    """Embedding with an ordered gradient reduction on supported M5 training inputs."""

    def __init__(self, *args, enabled: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.enabled = enabled

    @classmethod
    def from_embedding(cls, embedding: torch.nn.Embedding, *, enabled: bool = True):
        """Convert an existing embedding while retaining its exact Parameter."""
        weight = embedding.weight
        result = cls(embedding.num_embeddings, embedding.embedding_dim,
                     padding_idx=embedding.padding_idx, max_norm=embedding.max_norm,
                     norm_type=embedding.norm_type, scale_grad_by_freq=embedding.scale_grad_by_freq,
                     sparse=embedding.sparse, _weight=weight, _freeze=not weight.requires_grad,
                     enabled=enabled)
        result.weight = weight
        return result.train(embedding.training)

    def forward(self, indices: torch.Tensor):
        if (self.enabled and _mps_token_embedding is not None
                and torch.is_grad_enabled() and self.weight.requires_grad
                and self.padding_idx is None and self.max_norm is None
                and not self.scale_grad_by_freq and not self.sparse
                and not _uses_autograd_transforms()
                and _mps_token_embedding.supports(indices, self.weight)):
            return _mps_token_embedding.embedding(indices, self.weight)
        return super().forward(indices)


from ._compiled_ffn import GELUMLP, compile_training
