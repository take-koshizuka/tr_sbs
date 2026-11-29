"""Numerical safeguards shared by the ASBS and importance-weighted trainers."""

import torch


def all_ranks_finite(fabric, loss: torch.Tensor) -> bool:
    """Whether ``loss`` is finite on every rank.

    A step with a non-finite loss is skipped. With data-parallel training, all ranks
    must skip it together, since a rank that skips ``backward()`` alone blocks the
    gradient all-reduce of the others.
    """
    finite = torch.isfinite(loss.detach()).float()
    if fabric.world_size > 1:
        finite = fabric.all_reduce(finite, reduce_op="sum") / fabric.world_size
    return bool(finite >= 1.0)


def clip_per_sample_norm(x: torch.Tensor, max_norm: float | None) -> torch.Tensor:
    """Scale each sample of ``x`` (batch dimension first) to a norm of at most
    ``max_norm``; ``max_norm=None`` returns ``x`` unchanged."""
    if max_norm is None:
        return x
    flat = x.reshape(x.shape[0], -1)
    norm = torch.linalg.vector_norm(flat, dim=-1).detach()
    coef = torch.clamp(max_norm / (norm + 1e-6), max=1.0).unsqueeze(-1)
    return (flat * coef).reshape(x.shape)
