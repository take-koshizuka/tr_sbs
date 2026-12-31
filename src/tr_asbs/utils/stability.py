"""Numerical safeguards shared by the ASBS and importance-weighted trainers."""

import torch


def all_ranks_agree(fabric, flag: bool) -> bool:
    """Whether ``flag`` is true on every rank.

    Decisions that change which collective operations a rank runs, such as
    skipping a training step or an epoch, must be taken by all ranks together.
    """
    value = torch.tensor(float(flag), device=fabric.device)
    if fabric.world_size > 1:
        value = fabric.all_reduce(value, reduce_op="sum") / fabric.world_size
    return bool(value >= 1.0)


def all_ranks_have_samples(fabric, buffer, epoch: int) -> bool:
    """Whether ``buffer`` holds samples on every rank.

    A rank with an empty buffer, for instance after all new samples were filtered
    out, can neither train nor join the gradient all-reduce, so all ranks skip the
    training steps of the epoch if any buffer is empty.
    """
    ready = all_ranks_agree(fabric, len(buffer) > 0)
    if not ready and fabric.global_rank == 0:
        print(
            f"[buffer] epoch {epoch}: a buffer is empty, training steps of this epoch skipped",
            flush=True,
        )
    return ready


def all_ranks_finite(fabric, loss: torch.Tensor) -> bool:
    """Whether ``loss`` is finite on every rank.

    A step with a non-finite loss is skipped. With data-parallel training, all ranks
    must skip it together, since a rank that skips ``backward()`` alone blocks the
    gradient all-reduce of the others.
    """
    return all_ranks_agree(fabric, bool(torch.isfinite(loss.detach())))


def clip_per_sample_norm(x: torch.Tensor, max_norm: float | None) -> torch.Tensor:
    """Scale each sample of ``x`` (batch dimension first) to a norm of at most
    ``max_norm``; ``max_norm=None`` returns ``x`` unchanged."""
    if max_norm is None:
        return x
    flat = x.reshape(x.shape[0], -1)
    norm = torch.linalg.vector_norm(flat, dim=-1).detach()
    coef = torch.clamp(max_norm / (norm + 1e-6), max=1.0).unsqueeze(-1)
    return (flat * coef).reshape(x.shape)
