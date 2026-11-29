"""Priors that spread a share of the initial states uniformly along named torsions.

Used for alanine dipeptide in internal coordinates: the prior
``(1 - w) N(0, scale^2 I) + w rho_phi`` lets a small share ``w`` of the initial
states cover every value of the backbone torsion phi, including the weakly
populated C7ax region, while the bulk of the prior is unchanged.

Both priors need the target potential to define the torsion directions and are
therefore set up in two steps: ``prior = TorsionMixturePrior(...)`` followed by
``prior.setup(potential)``. The trainers call ``setup`` after instantiating the
source when it is defined. The potential must provide
``torsion_rotation_vectors(names)`` and ``torsion_values(z, names)``, see
:class:`tr_asbs.potential.alanine_dipeptide_energy.AlanineDipeptideEnergyIC`.
"""

from __future__ import annotations

import math

import torch

from tr_asbs.process.source import Prior


class TorsionUniformPrior(Prior):
    """Gaussian prior with a uniform component along the rigid rotation about each torsion.

    ``z = P_perp(xi) + sum_i s_i u_i`` with ``xi ~ N(0, scale^2 I)`` and
    ``s_i ~ U(lo_i, hi_i)``, where ``u_i`` is the unit direction in z-space of a
    rigid rotation about torsion ``i`` and ``hi_i - lo_i`` corresponds to one full
    turn of that torsion. The turn is cut at the angle ``cuts[i]``, which should lie
    in a region of negligible target density, so that every other value of the
    torsion is covered.
    """

    def __init__(self, dim: int, scale: float, torsions, cuts, device: str = "cpu"):
        super().__init__()
        self._dim = int(dim)
        self._scale = float(scale)
        self.torsions = list(torsions)
        self.cuts = [float(c) for c in cuts]
        if len(self.torsions) != len(self.cuts):
            raise ValueError("torsions and cuts must have the same length")
        self.device = device
        self._dirs = None

    @torch.no_grad()
    def setup(self, potential) -> None:
        """Compute the torsion directions and the uniform ranges from ``potential``."""
        # Explicit devices throughout: the trainers call this inside
        # fabric.init_module(), which changes the default device of new tensors.
        cpu = torch.device("cpu")
        g = potential.torsion_rotation_vectors(self.torsions).double().to(cpu)
        norms = g.norm(dim=1)  # z-space displacement per radian of each torsion
        u = g / norms[:, None]
        gram = u @ u.T
        eye = torch.eye(len(u), dtype=gram.dtype, device=cpu)
        if (gram - eye).abs().max() > 1e-3:
            raise ValueError(f"torsion rotation directions are not orthogonal: {gram}")
        z0 = torch.zeros(1, self._dim, device=potential.device)
        theta0 = potential.torsion_values(z0, self.torsions)[0].double().to(cpu)
        cuts = torch.tensor(self.cuts, dtype=torch.float64, device=cpu)
        hi = norms * torch.remainder(cuts - theta0, 2 * math.pi)
        self._dirs = u.float().to(self.device)
        self._lo = (hi - 2 * math.pi * norms).float().to(self.device)
        self._hi = hi.float().to(self.device)

    def _check_setup(self) -> None:
        if self._dirs is None:
            raise RuntimeError(f"{type(self).__name__}.setup(potential) was not called")

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def cov(self) -> float:
        raise NotImplementedError(f"{type(self).__name__} is not Gaussian")

    def _log_gauss(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        """Log-density of N(0, scale^2 I) in dim dimensions at x."""
        log_norm = 0.5 * dim * math.log(2 * math.pi * self._scale**2)
        return -0.5 * x.pow(2).sum(-1) / self._scale**2 - log_norm

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        self._check_setup()
        s = x @ self._dirs.T
        x_perp = x - s @ self._dirs
        log_gauss = self._log_gauss(x_perp, self._dim - self._dirs.shape[0])
        log_unif = -torch.log(self._hi - self._lo).sum()
        inside = ((s >= self._lo) & (s <= self._hi)).all(-1)
        return torch.where(
            inside, log_gauss + log_unif, torch.full_like(log_gauss, -float("inf"))
        )

    def sample(self, size) -> torch.Tensor:
        self._check_setup()
        size = (size,) if isinstance(size, int) else tuple(size)
        xi = torch.randn(*size, self._dim, device=self.device) * self._scale
        xi = xi - (xi @ self._dirs.T) @ self._dirs
        k = self._dirs.shape[0]
        s = self._lo + torch.rand(*size, k, device=self.device) * (self._hi - self._lo)
        return xi + s @ self._dirs


class TorsionMixturePrior(TorsionUniformPrior):
    """``(1 - weight) N(0, scale^2 I) + weight TorsionUniformPrior``.

    The usual Gaussian prior, with a share ``weight`` of the samples spread uniformly
    along the named torsions, so that rare torsion states are seeded without moving
    the bulk of the prior.
    """

    def __init__(
        self, dim: int, scale: float, torsions, cuts, weight: float, device: str = "cpu"
    ):
        super().__init__(dim, scale, torsions, cuts, device)
        if not 0.0 < weight < 1.0:
            raise ValueError("weight must lie in (0, 1)")
        self.weight = float(weight)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        return torch.logaddexp(
            self._log_gauss(x, self._dim) + math.log1p(-self.weight),
            super().log_prob(x) + math.log(self.weight),
        )

    def sample(self, size) -> torch.Tensor:
        size = (size,) if isinstance(size, int) else tuple(size)
        gauss = torch.randn(*size, self._dim, device=self.device) * self._scale
        pick = torch.rand(*size, 1, device=self.device) < self.weight
        return torch.where(pick, super().sample(size), gauss)
