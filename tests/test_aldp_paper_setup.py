"""Components of the alanine dipeptide setup of the paper (docs/aldp_lj13.md)."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from tr_asbs.process.torsion_prior import TorsionMixturePrior, TorsionUniformPrior
from tr_asbs.train import build_dispatch
from tr_asbs.utils.stability import (
    all_ranks_finite,
    all_ranks_have_samples,
    clip_per_sample_norm,
)

CONFIG = Path(__file__).resolve().parents[1] / "src/tr_asbs/config"


class FakeTorsionPotential:
    """One torsion whose rigid rotation moves z along e_1 by 2 per radian."""

    device = "cpu"
    theta0 = 0.5  # torsion value at z = 0

    def torsion_rotation_vectors(self, names):
        return torch.tensor([[0.0, 2.0, 0.0, 0.0]])

    def torsion_values(self, z, names):
        return self.theta0 + z[:, 1:2] / 2.0


def _prior(cls=TorsionUniformPrior, **kwargs):
    prior = cls(dim=4, scale=1.0, torsions=["phi"], cuts=[2.2], **kwargs)
    prior.setup(FakeTorsionPotential())
    return prior


def test_uniform_component_covers_one_turn_cut_at_the_given_angle():
    prior = _prior()
    theta = FakeTorsionPotential.theta0 + prior.sample(20000)[:, 1] / 2.0
    assert float(prior._hi - prior._lo) == pytest.approx(2 * 2 * math.pi)
    for end in (theta.max(), theta.min()):
        assert math.remainder(float(end) - 2.2, 2 * math.pi) == pytest.approx(
            0, abs=1e-2
        )
    counts = torch.histc(theta, bins=8, min=float(theta.min()), max=float(theta.max()))
    assert (counts / counts.sum() - 1 / 8).abs().max() < 0.02


def test_uniform_log_prob_is_gaussian_times_uniform_inside_and_zero_outside():
    prior = _prior()
    x = torch.tensor([[0.3, 1.0, -0.2, 0.1]])
    expected = (
        -0.5 * (0.3**2 + 0.2**2 + 0.1**2)
        - 1.5 * math.log(2 * math.pi)
        - math.log(4 * math.pi)
    )
    assert float(prior.log_prob(x)) == pytest.approx(expected, rel=1e-5)
    outside = torch.tensor([[0.0, float(prior._hi) + 0.1, 0.0, 0.0]])
    assert prior.log_prob(outside).isneginf().all()


def test_mixture_log_prob_and_weight():
    prior = _prior(TorsionMixturePrior, weight=0.02)
    x = torch.randn(5, 4)
    gauss = -0.5 * x.pow(2).sum(-1) - 2 * math.log(2 * math.pi)
    expected = torch.logaddexp(
        gauss + math.log(0.98), _prior().log_prob(x) + math.log(0.02)
    )
    torch.testing.assert_close(prior.log_prob(x), expected)
    # Only the uniform component reaches |s| > 5 along the torsion direction.
    torch.manual_seed(0)
    s = prior.sample(100000)[:, 1]
    lo, hi = float(prior._lo), float(prior._hi)
    uniform_far = (max(0.0, -5.0 - lo) + max(0.0, hi - 5.0)) / (hi - lo)
    assert float((s.abs() > 5.0).float().mean()) == pytest.approx(
        0.02 * uniform_far, abs=2e-3
    )


def test_prior_requires_setup():
    prior = TorsionUniformPrior(dim=4, scale=1.0, torsions=["phi"], cuts=[2.2])
    with pytest.raises(RuntimeError, match="setup"):
        prior.sample(3)


def test_clip_per_sample_norm():
    x = torch.tensor([[3.0, 4.0], [0.3, 0.4]])
    clipped = clip_per_sample_norm(x, 1.0)
    torch.testing.assert_close(clipped[0], torch.tensor([0.6, 0.8]), atol=1e-5, rtol=0)
    torch.testing.assert_close(clipped[1], x[1])
    assert clip_per_sample_norm(x, None) is x


def test_joint_decisions_on_one_rank(capsys):
    fabric = SimpleNamespace(world_size=1, global_rank=0, device="cpu")
    assert all_ranks_finite(fabric, torch.tensor(1.0))
    assert not all_ranks_finite(fabric, torch.tensor(float("nan")))
    assert all_ranks_have_samples(fabric, [1], epoch=3)
    assert not all_ranks_have_samples(fabric, [], epoch=3)
    assert "epoch 3: a buffer is empty" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("experiment", "mode"),
    [("lj13_asbs_fast", "last"), ("gmm_mode", "full"), ("ad_ic_paper", "last")],
)
def test_asbs_corrector_matching_defaults_to_last(experiment, mode):
    # presets that set corrector_matching_mode: full keep it
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG)):
        cfg = compose(config_name="train", overrides=[f"experiment={experiment}"])
    assert cfg.corrector_matching_mode == mode


def test_buffer_filters_of_the_importance_weighted_trainer_are_opt_in():
    from tr_asbs.experiment.train_gamma_asbs_iw import GammaASBSModule

    potential = SimpleNamespace(
        filter_samples=lambda x: x[:, 0] > 0,  # stands in for the chirality check
        eval=lambda x: x[:, 1],  # energy
    )
    energies = [0.0, 0.0, 2000.0, float("inf")]
    data = {
        "data_0": torch.arange(4.0)[:, None],
        "data_1": torch.tensor([[1.0, -1.0, 1.0, 1.0], energies]).T,
    }

    def kept(**cfg):
        cfg = {"filter_buffer_samples": False, "buffer_energy_max": None, **cfg}
        module = SimpleNamespace(
            cfg=SimpleNamespace(**cfg),
            potential=potential,
            fabric=SimpleNamespace(device="cpu"),
        )
        return (
            GammaASBSModule._filter_populate_data(module, data)["data_0"]
            .view(-1)
            .tolist()
        )

    assert kept() == [0, 1, 2, 3]
    assert kept(filter_buffer_samples=True) == [0, 2, 3]
    assert kept(filter_buffer_samples=True, buffer_energy_max=1000) == [0]


def test_signed_volume_distinguishes_mirror_images():
    pytest.importorskip("openmm")
    from tr_asbs.potential.alanine_dipeptide_energy import signed_volume_ca

    # atoms N, CA (at the origin), C, CB
    x = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]])
    mirrored = x.clone()
    mirrored[0, 2::3] *= -1  # reflection z -> -z
    assert float(signed_volume_ca(x, (0, 1, 2, 3))) > 0
    assert float(signed_volume_ca(mirrored, (0, 1, 2, 3))) < 0


def test_rare_conformation_populations_count_l_form_among_all_samples():
    pytest.importorskip("openmm")
    from tr_asbs.potential.alanine_dipeptide_energy import rare_conformation_populations

    phi = np.array([1.0, 1.0, 1.0, -1.0])
    psi = np.array([-1.0, 1.0, -1.0, -1.0])
    l_form = np.array([True, True, False, True])
    pops = rare_conformation_populations(phi, psi, l_form)
    assert pops == {"pop_c7ax_L": 0.25, "pop_alphaL_L": 0.25}


@pytest.mark.parametrize("method", ["tr-sbs", "asbs"])
def test_paper_preset_settings(method):
    dispatch = build_dispatch(method, "ad_ic_paper")
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG)):
        cfg = compose(config_name="train", overrides=list(dispatch.overrides))
    source = cfg.source
    assert source._target_ == "tr_asbs.process.torsion_prior.TorsionMixturePrior"
    assert (source.torsions, source.cuts, source.weight) == (["phi"], [2.2], 0.02)
    potential = cfg.potential
    assert potential.transform_data_path == potential.ref_samples_path
    assert potential.ref_samples_path.endswith("alanine_dipeptide/val.h5")
    assert potential.transform_max_frames is None
    assert potential.reference_max_frames is None
    assert potential.chirality_filter == "signed_volume"
    assert cfg.filter_buffer_samples
    assert cfg.corrector_matching_mode == "last"
    assert cfg.save_checkpoint_interval_epoch == 500
    assert cfg.fabric.devices == 4
    assert cfg.adjoint_buffer.max_size == cfg.corrector_buffer.max_size == 40000
    assert (cfg.trust_region_bound, cfg.gamma_floor) == (0.2, 0.05)
    assert cfg.per_time_anchor_target
    assert cfg.corrector_target_clip_val is None and cfg.buffer_energy_max is None
