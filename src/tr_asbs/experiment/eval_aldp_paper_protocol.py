"""Alanine dipeptide evaluation of a checkpoint, as in the paper (docs/aldp_lj13.md).

Follows Liu et al. (2025, App. D.2, Table 3):

- KL of the reference to the model marginal for phi, psi, gamma1, gamma2, gamma3:
  sum_bins P* log((P* + eps) / (P + eps)) with eps = 1e-5, where P* and P are the
  bin probabilities of 200-bin histograms on [-pi, pi] of all reference samples
  and of `n_samples` model samples.
- W2 on (phi, psi): exact optimal transport between the first `w2_samples` model
  samples and a fixed random subset (seed 0) of `w2_samples` reference samples,
  with the Euclidean distance between the angles; a periodic (torus) variant is
  reported alongside.

In addition: the shares of all samples that have L-chirality and lie in the rare
conformations C7ax (0 <= phi <= 2, psi < 0) or alpha_L (0 <= phi <= 2, psi >= 0),
the share of samples with D-chirality, and W2 between the Cartesian energies of
`energy_samples` model and reference samples. The torsion KLs are reported for
all samples and for L-form samples only. The reference samples are those of the
potential (experiment ad_ic_paper: all 10^6 frames of the MD trajectory).

    python -m tr_asbs.experiment.eval_aldp_paper_protocol experiment=ad_ic_paper \\
        fabric.devices=1 root=<out_dir> \\
        +trainer_module=tr_asbs.experiment.train_gamma_asbs_iw.GammaASBSModule \\
        +checkpoint_path=<run>/checkpoints/<group>/latest.pt \\
        +n_samples=10000000 +chunk_size=25000 +w2_samples=10000 \\
        +energy_samples=100000 +label=<label> +out_dir=<out_dir>

Use tr_asbs.experiment.train_asbs.ASBSModule as trainer_module for ASBS
checkpoints. Samples are generated in chunks of `chunk_size`; `+eval_seed`
(default 0) sets the random seed. Writes <out_dir>/<label>.json and the
histograms to <out_dir>/<label>_hist.npz.
"""

import json
import os
from pathlib import Path

import hydra
import numpy as np
import ot
import torch
from omegaconf import DictConfig

from tr_asbs.potential.alanine_dipeptide_energy import rare_conformation_populations
from tr_asbs.utils.checkpoint import load_sampler_weights
from tr_asbs.utils.distribution_distance import w2_1d_samples
from tr_asbs.utils.md_utils import TORSION_INDICES_MAP, compute_all_dihedrals

NBINS, EPS = 200, 1e-5
KEYS, ROWS = TORSION_INDICES_MAP["keys"], TORSION_INDICES_MAP["indices"]
PHI, PSI = KEYS.index("phi"), KEYS.index("psi")


def _torsions(x: torch.Tensor) -> np.ndarray:
    d = compute_all_dihedrals(x.cpu(), n_particles=22, spatial_dim=3).numpy()
    return d[:, ROWS]  # columns in KEYS order: phi, gamma1, psi, gamma2, gamma3


def _counts(t: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            np.histogram(t[:, i], bins=NBINS, range=(-np.pi, np.pi))[0]
            for i in range(t.shape[1])
        ]
    )


def _kl(ref_counts: np.ndarray, gen_counts: np.ndarray) -> dict:
    p = ref_counts / ref_counts.sum(1, keepdims=True)
    q = gen_counts / np.maximum(gen_counts.sum(1, keepdims=True), 1)
    return {
        f"kl_{k}": float(np.sum(p[i] * np.log((p[i] + EPS) / (q[i] + EPS))))
        for i, k in enumerate(KEYS)
    }


def _w2(a: np.ndarray, b: np.ndarray, periodic: bool) -> float:
    d = a[:, None, :] - b[None, :, :]
    if periodic:
        d = np.remainder(d + np.pi, 2 * np.pi) - np.pi
    m = (d**2).sum(-1)
    wa, wb = np.full(len(a), 1 / len(a)), np.full(len(b), 1 / len(b))
    return float(np.sqrt(ot.emd2(wa, wb, m, numItermax=10_000_000)))


@hydra.main(version_base=None, config_path="../config", config_name="train")
def main(cfg: DictConfig) -> None:
    os.environ["WANDB_MODE"] = "disabled"  # the trainer is only used for sampling
    trainer = hydra.utils.get_class(cfg.trainer_module)(cfg)
    pot = trainer.potential
    ckpt = load_sampler_weights(trainer, cfg.checkpoint_path)

    n_total, chunk = int(cfg.n_samples), int(cfg.chunk_size)
    n_w2, n_e = int(cfg.w2_samples), int(cfg.energy_samples)
    rng = np.random.default_rng(0)

    # Reference
    ref_x = torch.from_numpy(
        pot.ref_samples.xyz.reshape(len(pot.ref_samples), -1)
    ).float()
    ref_t = _torsions(ref_x)
    ref_counts = _counts(ref_t)
    ref_w2 = ref_t[rng.choice(len(ref_t), n_w2, replace=False)][:, [PHI, PSI]]
    with torch.no_grad():
        e_idx = rng.choice(len(ref_x), n_e, replace=False)
        ref_e = torch.cat(
            [
                pot.eval_x(ref_x[e_idx[i : i + chunk]].to(pot.device)).view(-1).cpu()
                for i in range(0, n_e, chunk)
            ]
        )

    # Model samples, generated and evaluated in chunks
    torch.manual_seed(int(cfg.get("eval_seed", 0)))
    trainer.integrator.eval()
    gen_counts = np.zeros_like(ref_counts)
    gen_counts_l = np.zeros_like(ref_counts)
    l_total, n_c7, n_al, done = 0, 0, 0, 0
    gen_w2, gen_e = [], []
    while done < n_total:
        n = min(chunk, n_total - done)
        with torch.no_grad():
            z = trainer.integrator.run(
                initial_data=trainer.source.sample((n,)),
                center_every_step=pot.is_mean_free,
                zero_last_step_noise=False,
                return_trajectory=False,
                progress_bar=False,
            )
            x = pot.native_to_cartesian(z.view(n, -1)).view(n, -1)
            l_form = pot.is_l_form(x).cpu().numpy()
            if sum(len(e) for e in gen_e) < n_e:
                gen_e.append(pot.eval_x(x).view(-1).cpu())
        t = _torsions(x)
        gen_counts += _counts(t)
        gen_counts_l += _counts(t[l_form])
        pops = rare_conformation_populations(t[:, PHI], t[:, PSI], l_form)
        n_c7 += pops["pop_c7ax_L"] * n
        n_al += pops["pop_alphaL_L"] * n
        l_total += int(l_form.sum())
        if sum(len(a) for a in gen_w2) < n_w2:
            gen_w2.append(t[:, [PHI, PSI]])
        done += n
        if (done // chunk) % 40 == 0:
            print(f"  ... {done}/{n_total}", flush=True)
        torch.cuda.empty_cache()

    gen_w2 = np.concatenate(gen_w2)[:n_w2]
    gen_e = torch.cat(gen_e)[:n_e]
    res = {
        "label": cfg.label,
        "checkpoint": str(cfg.checkpoint_path),
        "epoch": ckpt.get("current_epoch"),
        "n_samples": n_total,
        "n_ref": len(ref_t),
        "w2_samples": n_w2,
        "energy_samples": n_e,
    }
    res.update(_kl(ref_counts, gen_counts))
    res.update({f"{k}_Lonly": v for k, v in _kl(ref_counts, gen_counts_l).items()})
    res["w2_phi_psi"] = _w2(gen_w2, ref_w2, periodic=False)
    res["w2_phi_psi_periodic"] = _w2(gen_w2, ref_w2, periodic=True)
    res["energy_w2"] = float(w2_1d_samples(gen_e, ref_e))
    res["energy_median_gen"] = float(gen_e.median())
    res["energy_median_ref"] = float(ref_e.median())
    res["frac_D"] = 1 - l_total / n_total
    res["pop_c7ax_L"], res["pop_alphaL_L"] = n_c7 / n_total, n_al / n_total
    ref_pops = rare_conformation_populations(
        ref_t[:, PHI], ref_t[:, PSI], np.ones(len(ref_t), dtype=bool)
    )
    res.update({f"ref_{k}": v for k, v in ref_pops.items()})
    for k, v in res.items():
        print(f"  {k}: {v}", flush=True)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cfg.label}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(
        out / f"{cfg.label}_hist.npz",
        ref=ref_counts,
        gen=gen_counts,
        gen_L=gen_counts_l,
    )
    print(f"saved {out / (cfg.label + '.json')}", flush=True)


if __name__ == "__main__":
    main()
