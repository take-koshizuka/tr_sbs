"""Ramachandran plot (model vs. reference) of an alanine dipeptide checkpoint.

Generates `n_samples` samples, plots the densities of (phi, psi) of the model and
of the reference side by side on a log scale, and reports the shares of all
samples that have L-chirality and lie in C7ax (dashed box) or alpha_L.

    python -m tr_asbs.experiment.plot_aldp_ramachandran experiment=ad_ic_paper \\
        fabric.devices=1 root=<out_dir> \\
        +trainer_module=tr_asbs.experiment.train_gamma_asbs_iw.GammaASBSModule \\
        +checkpoint_path=<run>/checkpoints/<group>/latest.pt \\
        +n_samples=1000000 +chunk_size=25000 +nbins=200 +dpi=150 \\
        +run_label=TR-SBS +out_png=<out_dir>/<file>.png

+plot_title replaces the default title of the model panel; +out_npz=<file>.npz
additionally saves (phi, psi) and the chirality of every sample.
"""

import os
from pathlib import Path

import hydra
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm
from omegaconf import DictConfig

from tr_asbs.potential.alanine_dipeptide_energy import rare_conformation_populations
from tr_asbs.utils.checkpoint import load_sampler_weights
from tr_asbs.utils.md_utils import compute_all_dihedrals, extract_phi_psi

matplotlib.use("Agg")


def _phi_psi(x: torch.Tensor) -> np.ndarray:
    d = compute_all_dihedrals(x.cpu(), n_particles=22, spatial_dim=3)
    return extract_phi_psi(d).numpy()


@hydra.main(version_base=None, config_path="../config", config_name="train")
def main(cfg: DictConfig) -> None:
    os.environ["WANDB_MODE"] = "disabled"  # the trainer is only used for sampling
    trainer = hydra.utils.get_class(cfg.trainer_module)(cfg)
    pot = trainer.potential
    epoch = load_sampler_weights(trainer, cfg.checkpoint_path).get("current_epoch")

    n, chunk = int(cfg.n_samples), int(cfg.chunk_size)
    torch.manual_seed(0)
    trainer.integrator.eval()
    gen, l_form = [], []
    for i in range(0, n, chunk):
        m = min(chunk, n - i)
        with torch.no_grad():
            z = trainer.integrator.run(
                initial_data=trainer.source.sample((m,)),
                center_every_step=pot.is_mean_free,
                zero_last_step_noise=False,
                return_trajectory=False,
                progress_bar=False,
            )
            x = pot.native_to_cartesian(z.view(m, -1)).view(m, -1)
            l_form.append(pot.is_l_form(x).cpu().numpy())
        gen.append(_phi_psi(x))
    gen, l_form = np.concatenate(gen), np.concatenate(l_form)
    ref_x = torch.from_numpy(pot.ref_samples.xyz.reshape(len(pot.ref_samples), -1))
    ref = _phi_psi(ref_x.float())
    if cfg.get("out_npz"):
        Path(cfg.out_npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cfg.out_npz,
            phi_psi=gen.astype(np.float32),
            l_form=l_form,
            ref_phi_psi=ref.astype(np.float32),
            epoch=-1 if epoch is None else epoch,
            title=cfg.get("plot_title") or str(cfg.run_label),
        )

    edges = np.linspace(-np.pi, np.pi, int(cfg.nbins) + 1)
    h_gen = np.histogram2d(gen[:, 0], gen[:, 1], bins=[edges, edges], density=True)[0]
    h_ref = np.histogram2d(ref[:, 0], ref[:, 1], bins=[edges, edges], density=True)[0]
    vmax = max(h_gen.max(), h_ref.max())
    norm = LogNorm(vmin=vmax * 1e-5, vmax=vmax)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), constrained_layout=True)
    gen_title = cfg.get("plot_title") or f"generated ({cfg.run_label}, epoch {epoch})"
    panels = [
        (axes[0], h_gen, gen, l_form, gen_title),
        (axes[1], h_ref, ref, np.ones(len(ref), bool), "reference (MD)"),
    ]
    for ax, h, a, lf, title in panels:
        im = ax.pcolormesh(
            edges,
            edges,
            np.where(h > 0, h, np.nan).T,
            norm=norm,
            cmap="viridis",
            shading="flat",
            rasterized=True,
        )
        pops = rare_conformation_populations(a[:, 0], a[:, 1], lf)
        c7, al = pops["pop_c7ax_L"], pops["pop_alphaL_L"]
        ax.set_title(
            f"{title}\nN={len(a):,}   C7ax {c7 * 100:.3f}%   $\\alpha_L$ {al * 100:.3f}%",
            fontsize=11,
        )
        ax.set_xlabel(r"$\phi$")
        ax.set_ylabel(r"$\psi$")
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(-np.pi, np.pi)
        ax.set_aspect("equal")
        box = plt.Rectangle(
            (0, -np.pi), 2, np.pi, fill=False, ec="red", lw=0.8, ls="--"
        )
        ax.add_patch(box)
    fig.colorbar(im, ax=axes, shrink=0.9, label="density (log scale)")
    out = Path(cfg.out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=int(cfg.dpi))
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
