"""Lennard-Jones evaluation of a checkpoint, as in the paper (docs/aldp_lj13.md).

Follows Liu et al. (2025, Fig. 3, LJ-13 and LJ-55 columns):

- W2: exact optimal transport between `n_samples` model and `n_samples` reference
  samples, where the cost between two configurations is computed after optimal
  relabeling of the particles and rigid alignment
  (tr_asbs.utils.distribution_distance.compute_eot).
- E(.)W2: W2 between the energies of the same model and reference samples.

Each trial draws fresh model and reference samples (seed = trial index); the
paper averages three trials. With +ref_floor=true, both metrics are also
reported between two independent sets of reference samples, i.e. the values of
an exact sampler at this sample size.

    python -m tr_asbs.experiment.eval_lj_paper_protocol experiment=lj13_ce_fast \\
        root=<out_dir> \\
        +trainer_module=tr_asbs.experiment.train_gamma_asbs_iw.GammaASBSModule \\
        +checkpoint_path=<run>/checkpoints/<group>/loss_neg_avg_energy_best.pt \\
        +n_samples=2000 +n_trials=3 +label=<label> +out_dir=<out_dir>

Use experiment=lj13_asbs_fast and
+trainer_module=tr_asbs.experiment.train_asbs.ASBSModule for ASBS checkpoints.
Samples are generated in chunks of `+chunk_size` (default 500).
"""

import json
import os
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from tr_asbs.utils.checkpoint import load_sampler_weights
from tr_asbs.utils.distribution_distance import compute_eot, w2_1d_samples


def _metrics(pot, gen: torch.Tensor, ref: torch.Tensor) -> dict:
    w2 = compute_eot(gen, ref, pot.n_particles, pot.spatial_dim)["Eq-EMD2"]
    with torch.no_grad():
        e_gen = pot.eval(gen.to(pot.device)).view(-1).cpu()
        e_ref = pot.eval(ref.to(pot.device)).view(-1).cpu()
    return {
        "w2": float(w2),
        "energy_w2": float(w2_1d_samples(e_gen, e_ref)),
        "energy_median_gen": float(e_gen.median()),
        "energy_median_ref": float(e_ref.median()),
    }


@hydra.main(version_base=None, config_path="../config", config_name="train")
def main(cfg: DictConfig) -> None:
    os.environ["WANDB_MODE"] = "disabled"  # the trainer is only used for sampling
    trainer = hydra.utils.get_class(cfg.trainer_module)(cfg)
    pot = trainer.potential
    ckpt = load_sampler_weights(trainer, cfg.checkpoint_path)

    n, chunk = int(cfg.n_samples), int(cfg.get("chunk_size", 500))
    trainer.integrator.eval()
    trials, floors = [], []
    for trial in range(int(cfg.n_trials)):
        torch.manual_seed(trial)
        gen = []
        for i in range(0, n, chunk):
            m = min(chunk, n - i)
            with torch.no_grad():
                x = trainer.integrator.run(
                    initial_data=trainer.source.sample((m,)),
                    center_every_step=pot.is_mean_free,
                    zero_last_step_noise=False,
                    return_trajectory=False,
                    progress_bar=False,
                )
            gen.append(x.reshape(m, -1).cpu())
        gen = torch.cat(gen)
        ref = pot.sample(n).reshape(n, -1).cpu()
        trials.append(_metrics(pot, gen, ref))
        print(f"trial {trial}: {trials[-1]}", flush=True)
        if cfg.get("ref_floor", False):
            floors.append(_metrics(pot, pot.sample(n).reshape(n, -1).cpu(), ref))
            print(f"trial {trial} reference floor: {floors[-1]}", flush=True)

    res = {
        "label": cfg.label,
        "checkpoint": str(cfg.checkpoint_path),
        "epoch": ckpt.get("current_epoch"),
        "n_samples": n,
        "n_trials": len(trials),
        "trials": trials,
    }
    for k in ("w2", "energy_w2"):
        v = np.array([t[k] for t in trials])
        res[f"{k}_mean"], res[f"{k}_std"] = float(v.mean()), float(v.std())
        if floors:
            f = np.array([t[k] for t in floors])
            res[f"ref_floor_{k}_mean"] = float(f.mean())
            res[f"ref_floor_{k}_std"] = float(f.std())
    print({k: v for k, v in res.items() if k != "trials"}, flush=True)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cfg.label}.json").write_text(json.dumps(res, indent=1))
    print(f"saved {out / (cfg.label + '.json')}", flush=True)


if __name__ == "__main__":
    main()
