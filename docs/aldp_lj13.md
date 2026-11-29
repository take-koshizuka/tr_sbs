# Alanine dipeptide and LJ-13 runs of the paper

This page lists the settings and commands of the alanine dipeptide runs
(Section 4.3, Appendices B.4 and C.6) and the LJ-13 runs (Appendix C.7) of the
paper "A Trust Region Approach for Learning Schrödinger Bridges". All runs use
seed 0. Training on GPUs is not bit-for-bit reproducible across hardware, so a
rerun on other GPUs behaves like a run with another seed.

Install the molecular dependencies first:

```bash
uv sync --locked --extra molecular --extra cuda
```

W&B logging is enabled by default; set `WANDB_ENTITY` and `WANDB_PROJECT`, or
`WANDB_MODE=offline`. Commands are run from the repository root. Replace
`<root>` by the output directory.

## Alanine dipeptide

### Data

The target is alanine dipeptide in internal coordinates (60 dimensions), as in
Midgley et al. (2023) and Liu et al. (2025). The preset `ad_ic_paper` uses the
MD trajectory `val.h5` (10^6 frames) of the dataset
[Alanine dipeptide in an implicit solvent at 300K](https://doi.org/10.5281/zenodo.6993124)
(Stimper et al., 2022), saved as `data/alanine_dipeptide/val.h5`
(MD5 `7f93e4931ae4b2ef424d15b42218c9db`). As in the paper, all frames are used
both to calibrate the internal-coordinate transform and as reference samples;
the preset `ad_ic_gamma_asbs` instead uses disjoint subsets of 4,096 frames
(see [reproducibility](reproducibility.md)).

### Settings

The preset [`ad_ic_paper`](../src/tr_asbs/config/experiment/ad_ic_paper.yaml)
contains all settings of the paper's runs. Both methods use:

- the prior `(1 - w) N(0, I) + w rho_phi` with `w = 0.02`, where `rho_phi`
  replaces the Gaussian component along a rigid rotation about the torsion phi
  by a uniform distribution over one full turn of phi, cut at phi = 2.2
  ([`TorsionMixturePrior`](../src/tr_asbs/process/torsion_prior.py));
- 40 outer loops of 2,000 epochs of adjoint matching and 1,000 epochs of
  corrector matching (120,000 epochs), 100 steps per epoch;
- data-parallel training on 4 GPUs with, per GPU, batch size 500, buffers of
  40,000 samples, and 1,000 new samples per epoch;
- discarding of samples with D-chirality before they enter the buffers, using
  the sign of the signed volume at C-alpha (`chirality_filter: signed_volume`,
  `filter_buffer_samples: true`);
- clipping of the energy gradient in the terminal cost and of the network
  outputs at 100, and of the gradient norm at 100.

TR-SBS uses `trust_region_bound` (epsilon) 0.2, the importance-weight clip 10,
500 initial states per GPU and 20 paths per state for the dual problem of
gamma, and the two modifications of Appendix B.4: `gamma_floor: 0.05` and
`per_time_anchor_target: true`. ASBS uses corrector matching at t = T only
(`corrector_matching_mode: last`); the ASBS trainer ignores the TR-SBS
settings.

### Training

TR-SBS (Figure 6, Tables 1 and 5; about 230 hours on 4 NVIDIA A40 GPUs):

```bash
uv run python -m tr_asbs.train --method tr-sbs --experiment ad_ic_paper \
  seed=0 name=aldp_tr_sbs root=<root> checkpoint_group_id=aldp_tr_sbs
```

With `checkpoint_group_id` set, an interrupted run continues from its last
checkpoint when it is started again with `resume=true` added; the paper's run
was not interrupted.

ASBS (Tables 1 and 5). The paper's run diverged between 54,000 and 54,500
epochs. The ASBS trainer writes a checkpoint every 500 epochs
(`save_checkpoint_interval_epoch`), and `keep_periodic_checkpoints=true` keeps
a copy of each in `periodic/`, including the one at 48,500 epochs from which
the next two runs start:

```bash
uv run python -m tr_asbs.train --method asbs --experiment ad_ic_paper \
  seed=0 name=aldp_asbs root=<root> checkpoint_group_id=aldp_asbs \
  keep_periodic_checkpoints=true
```

ASBS resumed at 48,500 epochs with the same settings and newly filled buffers
("ASBS, resumed" in Table 5):

```bash
dir=<root>/aldp_asbs_resumed/checkpoints/aldp_asbs_resumed
mkdir -p $dir
cp <root>/aldp_asbs/checkpoints/aldp_asbs/periodic/epoch_048500.pt $dir/latest.pt
uv run python -m tr_asbs.train --method asbs --experiment ad_ic_paper \
  seed=0 name=aldp_asbs_resumed root=<root> checkpoint_group_id=aldp_asbs_resumed \
  resume=true keep_periodic_checkpoints=true
```

ASBS resumed at 48,500 epochs with the norm of the corrector's regression
target clipped at 100 per sample and samples with an energy above 1,000
discarded before they enter the buffers ("ASBS, clipped" in Figure 6 and
Tables 1 and 5): as above, with the name and group `aldp_asbs_clipped` and the
additional arguments

```bash
  corrector_target_clip_val=100 buffer_energy_max=1000
```

Every 500 epochs, training logs the shares of 2,000 samples that have
L-chirality and lie in C7ax or alpha_L (`loss/pop_c7ax_L`,
`loss/pop_alphaL_L`, Figure 12) and the share of D-form samples
(`loss/frac_D_chirality`).

### Evaluation

The metrics of Tables 1 and 5 use 10^7 model samples, all reference samples
for the torsion KL divergences, and 10^4 samples of each for W2:

```bash
uv run python -m tr_asbs.experiment.eval_aldp_paper_protocol \
  experiment=ad_ic_paper fabric.devices=1 root=<root>/eval \
  +trainer_module=tr_asbs.experiment.train_gamma_asbs_iw.GammaASBSModule \
  +checkpoint_path=<root>/aldp_tr_sbs/checkpoints/aldp_tr_sbs/latest.pt \
  +n_samples=10000000 +chunk_size=25000 +w2_samples=10000 +energy_samples=100000 \
  +label=aldp_tr_sbs_120k +out_dir=<root>/eval
```

For ASBS checkpoints, use
`+trainer_module=tr_asbs.experiment.train_asbs.ASBSModule`. The JSON output
contains `kl_phi`, `kl_psi`, `kl_gamma1` to `kl_gamma3`, `w2_phi_psi` (W2 in
the tables), `pop_c7ax_L` and `pop_alphaL_L` (shares of all samples that have
L-chirality and lie in C7ax or alpha_L), and `frac_D`.
[`plot_aldp_ramachandran`](../src/tr_asbs/experiment/plot_aldp_ramachandran.py)
plots the Ramachandran density of a checkpoint next to the reference.

## LJ-13

The reference samples are `data/test_split_LJ13-1000.npy` from the
[DEM repository](https://github.com/jarridrb/DEM/tree/main/data)
(Akhound-Sadegh et al., 2024), as in Liu et al. (2025). Both methods use the
settings of the presets `lj13_asbs_fast` and `lj13_ce_fast` (EGNN with
3 layers and 64 hidden units, 200 integration steps, 200 epochs of adjoint
matching and 50 of corrector matching per outer loop, batch size 200, buffers
of 50,000 samples), on one GPU.

```bash
# ASBS, 50 outer loops (12,500 epochs)
uv run python -m tr_asbs.train --method asbs --experiment lj13_asbs_fast \
  seed=0 name=lj13_asbs root=<root>

# TR-SBS with the two modifications of Appendix B.4
uv run python -m tr_asbs.train --method tr-sbs --experiment lj13_ce_fast \
  per_time_anchor_target=true gamma_floor=0.05 max_outer_loops=77 \
  seed=0 name=lj13_tr_sbs root=<root>

# TR-SBS without the modifications
uv run python -m tr_asbs.train --method tr-sbs --experiment lj13_ce_fast \
  max_outer_loops=45 seed=0 name=lj13_tr_sbs_plain root=<root>
```

The preset `lj13_ce_fast` trains until the job is stopped. The paper's TR-SBS
runs were stopped by the time limit of the job, with the modifications at
19,125 epochs and without them at 11,225 epochs; `max_outer_loops=77` and
`max_outer_loops=45` end after 19,250 and 11,250 epochs.

TR-SBS is evaluated at the checkpoint with the lowest mean energy of the
generated samples during training, `loss_neg_avg_energy_best.pt` (the metric
`loss/neg_avg_energy` is the mean energy, despite its name). For ASBS, the
value in the paper was computed from the final checkpoint, `epoch_12500.pt`.
The evaluation reports W2 after optimal relabeling and rigid alignment and W2
between the energies, as mean and standard deviation over three trials of
2,000 samples:

```bash
uv run python -m tr_asbs.experiment.eval_lj_paper_protocol \
  experiment=lj13_ce_fast root=<root>/eval \
  +trainer_module=tr_asbs.experiment.train_gamma_asbs_iw.GammaASBSModule \
  +checkpoint_path=<checkpoint> +n_samples=2000 +n_trials=3 \
  +label=lj13_tr_sbs +out_dir=<root>/eval
```

For ASBS, use `experiment=lj13_asbs_fast` and
`+trainer_module=tr_asbs.experiment.train_asbs.ASBSModule`. Adding
`+ref_floor=true` also reports both metrics between two independent sets of
reference samples.
