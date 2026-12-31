"""Loading trained samplers for evaluation."""

import torch


def load_sampler_weights(trainer, checkpoint_path) -> dict:
    """Load the controller and corrector weights of a training checkpoint, or the
    SDE weights of a best-metric checkpoint, into ``trainer``; return the checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "fbsde" in ckpt:
        trainer.sde.load_state_dict(ckpt["fbsde"])
    else:
        trainer.controller.load_state_dict(ckpt["controller"])
        trainer.corrector.load_state_dict(ckpt["corrector"])
    print(f"loaded {checkpoint_path} (epoch {ckpt.get('current_epoch')})", flush=True)
    return ckpt
