"""Replay one cached observation. No commands are sent to hardware."""
import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from vla.dataloader.g2 import G2Dataset
from vla.model.framework.base_framework import build_framework


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    opts = OmegaConf.load(parser.parse_args().config)
    cfg = OmegaConf.load(opts.config)
    data = G2Dataset(cfg.datasets.vla_data)
    if not (0 <= opts.episode < len(data.items) and 0 <= opts.frame < data.trajectory_lengths[opts.episode]):
        raise IndexError("invalid G2 episode or frame")
    sample = data.observation(opts.episode, opts.frame)
    model = build_framework(cfg)
    model.load_state_dict(torch.load(opts.checkpoint, map_location="cpu", weights_only=True))
    model.to(opts.device).eval()
    pred = model.predict_action(examples=[sample], advantage=opts.advantage)
    actions = pred["normalized_actions"][0] * data.scale
    if actions.shape != (data.cfg.horizon, 16) or not np.isfinite(actions).all():
        raise ValueError("invalid G2 action prediction")
    Path(opts.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(opts.output, actions)
    print(opts.output, actions.shape, actions[0])


if __name__ == "__main__":
    main()
