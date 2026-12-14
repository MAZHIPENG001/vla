"""Aligned G2 clips for value regression, online RECAP and replay inference."""
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from .recap_targets import RecapEpisodes, index, online_advantage_target


def collate_fn(samples):
    return samples


class G2Dataset(Dataset):
    dataset_name = "g2"
    sampling_mode = "sequential"
    modality_keys = {}  # observations are always a single current row

    def __init__(self, data_cfg, **kwargs):
        self.cfg = data_cfg
        self.dataset_path = Path(data_cfg.cache_dir)
        self.scale = np.array([data_cfg.joint_scale] * 14 + [data_cfg.effector_scale] * 2, np.float32)
        if not np.all(np.isfinite(self.scale) & (self.scale > 0)) or data_cfg.horizon < 1:
            raise ValueError("invalid G2 scales or horizon")
        self.items = json.loads(Path(data_cfg.manifest).read_text())
        self.trajectory_ids = range(len(self.items))
        self.trajectory_lengths = []
        self.clips = []
        seen = set()
        for item in self.items:
            path = self.dataset_path / Path(item["path"]).name
            if path in seen or not item["instruction"].strip():
                raise ValueError(f"duplicate clip or missing instruction: {path}")
            seen.add(path)
            if json.loads((path / "views.json").read_text()) != list(data_cfg.cameras):
                raise ValueError("camera order changed, rerun prepare")
            rgb, state, action = [np.load(path / f"{name}.npy", mmap_mode="r")
                                  for name in ("rgb", "state", "action")]
            n = len(rgb)
            if state.shape != action.shape or state.shape != (n, 16):
                raise ValueError(f"inconsistent cache: {path}")
            self.clips.append((rgb, state, action))
            self.trajectory_lengths.append(n)
        self.offsets = np.cumsum([0] + self.trajectory_lengths).tolist()
        if data_cfg.get("return_value_targets"):
            self.value_targets = RecapEpisodes([self], data_cfg.value_target_config)

    def get_trajectory_data(self, trajectory_id):
        item = self.items[trajectory_id]
        n = self.trajectory_lengths[trajectory_id]
        intervention = np.zeros(n, dtype=bool)
        for start, stop in item.get("interventions", []):
            if not index(start, "start") < index(stop, "stop") <= n:
                raise ValueError("invalid intervention interval")
            intervention[start:stop] = True
        return pd.DataFrame(dict(frame_index=np.arange(n), task_index=item["task_index"],
                                 success=item["success"], truncated=item["truncated"],
                                 intervention=intervention))

    def __len__(self):
        return self.offsets[-1]

    def observation(self, i, t):
        rgb, state, _ = self.clips[i]
        return dict(image=[Image.fromarray(view) for view in rgb[t]],
                    state=state[t:t+1] / self.scale, lang=self.items[i]["instruction"])

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        i = bisect_right(self.offsets, idx) - 1
        t = idx - self.offsets[i]
        n = self.trajectory_lengths[i]
        sample = self.observation(i, t)
        rows = np.minimum(t + np.arange(self.cfg.horizon), n - 1)
        sample.update(action=self.clips[i][2][rows] / self.scale, dataset_name=self.dataset_name,
                      episode_index=i, episode_length=n, frame_index=t)
        if self.cfg.get("return_value_targets"):
            ep = self.value_targets.episodes[i]
            sample.update({"reward": float(ep.rewards[t]), "return": float(ep.returns[t]),
                           "task_key": ep.task_key, "is_intervention": bool(ep.interventions[t])})
            if self.cfg.get("return_online_advantage"):
                reward, future = online_advantage_target(ep, t, **self.cfg.online_advantage_config)
                sample.update(advantage_reward=reward,
                              advantage_bootstrap=None if future is None else self.observation(i, future))
        return sample
