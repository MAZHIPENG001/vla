"""Decode each raw G2 clip once, preserving aligned_joints row order."""
import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from omegaconf import OmegaConf


def decode(folder, name, times, output):
    base = folder / "camera" / name / name
    stamps = np.loadtxt(base.with_suffix(".txt"), dtype=np.int64, usecols=0, ndmin=1)
    if np.any(np.diff(stamps) <= 0) or np.any(np.diff(times) < 0):
        raise ValueError(f"unordered timestamps: {base}")
    indices = np.searchsorted(stamps, times)
    if np.any(indices >= len(stamps)) or not np.array_equal(stamps[indices], times):
        raise ValueError(f"unmatched camera timestamps: {base}")
    video = cv2.VideoCapture(str(base.with_suffix(".h265")))
    try:
        current = -1
        for row, target in enumerate(indices):
            while current < target:
                ok, frame = video.read()
                if not ok:
                    raise ValueError(f"cannot decode {base} frame {current + 1}")
                current += 1
            output[row] = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    finally:
        video.release()


def prepare(cfg, item):
    folder = Path(cfg.data_root_dir) / item["path"]
    dest = Path(cfg.cache_dir) / folder.name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "views.json").unlink(missing_ok=True)
    with h5py.File(folder / "record/aligned_joints.h5") as f:
        rows = [f[str(i)] for i in range(len(f))]
        for kind in ("state", "action"):
            data = np.stack([np.concatenate([row[f"{kind}/{part}/position"][:]
                            for part in ("joint", "left_effector", "right_effector")]) for row in rows])
            if data.shape != (len(rows), 16) or not np.isfinite(data).all():
                raise ValueError(f"invalid {kind} in {folder}")
            np.save(dest / kind, data.astype(np.float32))
        temp = dest / "rgb.tmp.npy"
        rgb = np.lib.format.open_memmap(temp, mode="w+", dtype=np.uint8,
                                        shape=(len(rows), len(cfg.cameras), 224, 224, 3))
        for view, name in enumerate(cfg.cameras):
            times = np.array([int(row[f"timestamp/camera/{name}"][0]) for row in rows])
            decode(folder, name, times, rgb[:, view])
        rgb.flush()
        temp.replace(dest / "rgb.npy")
        (dest / "views.json").write_text(json.dumps(list(cfg.cameras)))
        print(folder.name, rgb.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    cfg = OmegaConf.load(parser.parse_args().config).datasets.vla_data
    for item in json.loads(Path(cfg.manifest).read_text()):
        prepare(cfg, item)
