"""Exercise both profiles on real observations with temporary synthetic outcomes."""
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from vla.model.modules.recap.advantage import AdvantageModule
from omegaconf import OmegaConf

from vla.dataloader import build_dataloader


def main():
    cfg = OmegaConf.load("examples/G2/train_files/recap.yaml")
    data = cfg.datasets.vla_data
    item = json.loads(Path(data.manifest).read_text())[0]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.json"
        data.manifest = str(path)
        for success in (True, False):
            item.update(instruction="test only", success=success, truncated=False, interventions=[[0, 1]])
            path.write_text(json.dumps([item]))
            value = build_dataloader(cfg, "g2", profile="value").dataset
            policy = build_dataloader(cfg, "g2").dataset
            n = len(value)
            assert n > 50 and value[0]["is_intervention"]
            assert (value[n-1]["return"] == 0) == success
            assert policy[0]["action"].shape == (8, 16)
            assert len(policy[0]["image"]) == 3
            np.testing.assert_equal(policy[0]["advantage_bootstrap"]["state"], value[50]["state"])
            assert policy[n-1]["advantage_bootstrap"] is None
            np.testing.assert_equal(policy[n-1]["action"][0], policy[n-1]["action"][-1])
            ep = value.value_targets.episodes[0]
            estimator = AdvantageModule(n_steps=50, positive_fraction=0.4).eval()
            values = torch.linspace(-0.25, 0, n)
            scores = estimator(ep.rewards[None], values[None])[0]
            torch.testing.assert_close(scores[0], policy[0]["advantage_reward"] + values[50] - values[0])
            ids = torch.zeros(n, dtype=torch.long)
            estimator.fit_thresholds(scores, ids)
            labels = estimator.make_condition(scores, ids, intervention_mask=ep.interventions)
            assert labels.indicator[0] and labels.conditioning_mask.all()
            print(n, success, value[0]["return"], policy[0]["advantage_reward"])


if __name__ == "__main__":
    main()
