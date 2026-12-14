"""CPU smoke test using cached G2 observations, synthetic VLM features and critic."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from vla.dataloader import build_dataloader
from vla.model.framework.base_framework import build_framework
from vla.model.framework.VLM4A.QwenPI_v3 import Qwen_PI_v3
from vla.model.modules.recap.advantage import AdvantageCondition


class TinyVLM(torch.nn.Module):
    model = SimpleNamespace(config=SimpleNamespace(hidden_size=128, num_hidden_layers=2))

    def build_qwenvl_inputs(self, images, instructions, instruction_suffixes=None):
        assert "[STATE]" in instructions[0] and len(images[0]) == 3
        self.suffixes = instruction_suffixes
        return {"attention_mask": torch.ones(len(images), 5, dtype=torch.long)}

    def forward(self, attention_mask, **kwargs):
        return SimpleNamespace(hidden_states=[torch.randn(*attention_mask.shape, 128) for _ in range(2)])


def critic(examples, **kwargs):
    assert "advantage_bootstrap" in examples[0]
    return dict(condition=AdvantageCondition(torch.tensor([False]), torch.tensor([True])),
                advantages=torch.tensor([-0.1]))


def main():
    torch.set_num_threads(2)
    for name, enabled in (("qwenpi_v3", False), ("qwenpi_recap_v3", True)):
        cfg = OmegaConf.load(f"examples/G2/train_files/{name}.yaml")
        cfg.framework.action_model.diffusion_model_cfg.action_dit_hidden_dim = 64
        data = cfg.datasets.vla_data
        item = json.loads(Path(data.manifest).read_text())[0]
        item["instruction"] = "test"
        if enabled:
            item.update(success=True, truncated=False)
        with tempfile.TemporaryDirectory() as tmp:
            data.manifest = str(Path(tmp) / "test.json")
            Path(data.manifest).write_text(json.dumps([item]))
            batch = next(iter(build_dataloader(cfg, "g2")))
        vlm = TinyVLM()
        with patch("vla.model.framework.VLM4A.QwenPI_v3.get_vlm_model", return_value=vlm), \
             patch("vla.model.modules.recap.recap.QwenRecap", return_value=critic):
            model = build_framework(cfg)
            assert isinstance(model, Qwen_PI_v3)
            assert (model.online_advantage is not None) == enabled
        output = model(batch)
        assert torch.isfinite(output["action_loss"])
        output["action_loss"].backward()
        assert model.project_layers[0][1].weight.grad is not None
        if enabled:
            assert vlm.suffixes == ["\nAdvantage: negative"] and "advantage_mean" in output
        else:
            assert vlm.suffixes is None and "advantage_reward" not in batch[0]
        model.eval()
        pred = model.predict_action(examples=batch)["normalized_actions"]
        assert pred.shape == (1, 8, 16)
        if enabled:
            assert vlm.suffixes == ["\nAdvantage: positive"]
            model.predict_action(examples=batch, advantage="unconditional")
            assert vlm.suffixes == [""]
        print(cfg.framework.name, "RECAP", enabled, pred.shape)


if __name__ == "__main__":
    main()
