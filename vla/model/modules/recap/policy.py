"""Optional RECAP conditioning for OFT and both layer-wise PI policies."""

import torch
from omegaconf import OmegaConf

from .advantage import AdvantageCondition


# Saved task configs may predate the explicit opt-in on the base frameworks.
LEGACY_NAMES = {"QwenOFTRecap", "QwenPI_Recap", "QwenPIRecap_v3"}


def recap_enabled(framework):
    enabled = framework.get("advantage_conditioning", {}).get("enabled", framework.get("name") in LEGACY_NAMES)
    if not isinstance(enabled, bool):
        raise ValueError("advantage_conditioning.enabled must be bool")
    return enabled


def merge_policy_config(defaults, config):
    """Resolve the switch and validate conditioning before loading any weights."""
    from vla.model.framework.share_tools import _to_omegaconf, merge_framework_config

    if not hasattr(config, "_cfg") and not OmegaConf.is_config(config):
        config = _to_omegaconf(config)
    config = merge_framework_config(defaults, config)
    framework = getattr(config, "_cfg", config).framework
    framework.advantage_conditioning = OmegaConf.merge({
        "enabled": recap_enabled(framework),
        "freeze_critic": True,
        "dropout_probability": 0.3,
        "inference_condition": "positive",
    }, framework.get("advantage_conditioning", {}))
    cfg = framework.advantage_conditioning
    if not isinstance(cfg.freeze_critic, bool):
        raise ValueError("advantage_conditioning.freeze_critic must be bool")
    for obsolete in ("source", "sft_positive"):
        if obsolete in cfg:
            raise ValueError(f"remove advantage_conditioning.{obsolete}; enabled advantage conditioning is online only")
    if "value_loss_weight" in cfg:
        raise ValueError("remove advantage_conditioning.value_loss_weight; train the critic separately with train_recap_value")
    if cfg.enabled and not cfg.freeze_critic:
        raise ValueError("advantage conditioning requires freeze_critic=true; train the critic separately with train_recap_value")
    if not 0 <= cfg.dropout_probability <= 1:
        raise ValueError("advantage_conditioning.dropout_probability must lie in [0, 1]")
    if cfg.inference_condition not in ("positive", "negative", "unconditional"):
        raise ValueError("inference_condition must be positive, negative or unconditional")
    return config


class RecapPolicyMixin:
    """Keep policy modules and state_dict keys unchanged when enabling RECAP."""

    def _init_recap(self):
        cfg = self.config.framework.advantage_conditioning
        self.online_advantage = None
        if cfg.enabled:
            from vla.model.modules.recap.recap import QwenRecap
            self.online_advantage = QwenRecap(self.config, online=True)

    def forward(self, examples=None, **kwargs):
        if self.online_advantage is None:
            return self._forward_policy(examples, **kwargs)
        if kwargs.get("advantage_condition") is not None or kwargs.get("advantage") is not None:
            raise ValueError("VLA training computes its own advantage condition online")
        online = self.online_advantage(examples, online=True, generator=kwargs.get("generator"))
        kwargs["advantage_condition"] = online["condition"]
        output = self._forward_policy(examples, **kwargs)
        output["loss"] = output["action_loss"]
        output["advantage_mean"] = online["advantages"].mean()
        return output

    def _condition_texts(self, examples, *, inference, advantage_condition=None, advantage=None):
        """Use RECAP's online binary labels for training and a fixed label at inference."""
        cfg = self.config.framework.advantage_conditioning
        if inference:
            if advantage_condition is not None:
                raise ValueError("inference uses advantage='positive', 'negative' or 'unconditional'")
            selected = cfg.inference_condition if advantage is None else advantage
            if selected not in ("positive", "negative", "unconditional"):
                raise ValueError("advantage must be positive, negative or unconditional")
            text = "" if selected == "unconditional" else f"Advantage: {selected}"
            return [text] * len(examples)
        if advantage is not None:
            raise ValueError("training requires an internally computed online condition")
        if not isinstance(advantage_condition, AdvantageCondition):
            raise ValueError("training requires an internally computed online AdvantageCondition")
        for tensor in (advantage_condition.indicator, advantage_condition.conditioning_mask):
            if tensor.dtype != torch.bool or tensor.shape != (len(examples),):
                raise ValueError("condition indicator and mask must be bool tensors of shape [batch]")
        # QwenRecap applies task thresholds, intervention overrides and dropout once.
        return advantage_condition.to_text()

    def _build_action_inputs(
        self, images, instructions, examples, *, inference,
        advantage_condition=None, advantage=None, action_suffix="", **kwargs,
    ):
        if not self.config.framework.advantage_conditioning.enabled:
            if action_suffix:
                instructions = [text + action_suffix for text in instructions]
            return self.qwen_vl_interface.build_qwenvl_inputs(images=images, instructions=instructions)
        conditions = self._condition_texts(
            examples, inference=inference, advantage_condition=advantage_condition, advantage=advantage,
        )
        suffixes = []
        for example, condition in zip(examples, conditions):
            subtask = example.get("subtask", "")
            if not isinstance(subtask, str):
                raise ValueError("subtask must be text")
            suffix = f"\nSubtask: {subtask}" if subtask else ""
            if condition:
                suffix += f"\n{condition}"
            suffixes.append(suffix + action_suffix)
        # Append after the complete task/CoT template so it reaches every VLM layer.
        return self.qwen_vl_interface.build_qwenvl_inputs(
            images=images, instructions=instructions, instruction_suffixes=suffixes,
        )
