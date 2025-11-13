from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import Schedule

__all__ = ["LoRAActorCriticPolicy"]


class LoRALinear(nn.Module):
    """LoRA adapter around a frozen linear layer."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear expects an nn.Linear base layer.")
        if rank <= 0:
            raise ValueError("LoRA rank must be positive.")

        rank = min(rank, base_layer.in_features, base_layer.out_features)
        if rank == 0:
            raise ValueError("LoRA rank became zero after clamping.")

        self.base = base_layer
        for param in self.base.parameters():
            param.requires_grad = False

        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_down = nn.Linear(base_layer.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, base_layer.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        base_out = self.base(x)
        lora_out = self.lora_up(self.lora_down(self.dropout(x)))
        return base_out + self.scaling * lora_out

    def set_lora_trainable(self, enabled: bool) -> None:
        self.lora_down.weight.requires_grad = enabled
        self.lora_up.weight.requires_grad = enabled


class LoRAActorCriticPolicy(ActorCriticPolicy):
    """Actor-critic policy using LoRA adapters on top of a frozen pretrained model."""

    def __init__(
        self,
        observation_space,
        action_space,
        lr_schedule: Schedule,
        *args,
        **kwargs,
    ) -> None:
        pretrained_model = kwargs.pop("pretrained_model", None)
        if not isinstance(pretrained_model, PPO):
            raise ValueError(
                "`pretrained_model` (a PPO instance) is required for LoRA fine-tuning."
            )

        lora_rank = int(kwargs.pop("lora_rank", 4))
        lora_alpha = float(kwargs.pop("lora_alpha", lora_rank))
        lora_dropout = float(kwargs.pop("lora_dropout", 0.0))

        for key, value in (
            getattr(pretrained_model, "policy_kwargs", None) or {}
        ).items():
            kwargs.setdefault(key, value)

        self._lr_schedule = lr_schedule

        super().__init__(observation_space, action_space, lr_schedule, *args, **kwargs)

        self._lora_layers: List[LoRALinear] = []

        self._load_pretrained(pretrained_model)
        self._install_lora(rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
        self._freeze_base_weights()
        self._rebuild_optimizer()
        self._cleanup_pretrained_model(pretrained_model)

    def _load_pretrained(self, source: PPO) -> None:
        state_dict = {
            key: tensor.to(self.device) if torch.is_tensor(tensor) else tensor
            for key, tensor in source.policy.state_dict().items()
        }
        self.load_state_dict(state_dict, strict=False)

    def _install_lora(self, rank: int, alpha: float, dropout: float) -> None:
        def wrap(module: nn.Module) -> None:
            for name, child in list(module.named_children()):
                if isinstance(child, nn.Linear):
                    adapter = LoRALinear(child, rank, alpha, dropout)
                    module._modules[name] = adapter
                    self._lora_layers.append(adapter)
                else:
                    wrap(child)

        if getattr(self.mlp_extractor, "shared_net", None) is not None:
            wrap(self.mlp_extractor.shared_net)
        if hasattr(self.mlp_extractor, "policy_net"):
            wrap(self.mlp_extractor.policy_net)
        if hasattr(self.mlp_extractor, "value_net"):
            wrap(self.mlp_extractor.value_net)

        wrap(self.action_net)
        wrap(self.value_net)

        self.to(self.device)

    def _freeze_base_weights(self) -> None:
        for param in self.parameters():
            param.requires_grad = False

        for layer in self._lora_layers:
            layer.set_lora_trainable(True)

        if hasattr(self, "log_std") and isinstance(self.log_std, torch.nn.Parameter):
            self.log_std.requires_grad = True

    def _rebuild_optimizer(self) -> None:
        lr = float(self._lr_schedule(1.0))
        params = [p for p in self.parameters() if p.requires_grad]
        self.optimizer = self.optimizer_class(params, lr=lr, **self.optimizer_kwargs)

    def _cleanup_pretrained_model(self, model: PPO) -> None:
        # Drop heavy references and ensure policy is not pinned to CUDA
        for attr in ("env", "_vec_normalize_env", "rollout_buffer", "replay_buffer"):
            if hasattr(model, attr):
                setattr(model, attr, None)

        pol = getattr(model, "policy", None)
        if pol is not None:
            try:  # move to CPU if it was on CUDA to release GPU memory pressure
                pol.to("cpu")  # type: ignore[attr-defined]
            except Exception:
                pass
            # Break reference to allow GC to reclaim memory
            model.policy = None
