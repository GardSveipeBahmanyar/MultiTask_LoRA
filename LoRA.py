from __future__ import annotations

import os
import warnings
import math
from typing import List, Optional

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
        if rank <= 0:
            raise ValueError("LoRA rank must be positive.")

        self.rank = min(rank, base_layer.in_features, base_layer.out_features)
        if self.rank == 0:
            raise ValueError("LoRA rank became zero after clamping; check layer dims.")

        self.scaling = alpha / self.rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.base = nn.Linear(
            base_layer.in_features,
            base_layer.out_features,
            bias=base_layer.bias is not None,
        )
        self.base.weight.data.copy_(base_layer.weight.data)
        if self.base.bias is not None and base_layer.bias is not None:
            self.base.bias.data.copy_(base_layer.bias.data)
        for param in self.base.parameters():
            param.requires_grad = False

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.base.to(device=device, dtype=dtype)
        self.lora_down = nn.Linear(base_layer.in_features, self.rank, bias=False)
        self.lora_up = nn.Linear(self.rank, base_layer.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        self.lora_down.to(device=device, dtype=dtype)
        self.lora_up.to(device=device, dtype=dtype)
        self.register_buffer("_alpha", torch.tensor(self.scaling, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        base_out = self.base(x)
        lora_out = self.lora_up(self.lora_down(self.dropout(x)))
        return base_out + self._alpha * lora_out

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
        pretrained_path = kwargs.pop("pretrained_path", None)
        pretrained_model = kwargs.pop("pretrained_model", None)
        lora_rank = int(kwargs.pop("lora_rank", 8))
        lora_alpha = float(kwargs.pop("lora_alpha", 16.0))
        lora_dropout = float(kwargs.pop("lora_dropout", 0.0))

        self._lr_schedule = lr_schedule

        if pretrained_model is None and pretrained_path is None:
            raise ValueError(
                "LoRAActorCriticPolicy requires `pretrained_model` or `pretrained_path` in `policy_kwargs`."
            )
        if pretrained_model is not None and not isinstance(pretrained_model, PPO):
            raise TypeError(
                "`pretrained_model` must be a stable_baselines3.PPO instance."
            )
        if pretrained_path is not None and not os.path.exists(pretrained_path):
            raise FileNotFoundError(
                f"Pretrained model not found at '{pretrained_path}'."
            )

        if pretrained_model is None and pretrained_path is not None:
            pretrained_model = PPO.load(pretrained_path)

        assert pretrained_model is not None
        pretrained_policy_kwargs = getattr(pretrained_model, "policy_kwargs", {}) or {}
        for key, value in pretrained_policy_kwargs.items():
            kwargs.setdefault(key, value)

        super().__init__(observation_space, action_space, lr_schedule, *args, **kwargs)

        self._pretrained_reference = pretrained_model
        self._lora_layers: List[LoRALinear] = []
        self._load_pretrained_weights(pretrained_model)
        self._apply_lora_adapters(lora_rank, lora_alpha, lora_dropout)
        self._freeze_except_lora()
        self._reset_optimizer()
        self._sanitize_policy_kwargs()

    def _load_pretrained_weights(self, model_obj: PPO) -> None:
        policy_state = {
            key: (tensor.to(self.device) if torch.is_tensor(tensor) else tensor)
            for key, tensor in model_obj.policy.state_dict().items()
        }
        missing, unexpected = self.load_state_dict(policy_state, strict=False)
        if missing or unexpected:
            warnings.warn(
                f"LoRA policy state_dict mismatch. Missing: {missing}, Unexpected: {unexpected}",
                RuntimeWarning,
            )

    def _sanitize_policy_kwargs(self) -> None:
        pretrained_model = getattr(self, "_pretrained_reference", None)
        if pretrained_model is None:
            return
        for attr in ("env", "_vec_normalize_env", "rollout_buffer", "replay_buffer"):
            if hasattr(pretrained_model, attr):
                setattr(pretrained_model, attr, None)
        if hasattr(pretrained_model, "policy") and pretrained_model.policy is self:
            # Avoid circular reference back to this policy
            pretrained_model.policy = None

        # Ensure policy kwargs no longer hold the heavy object
        try:
            algo_policy_kwargs = getattr(self, "policy_kwargs")
        except AttributeError:
            algo_policy_kwargs = None
        if algo_policy_kwargs and isinstance(algo_policy_kwargs, dict):
            algo_policy_kwargs.pop("pretrained_model", None)

        # Remove the temporary reference to avoid keeping the object alive
        self._pretrained_reference = None

    def _reset_optimizer(self) -> None:
        lr = float(self._lr_schedule(1.0)) if hasattr(self, "_lr_schedule") else self.optimizer.defaults.get("lr", 3e-4)
        trainable_params = [param for param in self.parameters() if param.requires_grad]
        if not trainable_params:
            trainable_params = list(self.parameters())
        self.optimizer = self.optimizer_class(
            trainable_params,
            lr=lr,
            **self.optimizer_kwargs,
        )

    def _apply_lora_adapters(self, rank: int, alpha: float, dropout: float) -> None:
        def convert(module: nn.Module) -> None:
            for name, child in list(module.named_children()):
                if isinstance(child, nn.Linear):
                    lora_layer = LoRALinear(child, rank, alpha, dropout)
                    module._modules[name] = lora_layer
                    self._lora_layers.append(lora_layer)
                else:
                    convert(child)

        if (
            hasattr(self.mlp_extractor, "shared_net")
            and self.mlp_extractor.shared_net is not None
        ):
            convert(self.mlp_extractor.shared_net)
        if hasattr(self.mlp_extractor, "policy_net"):
            convert(self.mlp_extractor.policy_net)
        if hasattr(self.mlp_extractor, "value_net"):
            convert(self.mlp_extractor.value_net)

        if isinstance(self.action_net, nn.Linear):
            action_lora = LoRALinear(self.action_net, rank, alpha, dropout)
            self.action_net = action_lora
            self._lora_layers.append(action_lora)
        else:
            convert(self.action_net)

        if isinstance(self.value_net, nn.Linear):
            value_lora = LoRALinear(self.value_net, rank, alpha, dropout)
            self.value_net = value_lora
            self._lora_layers.append(value_lora)
        else:
            convert(self.value_net)

        self.to(self.device)

    def _freeze_except_lora(self) -> None:
        for param in self.parameters():
            param.requires_grad = False

        for layer in self._lora_layers:
            layer.set_lora_trainable(True)

        if hasattr(self, "log_std") and isinstance(self.log_std, torch.nn.Parameter):
            self.log_std.requires_grad = True
