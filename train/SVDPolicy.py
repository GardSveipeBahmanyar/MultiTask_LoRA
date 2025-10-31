from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import Schedule

from .mlflow_setup import load_model as mlflow_load_model

__all__ = ["SVDCompressedActorCriticPolicy"]


def _svd_truncate_weight(W: torch.Tensor, rank: int) -> torch.Tensor:
    """Return a low-rank approximation of weight matrix W with given rank.

    W is shaped (out_features, in_features) for nn.Linear. We compute
    U @ diag(S) @ Vh = SVD(W) and keep the first `rank` components.
    """
    if W.ndim != 2:
        return W
    rmax = min(W.shape)
    if rank <= 0 or rmax == 0:
        return W
    r = min(rank, rmax)
    # Compute SVD on the same device/dtype
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    U_r = U[:, :r]
    S_r = S[:r]
    Vh_r = Vh[:r, :]
    return (U_r * S_r.unsqueeze(0)) @ Vh_r


class SVDCompressedActorCriticPolicy(ActorCriticPolicy):
    """Actor-critic policy that loads a pretrained policy and compresses
    every dense (Linear) layer by replacing its weight with a rank-r SVD
    approximation.

    Usage patterns:
    - Provide `mlflow_run_id` (and optional `use_best`) to fetch a PPO model
      from MLflow artifacts, and copy its weights.
    - Or provide `pretrained_model` as a PPO instance directly.

    After loading, all nn.Linear weights in policy/value nets (and action/value
    heads) are replaced in-place with their truncated SVD approximation.
    """

    def __init__(
        self,
        observation_space,
        action_space,
        lr_schedule: Schedule,
        *args,
        **kwargs,
    ) -> None:
        mlflow_run_id: Optional[str] = kwargs.pop("mlflow_run_id", None)
        use_best: bool = bool(kwargs.pop("use_best", True))
        pretrained_model: Optional[PPO] = kwargs.pop("pretrained_model", None)
        rank: int = int(kwargs.pop("svd_rank", 8))

        # Load from MLflow if requested
        if pretrained_model is None and mlflow_run_id is not None:
            # Note: We load without binding an env here; only copying weights/state_dict
            pretrained_model, _ = mlflow_load_model(mlflow_run_id, use_best=use_best, env=None)

        if not isinstance(pretrained_model, PPO):
            raise ValueError(
                "Either provide 'mlflow_run_id' to fetch a PPO model from MLflow or 'pretrained_model' as a PPO instance."
            )

        # Ensure architecture parity: propagate policy_kwargs from pretrained PPO
        for key, value in (getattr(pretrained_model, "policy_kwargs", None) or {}).items():
            kwargs.setdefault(key, value)

        self._lr_schedule = lr_schedule
        super().__init__(observation_space, action_space, lr_schedule, *args, **kwargs)

        # Load weights from pretrained policy
        self._load_pretrained(pretrained_model)

        # Apply SVD compression to all linear layers
        self._apply_svd_compression(rank)

        # Rebuild optimizer so it tracks current parameters
        self._rebuild_optimizer()

    def _load_pretrained(self, source: PPO) -> None:
        state_dict = {
            key: tensor.to(self.device) if torch.is_tensor(tensor) else tensor
            for key, tensor in source.policy.state_dict().items()
        }
        self.load_state_dict(state_dict, strict=False)

    def _apply_svd_compression(self, rank: int) -> None:
        def compress(module: nn.Module) -> None:
            for name, child in module.named_children():
                if isinstance(child, nn.Linear):
                    # Replace weight with low-rank approximation
                    with torch.no_grad():
                        W = child.weight.data
                        W_approx = _svd_truncate_weight(W, rank)
                        child.weight.data.copy_(W_approx)
                    # Bias remains unchanged
                else:
                    compress(child)

        # Compress across shared/policy/value nets and heads
        if getattr(self.mlp_extractor, "shared_net", None) is not None and isinstance(self.mlp_extractor.shared_net, nn.Module):
            compress(self.mlp_extractor.shared_net)
        if hasattr(self.mlp_extractor, "policy_net"):
            compress(self.mlp_extractor.policy_net)
        if hasattr(self.mlp_extractor, "value_net"):
            compress(self.mlp_extractor.value_net)
        compress(self.action_net)
        compress(self.value_net)

        self.to(self.device)

    def _rebuild_optimizer(self) -> None:
        # Keep the same optimizer class/kwargs as base policy
        lr = float(self._lr_schedule(1.0))
        params = [p for p in self.parameters() if p.requires_grad]
        # Create optimizer; allow keyword lr and ignore type checker arg mismatch
        self.optimizer = self.optimizer_class(params, lr=lr, **self.optimizer_kwargs)  # type: ignore[call-arg]

