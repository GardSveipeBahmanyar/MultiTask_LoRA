from stable_baselines3.common.policies import ActorCriticPolicy
import torch.nn as nn
import torch as th
from gymnasium import spaces
from typing import Any, Optional, TypeVar, Union
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    CombinedExtractor,
    FlattenExtractor,
    MlpExtractor,
    NatureCNN,
    create_mlp,
)
from stable_baselines3.common.type_aliases import PyTorchObs, Schedule

class FineTunedACPolicy(ActorCriticPolicy):
    def __init__(
        self,
        base_policy: type(ActorCriticPolicy),
    ):
        super().__init__(
            observation_space=base_policy.observation_space,
            action_space=base_policy.action_space,
            lr_schedule=base_policy.lr_schedule,
            net_arch=base_policy.net_arch,
            activation_fn=base_policy.activation_fn,
            ortho_init=base_policy.ortho_init,
            use_sde=base_policy.use_sde,
            log_std_init=base_policy.log_std_init,
            full_std=base_policy.full_std,
            use_expln=base_policy.use_expln,
            squash_output=base_policy.squash_output,
            features_extractor_class=base_policy.features_extractor_class,
            features_extractor_kwargs=base_policy.features_extractor_kwargs,
            share_features_extractor=base_policy.share_features_extractor,
            normalize_images=base_policy.normalize_images,
            optimizer_class=base_policy.optimizer_class,
            optimizer_kwargs=base_policy.optimizer_kwargs,
        )
