import gymnasium as gym
import metaworld

from stable_baselines3 import PPO

from LoRA import LoRAActorCriticPolicy

env = gym.make(
    "Meta-World/MT1",
    env_name="pick-place-v3",
)

model = PPO(
    "MlpPolicy",
    env,
    *hyperparams,  # The difficult part
)
model.learn(total_timesteps=25000)

model.save("baseline")

baseline_model = PPO.load("baseline")

lora_model = PPO(
    LoRAActorCriticPolicy,  # <- We made this
    env,
    policy_kwargs={
        "pretrained_model": baseline_model,
        "lora_rank": 1,
    },
    *hyperparams,  # The difficult part
)
