import gymnasium as gym
import metaworld  # noqa: F401
from stable_baselines3 import PPO

seed = 42
model_folder = "models/"
MT1_name = "lever-pull-v3"
env = gym.make(
    "Meta-World/MT1",
    env_name=MT1_name,
    seed=seed,
    # render_mode="human",
)  # single environment
timesteps = int(1e2)
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
)
model.learn(total_timesteps=timesteps, log_interval=4)

model.save(model_folder + MT1_name)
