import gymnasium as gym
import metaworld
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
    device = "cpu",
    tensorboard_log="log"
)
model.learn(total_timesteps=timesteps, log_interval=4)

model.save(model_folder + MT1_name)

#/root/G12-LORA/log/PPO_2