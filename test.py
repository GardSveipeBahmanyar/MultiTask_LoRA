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
    render_mode="human",
)  # single environment

model = PPO.load(model_folder + MT1_name)

obs, info = env.reset()  # reset the environment

while True:
    a, _ = model.predict(obs)
    obs, reward, terminated, truncated, info = env.step(a)
    env.render()
    if terminated or truncated:
        break
