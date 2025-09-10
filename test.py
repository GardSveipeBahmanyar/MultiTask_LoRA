import argparse
import gymnasium as gym
import metaworld  # noqa: F401
from stable_baselines3 import PPO

from mlflow_setup import load_model

seed = 42
model_folder = "models/"
parser = argparse.ArgumentParser()
parser.add_argument("--mt1_name", type=str, default="lever-pull-v3")
parser.add_argument("--model_name", type=str, default="")
parser.add_argument("--model_url", type=str, default="")
args = parser.parse_args()
MT1_name = args.mt1_name
model_name = args.model_name if args.model_name != "" else MT1_name
model_url = args.model_url if args.model_url != "" else None


env = gym.make(
    "Meta-World/MT1",
    env_name=MT1_name,
    seed=seed,
    render_mode="human",
)  # single environment

if model_url:
    model = load_model(model_url)
else:
    model = PPO.load(model_folder + model_name)

obs, info = env.reset()  # reset the environment

while True:
    a, _ = model.predict(obs)
    obs, reward, terminated, truncated, info = env.step(a)
    env.render()
    if terminated or truncated:
        obs, info = env.reset()
