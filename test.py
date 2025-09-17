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
parser.add_argument("--run_id", type=str, default="")
parser.add_argument("--use_best", type=str, default="y")
args = parser.parse_args()
mt1_name = args.mt1_name
model_name = args.model_name if args.model_name != "" else mt1_name
run_id = args.run_id if args.run_id != "" else None
use_best = args.use_best.lower() == "y"

if run_id:
    model, mt1_name = load_model(run_id, use_best)
else:
    model = PPO.load(model_folder + model_name)


env = gym.make(
    "Meta-World/MT1",
    env_name=mt1_name,
    seed=seed,
    render_mode="human", #grafikk for å observere
)  # single environment

obs, info = env.reset()  # reset the environment

while True:
    for _ in range(150):
        a, _ = model.predict(obs)
        obs, reward, terminated, truncated, info = env.step(a)
        env.render()
    obs, info = env.reset()
