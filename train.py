import gymnasium as gym
import metaworld  # noqa: F401
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
import os

import argparse
from datetime import datetime

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch

torch.set_num_threads(1)

seed = 42
model_folder = "models/"
parser = argparse.ArgumentParser()
parser.add_argument("--mt1_name", type=str, default="lever-pull-v3") #Default task dersom den ikke får en inn som argument
parser.add_argument("--timesteps", type=float, default=1e2) #Default verdi for timesteps dersom den ikke får noen som argument
args = parser.parse_args()
MT1_name = args.mt1_name #Tar inn task som argument
timesteps = int(args.timesteps) #Tar inn timesteps som argument


def make_single():
    return gym.make("Meta-World/MT1", env_name=MT1_name, seed=seed)


if __name__ == "__main__":
    venv = make_vec_env(make_single, n_envs=1, vec_env_cls=SubprocVecEnv)

    model = PPO(  #bruker stable baselines sin ppo rl learning metode
        "MlpPolicy",
        venv,
        verbose=1,
        device="cpu", #spesifiserer bruk av cpu for å kjøre simuleringen
        tensorboard_logs = "log" #lager en tensorboard fil i en laget folder log
    )

    try:
        model.learn(total_timesteps=timesteps, log_interval=1) #timesteps er satt til 1e2, men kan sendes som argument
    except KeyboardInterrupt: #Dersom simuleringen blir avbrutt manuelt
        ts = datetime.now().strftime("%Y%m%d-%H%M%S") #timestamp
        interrupt_path = os.path.join(model_folder, f"{MT1_name}_interrupt_{ts}") #lagrer modellen, men gjør det tydelig at simuleringen ble interrupted
        os.makedirs(model_folder, exist_ok=True)
        model.save(interrupt_path)
        print(f"\nInterrupted by user. Model saved to: {interrupt_path}") #utskrift
    else: #Dersom simuleringen får fullføre
        final_path = os.path.join(model_folder, MT1_name) #beskriver path til modellen dersom simuleringen ble fullført
        os.makedirs(model_folder, exist_ok=True) #lager directory, eller suppresser feilmeldingen dersom det eksisterer, og lager en folder
        model.save(final_path) #lagrer modellen som ble trent i simuleringen i folderen du nettopp lagde
        print(f"Training complete. Model saved to: {final_path}") #utskrift

