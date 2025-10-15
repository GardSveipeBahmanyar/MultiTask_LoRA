import mlflow
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mlflow.tracking import MlflowClient

# Set up MLflow connection
MLFLOW_URI = "http://158.39.48.155:8885"
mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient()

def get_runs_by_ids(run_ids):
    runs = []
    for run_id in run_ids:
        try:
            run = client.get_run(run_id)
            runs.append(run)
        except Exception as e:
            print(f"Error fetching run {run_id}: {e}")
    return runs

def extract_run_data(run):
    reward_metrics = client.get_metric_history(run.info.run_id, "reward")
    param_metrics = client.get_metric_history(run.info.run_id, "trainable_parameters")
    ## extract if lora or not from tags, lorarank, hyperparams, timesteps trained, etc
    is_lora = run.data.tags.get("lora", "false") == "true"
    lora_rank = int(run.data.tags.get("lora_rank", 0))
    hyperparams = run.data.tags.get("hyperparams", {})
    
    timesteps = [m.step for m in reward_metrics]
    rewards = [m.value for m in reward_metrics]
    
    if param_metrics:
        trainable_params = param_metrics[0].value  # Take the first value since it should be constant
    else:
        trainable_params = 1
    
    return {
        'timesteps': np.array(timesteps),
        'rewards': np.array(rewards),
        'trainable_params': trainable_params,
        'run_name': run.data.tags.get("mlflow.runName", run.info.run_id)
    }

def plot_reward_vs_param_timesteps(run_ids):
    runs = get_runs_by_ids(run_ids)
    
    if not runs:
        print("No valid runs found!")
        return
    
    # Create single figure
    plt.figure(figsize=(12, 8))
    sns.set_style("whitegrid")
    
    for run in runs:
        data = extract_run_data(run)
        x = data['timesteps'] * data['trainable_params']
        y = data['rewards']
        
        label = f"{data['run_name']} ({int(data['trainable_params']):,} params)"
        sns.lineplot(x=x, y=y, label=label)
    
    plt.xlabel('Trainable Parameters × Timesteps')
    plt.ylabel('Reward')
    plt.title('Learning Efficiency')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.savefig('model_comparison.png', bbox_inches='tight', dpi=300)
    plt.close()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Plot learning efficiency comparison from MLflow runs')
    parser.add_argument('--run-ids', nargs='+', help='List of MLflow run IDs to compare')
    
    args = parser.parse_args()
    
    if args.run_ids:
        run_ids = args.run_ids
        print(f"Comparing runs: {run_ids}")
        plot_reward_vs_param_timesteps(run_ids)

