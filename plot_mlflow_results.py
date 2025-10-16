import mlflow
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mlflow.tracking import MlflowClient

MLFLOW_URI = "http://158.39.200.135:8885"

mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient()

def print_run_info(run):
    print(f"\nRun ID: {run.info.run_id}")
    print(f"Run Name: {run.data.tags.get('mlflow.runName', 'No name')}")
    
    print("\nParameters:")
    for key, value in run.data.params.items():
        print(f"  {key}: {value}")
    
    print("\nMetrics:")
    metrics = client.get_metric_history(run.info.run_id, "reward")
    if metrics:
        print(f"  reward: {len(metrics)} data points")
    
    print("\nTags:")
    for key, value in run.data.tags.items():
        print(f"  {key}: {value}")

def get_runs_by_ids(run_ids):
    runs = []
    print(f"Attempting to fetch runs: {run_ids}")
    for run_id in run_ids:
        try:
            print(f"Fetching run {run_id}...")
            run = client.get_run(run_id)
            runs.append(run)
            print(f"Successfully fetched run {run_id}")
        except Exception as e:
            print(f"Error fetching run {run_id}: {e}")
    print(f"Found {len(runs)} valid runs")
    return runs

def extract_run_data(run):
    print(f"\nExtracting data for run: {run.info.run_id}")
    reward_metrics = client.get_metric_history(run.info.run_id, "reward")
    print(f"Found {len(reward_metrics)} reward data points")
    
    # Core model parameters
    try:
        trainable_params = int(run.data.params.get("trainable_parameters", 1))
        print(f"Trainable parameters: {trainable_params}")
    except (ValueError, TypeError) as e:
        print(f"Warning: Could not parse trainable parameters: {e}")
        trainable_params = 1
        
    use_lora = run.data.params.get("use_lora", "false").lower() == "true"
    
    # LoRA specific parameters
    lora_rank = int(run.data.params.get("lora.lora_rank", 0))
    lora_alpha = float(run.data.params.get("lora.lora_alpha", 0))
    lora_dropout = float(run.data.params.get("lora.lora_dropout", 0))
    
    # Training parameters
    batch_size = int(run.data.params.get("model.batch_size", 0))
    n_steps = int(run.data.params.get("model.n_steps", 0))
    n_epochs = int(run.data.params.get("model.n_epochs", 0))
    total_timesteps = int(float(run.data.params.get("timesteps", 0)))
    
    # Extract reward data
    timesteps = [m.step for m in reward_metrics]
    rewards = [m.value for m in reward_metrics]
    
    return {
        'timesteps': np.array(timesteps),
        'rewards': np.array(rewards),
        'trainable_params': trainable_params,
        'use_lora': use_lora,
        'lora_rank': lora_rank,
        'lora_alpha': lora_alpha,
        'lora_dropout': lora_dropout,
        'batch_size': batch_size,
        'n_steps': n_steps,
        'n_epochs': n_epochs,
        'total_timesteps': total_timesteps,
        'run_name': run.data.tags.get("mlflow.runName", run.info.run_id)
    }

def plot_reward_vs_param_timesteps(runs):
    if not runs:
        print("No valid runs found!")
        return
    
    # Create figure with two subplots side by side
    fig = plt.figure(figsize=(20, 10))
    
    # Left subplot for the learning curve
    ax1 = plt.subplot2grid((1, 2), (0, 0))
    sns.set_style("whitegrid")
    
    # Right subplot for the parameters text
    ax2 = plt.subplot2grid((1, 2), (0, 1))
    ax2.axis('off') 
    
    # Set up color palette for consistent colors
    n_colors = len(runs)
    colors = sns.color_palette("husl", n_colors)
    
    # Plot learning curves
    for run, color in zip(runs, colors):
        data = extract_run_data(run)
        x = data['timesteps'] * data['trainable_params']
        y = data['rewards']
        
        if data['use_lora']:
            label = f"{data['run_name']} (LoRA r={data['lora_rank']})"
        else:
            label = f"{data['run_name']} (Full model)"
            
        sns.lineplot(x=x, y=y, label=label, ax=ax1, color=color)
    
    ax1.set_xlabel('Trainable Parameters × Timesteps')
    ax1.set_ylabel('Reward')
    ax1.set_title('Learning Efficiency')
    
    # Add parameter information as text
    param_text = "Model Parameters:\n\n"
    for i, run in enumerate(runs, 1):
        params = run.data.params
        name = run.data.tags.get("mlflow.runName", run.info.run_id)
        
        param_text += f"Model {i}: {name}\n"
        param_text += "=" * 40 + "\n"
        param_text += f"Entropy Coefficient: {params.get('model.ent_coef', 'N/A')}\n"
        param_text += f"Use LoRA: {params.get('use_lora', 'false')}\n"
        if params.get('use_lora', 'false').lower() == 'true':
            param_text += f"LoRA Rank: {params.get('lora.lora_rank', 'N/A')}\n"
        param_text += f"Success Threshold: {params.get('callback.success_threshold', 'N/A')}\n"
        param_text += f"Activation Function: {params.get('model.policy_kwargs.activation_fn', 'N/A')}\n"
        param_text += f"Policy Network: {params.get('model.policy_kwargs.net_arch.pi', 'N/A')}\n"
        param_text += f"Value Network: {params.get('model.policy_kwargs.net_arch.vf', 'N/A')}\n"
        param_text += f"Total Timesteps: {params.get('timesteps', 'N/A')}\n"
        param_text += f"Trainable Parameters: {params.get('trainable_parameters', 'N/A')}\n\n"
    
    # Use bbox to add a white background to the text for better readability
    ax2.text(0, 1, param_text, fontfamily='monospace', va='top', fontsize=10, bbox=dict(facecolor='white', alpha=1.0))
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', bbox_inches='tight', dpi=300)
    plt.close()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Plot learning efficiency comparison from MLflow runs')
    parser.add_argument('--run-ids', nargs='+', help='List of MLflow run IDs to compare')
    
    args = parser.parse_args()
    
    if args.run_ids:
        runs = get_runs_by_ids(args.run_ids)
        if runs:
            print("Generating plot...")
            plot_reward_vs_param_timesteps(runs)
            print("Plot saved as model_comparison.png")


