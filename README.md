# G12-LORA
This repo uses uv, to get started start by installing it on your system:
https://github.com/astral-sh/uv

clone the repo and run the project like this:
```{bash}
uv sync #creates a venv and install needed packages

uv run train.py #trains the model

uv run test.py #shows the trained model in metaworld

```

To train a model run the following:

```{bash}
uv run main.py --mt1-name <task_name_v3> --trainingsteps <num-trainingsteps>
```
a list of possible task names can be found here: https://github.com/Farama-Foundation/Metaworld/blob/master/metaworld/env_dict.py

trainingsteps can be suplied as a float (ex: 1e7)

## Config file

In [config_defaults.yaml](configs/config_defaults.yaml) all relevant variables for training can be edited. Supplying startup flags like --mt1-name or --trainingsteps wil overwrite the defaults.

## Batch training

Running the following:
```{bash}
uv run batch_run.py
```
wil start runs in parallell based on yaml files in the [batch](configs/batch/) directory. The yaml files only need to supply variables to be overwritten (fex. mt1-name)

It is also possible to provide a custom batch directory with the --config-dir option, eg:

```{bash}
uv run batch_run.py --config-dir ./configs/mybatch
```

Provide run_name in the config to name the run in Mlflow. If no run_name is provided, it uses the mt1_name.

To name the batch in mlflow (ie. top level name), provide the --batch-run-name option to batch_run.py.

```{bash}
uv run batch_run.py --batch-run-name mybatch
```

### Batch run plots

Plot the average reward of a batch run (same run_name aggregated) with plot_batch.py
|Options||
|---|---|
|--parent-run-id  |   mlflow run id of batch parent run (required) |
|--with-ci        |   add 95% confidence interval |
|--upload         |   upload to mlflow (parent run) |

Example:
```{bash}
uv run plot_batch.py --parent-run-id 123456789 --with-ci --upload
```

## Mlflow

Every training run is saved to our mlflow server. It can be reached at  http://158.39.200.135:8885. (old server: http://158.39.48.155:8885)

repo for server: https://github.uio.no/samuelvl/G12_LoRA_MLFlow/tree/main


## MLnode

to use this on the UiO MLNodes you need Mesa so it can render gifs on cpu:

```{bash}
module load Mesa/24.1.3-GCCcore-13.3.0
```

then clone the repo and run as described above
