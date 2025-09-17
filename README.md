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
uv run train.py --mt1_name <task_name_v3> --trainingsteps <num_trainingsteps>
```
a list of possible task names can be found here: https://github.com/Farama-Foundation/Metaworld/tree/master/metaworld/envs (by removing sawyer and replacing "_" with "-")

trainingsteps can be suplied as a float (ex: 1e7)

## Mlflow

Every training run is saved to our mlflow server. It can be reached at http://158.39.48.155:8885


## MLnode

to use this on the UiO MLNodes you need Mesa so it can render gifs on cpu:

```{bash}
module load Mesa/24.1.3-GCCcore-13.3.0
```

then clone the repo and run as described above