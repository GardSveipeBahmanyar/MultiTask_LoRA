# G12-LORA
This repo uses uv, to get started start by installing it on your system:
https://github.com/astral-sh/uv

clone the repo and run the project like this:
```{bash}
uv sync #creates a venv and install needed packages

uv run train.py #trains the model

uv run test.py #shows the trained model in metaworld

```