# Agentic Error Detection on Tabular Data

Code for the bachelor’s thesis *Agentic Error Detection on Tabular Data* at TU Berlin.

An LLM uses a structured dataset profile to select and configure detectors from a predefined toolbox. The resulting plan flags potentially erroneous cells without modifying the input table.

```text
Input table → Dataset profile → Detection plan → Flagged cells
```

## Setup

The project and all experiments use **Python 3.10** for compatibility with Raha.
Create and activate a Python 3.10 virtual environment, then run these commands
from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Select this environment as your notebook kernel (install `ipykernel` in it if needed). For model runs, set `OPENAI_API_KEY` or `MISTRAL_API_KEY` in the environment or in a local `.env` file at the repository root. Do not commit the `.env` file.

## Experiments

Open a notebook from `experiments/` and run it with that directory as the working directory. Check the dataset and model settings before running it.

- [`single_plan.ipynb`](experiments/single_plan.ipynb): generate and run a single detection plan.
- [`refinement.ipynb`](experiments/refinement.ipynb): revise a plan using simulated feedback.
- [`multi_plan.ipynb`](experiments/multi_plan.ipynb): generate candidates and select among them using a labeled sample.
- [`static_baseline.ipynb`](experiments/static_baseline.ipynb): run the fixed pipeline without an LLM.
- [`raha_exp.ipynb`](experiments/raha_exp.ipynb): run the Raha baseline with a configurable tuple-labeling budget.

Benchmark experiments use matching dirty and clean data. The clean version provides ground truth for evaluation and, where applicable, simulated feedback or candidate selection.

## Benchmark data

The datasets are obtained from the original repositories of
[Raha](https://github.com/BigDaMa/raha) or
[ZeroED](https://github.com/WelkinNi/ZeroED) repositories and keep each dirty
table paired with the clean version from the same source. Place them at
`data/<source>/<dataset>/dirty.csv` and `data/<source>/<dataset>/clean.csv`,
where `<source>` is `raha` or `zeroed`. The notebook settings select the
source and dataset.

## Raha on Windows

If you need to modify Raha locally, you can install it from the
[upstream repository](https://github.com/BigDaMa/raha). Clone it outside this
project and use the same virtual environment as for the experiments:

```bash
git clone https://github.com/BigDaMa/raha.git
python -m pip install -e ./raha
```

On Windows, Raha may hit file-locking errors when deleting temporary files
while running its detection strategies. For the thesis experiments, deletion
of those temporary files was disabled in the local Raha checkout. The
detection logic was not changed.
