# QuantRL · Week 3: Q-Learning on an Inventory Problem

You will turn a simple shop-inventory problem into a Gymnasium environment, train a Q-learning agent on it, and test the agent against baselines and the true optimum.

| File | Purpose |
|---|---|
| `00_gymnasium_basics.ipynb` | Warm-up on FrozenLake: the reset/step loop, `terminated` vs `truncated` |
| `01_inventory_env.ipynb` | **Deliverable 1:** write `InventoryEnv` as a module (`inventory_env.py`) and verify it against the exact model |
| `02_q_learning.ipynb` | **Deliverable 2:** Q-learning from scratch, learning curves, hyperparameter experiments |
| `03_evaluation_and_report.ipynb` | **Deliverable 3:** fair comparison against baselines and the optimal policy, plus a short write-up |
| `inventory_config.py` | Provided constants (do not edit) |
| `inventory_model.py` | Provided: exact model, value iteration, fair `evaluate_policy` (used for checking only) |

## Order of work
Do the notebooks in order. Notebook 1 creates `inventory_env.py` and Notebook 2 creates `q_table.npy`; the later notebooks import and load them, so keep all files in the same folder.

## Setup
```bash
pip install -r requirements.txt
jupyter notebook
```

## How to work
- Replace every `...` under a `# TODO` with your code.
- Run the check cell after each task; it prints "passed" when your code is correct.
- Notebook 2 trains several agents (about 1-2 minutes in total).
- Use **Restart & Run All** before submitting.

## Submission
Complete the notebooks inside the `Week3/` folder of **your fork**, including your `inventory_env.py` and `q_table.npy`. Commit and push to your fork.
