# Allocate.ai

Allocate.ai is a reinforcement-learning environment and a set of trained agents for a small resource allocation problem. A 5 x 5 grid stands for 25 schools that share 50 units of a resource (books, laptops, teachers), handed out very unevenly at the start. An agent walks over the grid; wherever it goes, it splits the resources of that school and its neighbours evenly between them. The task is to reach an equal distribution in as few steps as possible. The environment follows the [Gymnasium](https://gymnasium.farama.org/) API, and the agents are trained with [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) (DQN and PPO) and compared with three hand-written policies.

> A teaching-scale model. The grid, the starting distribution and the "split evenly with your neighbours" rule are simplifications, not a description of how real schools receive resources. Use it to study reward design and agent evaluation, not to plan a real allocation.

![The trained agent balancing one test grid](docs/figures/episode.gif)

*The trained agent on test episode 100000: blue schools hold more than their fair share, orange ones less; the black outline is the agent.*

**Try it in the browser:** the [playground](https://avitbrian.github.io/Allocate.ai/) runs every policy (neediest-first, even-split sweep, the trained PPO agent, random, or you with the arrow keys) on any of the 200 test grids or a new random one, step by step. It runs a JavaScript copy of the environment and the exported PPO weights, and takes the same actions as the Python code on all 200 test grids.

## Results

All policies on the same 200 test episodes (seeds 100000-100199). Every grid starts very unequal (mean Gini coefficient 0.876). Source: `artifacts/evaluation.json` (from `python scripts/evaluate.py`) and `artifacts/metrics.json` (from `python scripts/train.py --publish`).

| Policy | Return (higher is better) | Grids balanced within 500 steps | Steps per episode | Final Gini | Schools below fair share at the end | v1 reward |
|---|---:|---:|---:|---:|---:|---:|
| **Neediest-first** | **-7.5** | **100%** | **43.4** | **0.000** | **0.0%** | 43.4 |
| Even-split sweep | -16.9 | 100% | 92.9 | 0.000 | 0.0% | 92.9 |
| PPO, selected model (`artifacts/model.zip`) | -20.8 | 96.5% | 76.5 | 0.027 | 2.5% | 71.5 |
| PPO, mean of 5 seeds (range) | -25.7 (-34.2 to -19.6) | 94.4% (92.0 to 96.5) | 85.6 (76.5 to 96.6) | 0.040 | 3.7% | 78.6 |
| DQN, mean of 3 seeds (range) | -50.7 (-67.1 to -35.1) | 6.5% (3.0 to 11.0) | 469.6 (448.4 to 485.9) | 0.139 | 13.4% | 267.8 |
| Random | -52.3 | 91.5% | 315.6 | 0.004 | 0.4% | 266.1 |

Return is the environment's reward summed over the episode. Steps per episode count 500 for a grid that was never balanced.

![Policy comparison on the test episodes](docs/figures/policy_comparison.svg)

![Learning curves on the validation episodes](docs/figures/learning_curves.svg)

### What this shows

A simple heuristic beats both trained agents on every outcome measure. The neediest-first policy balances every test grid, in 43 steps on average. Trying the five actions and keeping the best one is enough here: the effect of each action can be computed exactly from the grid, and the reward credits each improvement straight away. As designed, the environment does not need learning. RL would only be needed with something a hand-written rule cannot see, for example demand that changes over time, needs that are only partly observed, or a cost for moving resources far.

PPO learned a useful policy but not a reliable one. The selected model balances 96.5% of the test grids. Counting only the grids it balanced, it needs a median of 61 steps, fewer than the even-split sweep (median 89.5 on the same basis). In the other 3.5% it gets stuck early, pushing against the edge of the grid or stepping back and forth between two schools, and the grid stays unequal until the 500-step limit. Those few episodes pull its mean return below the even-split sweep.

DQN, the algorithm v1 used, did not learn to finish. It reduces inequality (final Gini 0.139 from 0.876) but then loops: across 3 seeds it balanced 3% to 11% of the grids within 500 steps, and its return is no better than random actions. More training steps or a different exploration schedule may help; this was not tried within the compute budget.

The v1 reward would have ranked these policies backwards. Random actions earn 266.1 v1 reward on average, about six times the neediest-first policy's 43.4, and DQN's looping earns more than PPO. Under v1's reward the policies that never finish look best, which is why v2 replaces it.

Training cost: 24 minutes in total for the eight runs (sum of the per-run times in `artifacts/metrics.json`, one CPU thread per run, including the validation evaluations).

## How it works

### The environment (`allocate/env.py`)

- **State.** Resources per school (non-negative integers that always add up to 50) and the agent's position. At the start, two schools get up to 12 units each and the rest lands on a few random schools, so most schools start with nothing (mean Gini coefficient 0.876).
- **Observation.** A `(2, 5, 5)` array: resources per school in *fair shares* (1.0 = exactly 50 / 25 = 2 units) and a one-hot map of the agent's position.
- **Actions.** `0` up, `1` down, `2` left, `3` right, `4` redistribute where it stands. After a move, the school the agent lands on and its up/down/left/right neighbours share their resources evenly; any remainder stays with the agent's school. Moving into the edge of the grid does nothing.
- **Reward.** After every step, minus the share of all resources that still sits in the wrong school (`imbalance / 50`, where imbalance counts the units above each school's fair share). An unequal grid keeps costing reward, so the faster the grid is balanced, the higher the return. A balanced grid costs nothing.
- **End of episode.** *Terminated* when the richest and poorest school differ by at most one unit (with 50 units and 25 schools this means every school holds 2), *truncated* after 500 steps.

The v1 reward paid +1 for every redistribution whether it helped or not, and balancing the grid ended the episode, so the best v1 strategy was to never finish. It is still available as `reward_mode="legacy"`, and the results table shows how it ranks the same policies.

### The policies

| Policy | What it does |
|---|---|
| Random | One of the five actions uniformly at random (what v1's `play.py` ran). |
| Even-split sweep | Walks the grid row by row in a snake pattern and back, splitting at every school. |
| Neediest-first | Tries all five actions on a copy of the grid and takes the one that lowers the imbalance most. If none helps, it carries a surplus toward the neediest school, or walks to the richest school to pick one up. |
| DQN | Deep Q-network, the algorithm v1 used; hidden layers of 128 and 64 units as in v1. |
| PPO | Proximal Policy Optimization with the same network size. |

The trained agents see the grid *centred on themselves* (`allocate/wrappers.py`): a 9 x 9 window with the agent in the middle and a channel marking which cells are on the grid. An action's effect depends on the schools right around the agent, and in this view those always sit in the same input cells. In short probe runs during development, neither algorithm balanced any validation grid with the plain 5 x 5 observation; with the centred view, PPO did. The wrapper is therefore part of the method.

### Training and evaluation

- Every training run evaluates the deterministic policy every 10,000 steps on 30 **validation** episodes (seeds 50000-50029) and keeps the best checkpoint. Training episodes stop after 200 steps (evaluation allows 500) so each run sees more starting grids.
- The model in `artifacts/model.zip` is the run with the best validation return. **Test** episodes (seeds 100000-100199) were not used for any choice: not for hyperparameters, checkpoints or the selected model.
- All policies are scored on the same 200 test episodes. Numbers for DQN and PPO are the mean over training seeds, with the range across seeds.

## Quick start

Python 3.9 to 3.12. (Stable-Baselines3 2.4.1 needs NumPy 1.x, which has no wheels for Python 3.13.)

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # add --extra-index-url https://download.pytorch.org/whl/cpu on Linux for a smaller PyTorch

python scripts/play.py                         # watch the trained agent in the terminal
python scripts/play.py --policy neediest-first --display matplotlib
python scripts/evaluate.py                     # compare all policies on the 200 test episodes
python scripts/train.py                        # retrain DQN (3 seeds) and PPO (5 seeds) into runs/
python scripts/make_figures.py                 # redraw docs/figures from the saved results
```

`scripts/train.py` takes about 24 minutes for all eight runs on one CPU thread each. It writes per-run checkpoints, the selected `model.zip` and `metrics.json` to `runs/` (ignored by git), so the committed results in `artifacts/` stay as they are. Add `--publish` to copy the new model and metrics into `artifacts/`. Finished runs are skipped unless you pass `--force`.

A short run in its own folder, evaluated without touching `artifacts/`:

```bash
python scripts/train.py --algo ppo --seeds 0 --timesteps 50000 --output-dir runs/quick
python scripts/evaluate.py --model runs/quick/model.zip --output runs/quick/evaluation.json
```

Using the environment directly:

```python
import gymnasium as gym
import allocate  # registers the environment

env = gym.make("allocate/ResourceAllocation-v0", render_mode="ansi")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(4)   # redistribute
print(env.render(), info["imbalance"])
```

## Configuration

`ResourceAllocationEnv` arguments:

| Argument | Default | Meaning |
|---|---|---|
| `grid_size` | 5 | Schools per side. The trained model expects 5. |
| `resources` | 50 | Total resources. The trained model sees fair shares, so other totals run, but it was trained on 50. |
| `threshold` | 1 | Largest allowed gap between the richest and poorest school. |
| `max_steps` | 500 | Steps before the episode is truncated. |
| `reward_mode` | `"balance"` | `"legacy"` for the v1 reward. |
| `render_mode` | `None` | `"human"` (terminal), `"ansi"` (text) or `"rgb_array"` (image). |

`reset(options={"state": grid, "agent_pos": (row, col)})` starts from a given grid. Training hyperparameters are in `allocate/training.py` (`HYPERPARAMS`); `scripts/train.py --help` lists the flags.

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

The tests run Gymnasium's environment checker, check the reset/step contract, that resources are conserved, the reward on hand-made grids, seeded determinism, the baselines, saving and loading an agent, and that the committed model still balances the first 20 test grids. CI runs them on Python 3.9 and 3.12, then runs `scripts/evaluate.py --episodes 20 --min-success 0.9`, which fails if the committed model balances fewer than 90% of those grids (it balances all 20).

## Project structure

```
allocate/
  env.py          ResourceAllocationEnv (Gymnasium)
  wrappers.py     agent-centred observation used by the trained agents
  baselines.py    random, even-split sweep and neediest-first policies
  evaluation.py   fixed seeds, episode runner, inequality measures
  training.py     DQN/PPO setup, validation callback, model selection
scripts/
  train.py  evaluate.py  play.py  make_figures.py
artifacts/
  model.zip         selected agent
  metrics.json      training runs: learning curves, per-seed test results
  evaluation.json   all policies on the 200 test episodes
docs/             the browser playground (GitHub Pages); figures/ holds the charts and the episode GIF
tests/
```

## Credits

Built by Avit Brian Mugisha at the African Leadership University (ALU). The custom-environment structure follows Nicholas Renotte's [Building a Custom Environment for Deep Reinforcement Learning with OpenAI Gym and Python](https://www.youtube.com/watch?v=bD6V3rcr_54). A [video demo of v1](https://drive.google.com/file/d/1cBRCqyjkBPciuOdHeylXSRNwlHkYasKZ/view?usp=sharing) is still available. Changes in v2 are listed in [CHANGELOG.md](CHANGELOG.md).

There is no licence file yet, so default copyright applies: ask before reusing the code.
