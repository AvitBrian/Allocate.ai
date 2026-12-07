# Changelog

## v2.0.0

### Breaking changes

- Ported from OpenAI Gym to Gymnasium 1.0: `reset(seed=..., options=...)` returns `(observation, info)` and `step()` returns `(observation, reward, terminated, truncated, info)`. The old `seed()` method is gone; pass `seed` to `reset()`.
- Training moved from keras-rl2 on TensorFlow 2.10 (which no longer installs on current Python) to Stable-Baselines3 on PyTorch.
- The v1 Keras weights (`Policies/resource_allocation_dqn_weights.h5`) were removed. They cannot be loaded by v2: the framework, the observation and the reward all changed. The trained v2 model is `artifacts/model.zip`.
- The observation now has two channels, shape `(2, 5, 5)`: resources in fair shares, and the agent's position. v1 showed only the resources, so the agent could not know where it stood.
- New reward (see Fixed). The v1 reward is still available as `reward_mode="legacy"` for comparison.
- Code moved into the `allocate/` package (`resource_allocation_env.py` is now `allocate/env.py`) and the entry points into `scripts/` (`python scripts/train.py`, `scripts/evaluate.py`, `scripts/play.py`). `test_env.py` became `scripts/evaluate.py`.
- `play.py` takes command-line flags (`--policy`, `--resources`, `--display`, `--seed`) instead of prompting for input.

### Added

- `allocate/baselines.py`: three hand-written policies to compare with (random actions, an even-split sweep, and a neediest-first policy that moves resources to the neediest school).
- `allocate/evaluation.py`: evaluation on 200 fixed test episodes with interpretable outcomes (share of episodes balanced, steps used, Gini coefficient, share of schools below their fair share), and the v1 reward computed on the same episodes.
- `allocate/wrappers.py`: an agent-centred view of the grid used as the trained agents' input.
- DQN (3 seeds) and PPO (5 seeds) training with validation-based checkpoint selection; results in `artifacts/metrics.json` and `artifacts/evaluation.json`. Training writes to `runs/` (or `--output-dir`) and changes `artifacts/` only with `--publish`.
- `scripts/make_figures.py`: learning curves, policy comparison chart and an episode GIF in `docs/figures/`.
- `render_mode` support: `"human"` (terminal), `"ansi"` (text) and `"rgb_array"` (image).
- The environment is registered as `allocate/ResourceAllocation-v0` for `gymnasium.make`.
- pytest suite (environment checker, API contract, reward, determinism, baselines, save and load, committed model still balances the first 20 test grids), ruff, GitHub Actions CI on Python 3.9 and 3.12 with a results check (`scripts/evaluate.py --min-success 0.9` on 20 test episodes).

### Changed

- The 20 MB demo GIF (`allocate.ai.gif`) was replaced by a 147 KB GIF rendered from the trained agent (`docs/figures/episode.gif`).
- `requirements.txt` lists only direct dependencies: Gymnasium and Stable-Baselines3 pinned, PyTorch, NumPy, Matplotlib and Pillow bounded. Supported Python: 3.9 to 3.12 (Stable-Baselines3 2.4.1 needs NumPy 1.x, which has no Python 3.13 wheels). TensorFlow, Keras, keras-rl2 and gym are gone.
- `logging.basicConfig` no longer runs on import.

### Fixed

- Reward could be gamed. v1 paid +1 for every redistribution whether or not it helped, and the episode ended when the grid was balanced. Balancing therefore stopped the reward: the best v1 strategy was to never finish. On the test episodes, random actions earn about six times more v1 reward than the neediest-first policy, which balances the grid fastest. The new reward charges, every step, the share of resources still in the wrong school.
- `max_steps` was never used. Episodes could run forever; they are now truncated at 500 steps.
- The agent could not see its own position (see Breaking changes).
- Unseeded randomness. Start grids used the global `random` module; they now use the environment's seeded generator, so a seed gives the same episode every time.
- Action comments were wrong. Actions 0 and 1 move up and down a row (v1 comments said left and right), 2 and 3 move left and right.
- Crash with fewer than 4 resources (`random.randint(1, 0)` in reset).
- v1 training explored at random only. `EpsGreedyQPolicy(eps=1.0)` chose every action at random for the whole run.
- `play.py` did not use the trained model. The v1 README said it played with the trained agent; it picked random actions. It now runs the trained agent by default (`--policy` selects the others).
- Removed the committed `__pycache__/*.pyc` file.
