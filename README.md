# Allocate.ai

A reinforcement-learning environment where an agent moves resources across a grid of schools (5 x 5 by default) until each has a fair share. Trained DQN and PPO agents are compared with simple hand-written policies.

[Try it in the browser](https://avitbrian.github.io/Allocate.ai/): choose the schools and units, run any policy or play it yourself, and compare every policy on the same grid.

![The PPO agent sharing out units on a test grid in the browser version](docs/figures/playground-run.png)

![The outcome of a run, with every policy compared on the same starting grid](docs/figures/playground-outcome.png)

![A transfer plan for a list of 25 schools: what each place gives or receives, and the transfers to make](docs/figures/playground-plan.png)

## Results

On the same 200 test grids:

| Policy | Grids balanced within 500 steps | Steps per episode | Final Gini |
|---|---:|---:|---:|
| Neediest-first (hand-written) | 100% | 43.4 | 0.000 |
| Even-split sweep (hand-written) | 100% | 92.9 | 0.000 |
| PPO, selected model | 96.5% | 76.5 | 0.027 |
| DQN, mean of 3 seeds | 6.5% | 469.6 | 0.139 |
| Random | 91.5% | 315.6 | 0.004 |

A simple greedy rule beats both trained agents, because the effect of each move can be worked out exactly. PPO gets stuck on 3.5% of grids, and DQN rarely finishes.

Charging PPO a fixed cost for every move while it trains (`--step-cost`) did not help. Across 5 seeds, a cost of 0.02 balanced 93.2% of grids in 89.1 steps on average and 0.05 balanced 83.2% in 133.1, against 94.4% in 85.6 without it. The agent's real problem is the few grids it gets stuck on, not wandering, so the default has no step cost.

## How it works

- By default, 25 schools share 50 units of a resource, handed out unevenly at the start.
- The agent moves up, down, left or right, or redistributes where it stands: that school and its neighbours split their resources evenly.
- Each step costs the agent the share of resources still in the wrong place. The episode ends when every school is within one unit of the others, or after 500 steps.

## The transfer plan

The browser version also works out a transfer plan for the starting grid: what each place gives or receives, and which places should hand units to which, nearest first, so every place ends within one unit of the others. Squares are labelled by row and column (A1 to E5), pointing at a row in the plan shows it on a small copy of the grid, and the plan can be downloaded as a CSV.

To use your own places, choose "Upload a list…" and pick a CSV with one row per place (9, 16, 25… up to 100 rows):

```csv
name,units
Ubumwe Primary,14
Amahoro Primary,0
```

The plan is calculated directly from the grid, with no learning involved. The agents have to reach the same result one move at a time, which is what the project compares.

## Real-world use

This is a teaching environment: every need is known at the start and nothing changes during a run, so the best answer can be calculated, and a simple rule beats the trained agents. Reinforcement learning becomes useful when that stops being true, for example when moving medical stock between district hospitals:

- needs change every day, and nobody knows in advance where;
- deliveries take time, so stock sent today arrives after needs have shifted;
- stock expires, so leaving it in the wrong place has a cost;
- each transfer limits the next: units sent to one place can't cover a surge somewhere else.

There is then no single plan to compute up front, and a learned policy has something to offer. A real version would need real routes and costs, data on how demand changes, a person who approves each transfer, and "recompute the plan every day" as the baseline to beat.

## Run it

Python 3.10 to 3.12.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/web.py          # the browser version at http://127.0.0.1:8000
python scripts/play.py         # the terminal version: asks for the schools, units and policy
python scripts/evaluate.py     # compare all policies on the test grids
python scripts/train.py        # retrain DQN and PPO (about 24 minutes)

python scripts/play.py --grid-size 7 --resources 120 --policy even-split   # skip the questions
python scripts/play.py --display matplotlib            # also show the grid in a window
```

Both versions let you set the starting grid yourself: choose "Your own grid" in the browser and type into the schools, or answer `own` in the terminal. After each run, both show the grid before and after and how every policy does from the same start. The terminal version then lets you run a new grid or change the settings. The browser version follows your system's light or dark appearance, and the button in its header switches it. The agents were trained on 5 x 5, so on other sizes they are left out. The step limit grows with the grid (500 for 25 schools). Every script lists its options with `--help`.

Tests: `pip install -r requirements-dev.txt && pytest -q`.

Or with Docker:

```bash
docker build -t allocate .
docker run --rm -p 8000:8000 allocate python scripts/web.py --host 0.0.0.0 --no-browser   # http://127.0.0.1:8000
docker run --rm -it allocate                              # the terminal version
docker run --rm allocate python scripts/evaluate.py       # compare all policies
```

## Credits

Built by Avit Brian Mugisha at the African Leadership University. The environment structure follows Nicholas Renotte's [custom Gym environment tutorial](https://www.youtube.com/watch?v=bD6V3rcr_54).
