from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Actions. x is the row and y the column of the agent on the grid.
UP, DOWN, LEFT, RIGHT, REDISTRIBUTE = 0, 1, 2, 3, 4
MOVES = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1), REDISTRIBUTE: (0, 0)}
REWARD_MODES = ("balance", "per_redistribution")


def on_grid(x: int, y: int, grid_size: int) -> bool:
    return 0 <= x < grid_size and 0 <= y < grid_size


def get_neighbors(x: int, y: int, grid_size: int) -> list[tuple[int, int]]:
    """Schools above, below, left and right of (x, y), in that order; `split_evenly` relies on the order."""
    steps = [MOVES[action] for action in (UP, DOWN, LEFT, RIGHT)]
    return [(x + dx, y + dy) for dx, dy in steps if on_grid(x + dx, y + dy, grid_size)]


def split_evenly(grid: np.ndarray, pos) -> np.ndarray:
    x, y = int(pos[0]), int(pos[1])
    schools = [(x, y)] + get_neighbors(x, y, grid.shape[0])
    out = grid.copy()

    resources = sum(int(out[cx, cy]) for cx, cy in schools)
    avg_resources = resources // len(schools)
    remainder = resources % len(schools)

    for i, (cx, cy) in enumerate(schools):
        out[cx, cy] = avg_resources + (1 if i < remainder else 0)
    return out


def imbalance(grid: np.ndarray) -> float:
    """Resource units sitting in the wrong school: half the total distance from the fair share."""
    fair_share = grid.mean()
    return float(np.abs(grid - fair_share).sum() / 2.0)


class ResourceAllocationEnv(gym.Env):
    """
    One school per cell. Landing on a school (or REDISTRIBUTE) splits resources evenly between it and its
    up/down/left/right neighbours. Ends when max - min <= `threshold` or after `max_steps`.

    Observation channel 0: resources in fair shares (1.0 = exactly its share); channel 1: the agent.
    Reward "balance": minus the share of all resources still in the wrong school, every step, minus
    `step_cost` (default 0) so that late, near-balanced steps still cost something.
    Reward "per_redistribution": +1 per redistribution, helpful or not, 0 for a move into the edge.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 5}

    def __init__(
        self,
        grid_size: int = 5,
        resources: int = 50,
        threshold: int = 1,
        max_steps: int = 500,
        reward_mode: str = "balance",
        render_mode: str | None = None,
        step_cost: float = 0.0,
    ):
        super().__init__()
        if resources < 1:
            raise ValueError("resources must be at least 1")
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")

        self.grid_size = grid_size
        self.resources = resources
        self.threshold = threshold
        self.max_steps = max_steps
        self.reward_mode = reward_mode
        self.step_cost = float(step_cost)
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(len(MOVES))
        # A school can hold at most every resource, i.e. grid_size**2 fair shares
        self.observation_space = spaces.Box(
            low=0.0,
            high=float(self.grid_size**2),
            shape=(2, self.grid_size, self.grid_size),
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """options: "state" sets the starting grid, "agent_pos" the starting position."""
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random

        if "state" in options:
            self.state = np.array(options["state"], dtype=np.int64)
        else:
            self.state = self._random_start(rng)

        if "agent_pos" in options:
            self.agent_pos = [int(v) for v in options["agent_pos"]]
        else:
            # Drawn after the grid; changing the order of draws changes every seeded start
            row = int(rng.integers(self.grid_size))
            col = int(rng.integers(self.grid_size))
            self.agent_pos = [row, col]
        self.steps = 0
        self.redistributed = False
        # Scales observations to fair shares; differs from `resources` when options["state"] is given
        self._total = int(self.state.sum())
        return self._get_obs(), self._get_info()

    def _random_start(self, rng: np.random.Generator) -> np.ndarray:
        state = np.zeros((self.grid_size, self.grid_size), dtype=np.int64)
        cells = [(i, j) for i in range(self.grid_size) for j in range(self.grid_size)]

        picks = rng.choice(len(cells), size=max(1, self.grid_size // 2), replace=False)
        high_resource_schools = [cells[k] for k in picks]
        remaining_resources = self.resources

        for school in high_resource_schools:
            if remaining_resources <= 0:
                break
            cap = max(1, min(remaining_resources, self.resources // 4))
            allocation = int(rng.integers(1, cap + 1))
            state[school] = allocation
            remaining_resources -= allocation

        while remaining_resources > 0:
            i, j = cells[int(rng.integers(len(cells)))]
            allocation = int(rng.integers(1, remaining_resources + 1))
            state[i, j] += allocation
            remaining_resources -= allocation
        return state

    def step(self, action):
        self.steps += 1
        dx, dy = MOVES[action]
        x, y = self.agent_pos[0] + dx, self.agent_pos[1] + dy
        # A move into the edge of the grid changes nothing
        self.redistributed = on_grid(x, y, self.grid_size)
        if self.redistributed:
            self.agent_pos = [x, y]
            self.state = split_evenly(self.state, self.agent_pos)

        terminated = self._balanced()
        truncated = not terminated and self.steps >= self.max_steps

        if self.reward_mode == "per_redistribution":
            reward = float(self.redistributed)
        else:
            reward = -imbalance(self.state) / self._total - self.step_cost
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _balanced(self) -> bool:
        return bool(np.ptp(self.state) <= self.threshold)

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        obs[0] = self.state * (self.grid_size**2 / self._total)
        obs[1, self.agent_pos[0], self.agent_pos[1]] = 1.0
        return obs

    def _get_info(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "imbalance": imbalance(self.state),
            "std": float(self.state.std()),
            "agent_pos": tuple(self.agent_pos),
            "balanced": self._balanced(),
            "redistributed": self.redistributed,
        }

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()
        return None

    def _render_frame(self, cell: int = 48) -> np.ndarray:
        from PIL import Image, ImageDraw, ImageFont

        size = self.grid_size * cell
        image = Image.new("RGB", (size, size + 28), (250, 250, 248))
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=16)

        fair_share = self.state.mean()
        spread = max(1.0, float(np.abs(self.state - fair_share).max()))
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                value = int(self.state[row, col])
                t = min(1.0, abs(value - fair_share) / spread)
                target = (37, 99, 235) if value > fair_share else (234, 88, 12)
                colour = tuple(int(240 + (c - 240) * t) for c in target)
                box = (col * cell, row * cell, (col + 1) * cell - 2, (row + 1) * cell - 2)
                draw.rectangle(box, fill=colour)
                text_colour = (255, 255, 255) if t > 0.55 else (30, 30, 30)
                centre = (box[0] + cell // 2 - 1, box[1] + cell // 2 - 1)
                draw.text(centre, str(value), fill=text_colour, font=font, anchor="mm")

        x, y = self.agent_pos
        agent_box = (y * cell + 1, x * cell + 1, (y + 1) * cell - 3, (x + 1) * cell - 3)
        draw.rectangle(agent_box, outline=(17, 17, 17), width=4)
        status = "balanced" if self._balanced() else f"imbalance {imbalance(self.state):.0f}"
        draw.text((6, size + 6), f"step {self.steps}   {status}", fill=(30, 30, 30), font=font)
        return np.asarray(image)
