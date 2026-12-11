from __future__ import annotations

from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Actions. x is the row and y the column of the agent on the grid.
UP, DOWN, LEFT, RIGHT, REDISTRIBUTE = 0, 1, 2, 3, 4
ACTION_NAMES = ["up", "down", "left", "right", "redistribute"]


def get_neighbors(x: int, y: int, grid_size: int) -> list[tuple[int, int]]:
    """Schools above, below, left and right of (x, y), in that order; `split_evenly` relies on the order."""
    neighbors = []
    if x > 0:
        neighbors.append((x - 1, y))
    if x < grid_size - 1:
        neighbors.append((x + 1, y))
    if y > 0:
        neighbors.append((x, y - 1))
    if y < grid_size - 1:
        neighbors.append((x, y + 1))
    return neighbors


def split_evenly(grid: np.ndarray, pos) -> np.ndarray:
    """Copy of `grid` with `pos` and its neighbours sharing evenly; the remainder goes to the first, `pos` first."""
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
    Reward "legacy": +1 per redistribution, helpful or not, 0 for a move into the edge.
    """

    metadata = {"render_modes": ["human", "ansi", "rgb_array"], "render_fps": 5}

    def __init__(
        self,
        grid_size: int = 5,
        resources: int = 50,
        threshold: int = 1,
        max_steps: int = 500,
        reward_mode: str = "balance",
        render_mode: Optional[str] = None,
        step_cost: float = 0.0,
    ):
        super().__init__()
        if grid_size < 2:
            raise ValueError("grid_size must be at least 2")
        if resources < 0:
            raise ValueError("resources must be zero or more")
        if reward_mode not in ("balance", "legacy"):
            raise ValueError("reward_mode must be 'balance' or 'legacy'")
        if step_cost < 0:
            raise ValueError("step_cost must be zero or more")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']}")

        self.grid_size = grid_size
        self.resources = resources
        self.threshold = threshold
        self.max_steps = max_steps
        self.reward_mode = reward_mode
        self.step_cost = float(step_cost)
        self.render_mode = render_mode

        # 4 movement actions + 1 redistribution action
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(
            low=0.0,
            high=float(self.grid_size**2),
            shape=(2, self.grid_size, self.grid_size),
            dtype=np.float32,
        )

        self.state: Optional[np.ndarray] = None
        self.agent_pos: Optional[list[int]] = None
        self.steps = 0
        self.redistributed = False
        self._total = resources

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        """options: "state" sets the starting grid, "agent_pos" the starting position."""
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random

        if "state" in options:
            state = np.asarray(options["state"], dtype=np.int64)
            if state.shape != (self.grid_size, self.grid_size) or state.min() < 0:
                raise ValueError("options['state'] must be a non-negative grid of shape (grid_size, grid_size)")
            self.state = state.copy()
        else:
            self.state = self._random_start(rng)

        if "agent_pos" in options:
            x, y = (int(v) for v in options["agent_pos"])
            if not (0 <= x < self.grid_size and 0 <= y < self.grid_size):
                raise ValueError("options['agent_pos'] is outside the grid")
            self.agent_pos = [x, y]
        else:
            # Drawn after the grid; changing the order of draws changes every seeded start
            row = int(rng.integers(self.grid_size))
            col = int(rng.integers(self.grid_size))
            self.agent_pos = [row, col]
        self.steps = 0
        self.redistributed = False
        # Total used to scale observations to fair shares; equals `resources` unless options["state"] was given.
        self._total = int(self.state.sum())

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._get_info()

    def _random_start(self, rng: np.random.Generator) -> np.ndarray:
        """A few schools get up to a quarter of the resources each; the rest lands on random schools."""
        state = np.zeros((self.grid_size, self.grid_size), dtype=np.int64)
        cells = [(i, j) for i in range(self.grid_size) for j in range(self.grid_size)]

        # Create clusters of high-resource and low-resource areas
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
        if self.state is None:
            raise RuntimeError("Call reset() before step()")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}")
        action = int(action)

        self.steps += 1
        x, y = self.agent_pos
        self.redistributed = True

        if action == UP and x > 0:
            self.agent_pos[0] -= 1
            self._redistribute_resources()
        elif action == DOWN and x < self.grid_size - 1:
            self.agent_pos[0] += 1
            self._redistribute_resources()
        elif action == LEFT and y > 0:
            self.agent_pos[1] -= 1
            self._redistribute_resources()
        elif action == RIGHT and y < self.grid_size - 1:
            self.agent_pos[1] += 1
            self._redistribute_resources()
        elif action == REDISTRIBUTE:
            self._redistribute_resources()
        else:
            # A move into the edge of the grid: nothing happens
            self.redistributed = False

        terminated = bool(self._check_equitable_distribution())
        truncated = bool(not terminated and self.steps >= self.max_steps)

        if self.reward_mode == "legacy":
            reward = 1.0 if self.redistributed else 0.0
        else:
            reward = 0.0
            if self._total > 0:
                # Minus the share of all resources still in the wrong school
                reward = -self._imbalance() / self._total
            reward -= self.step_cost

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _redistribute_resources(self) -> None:
        self.state = split_evenly(self.state, self.agent_pos)

    def _check_equitable_distribution(self) -> bool:
        max_resources = np.max(self.state)
        min_resources = np.min(self.state)
        return max_resources - min_resources <= self.threshold

    def _imbalance(self) -> float:
        return imbalance(self.state)

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        # A school can hold at most every resource, i.e. grid_size**2 fair shares
        if self._total > 0:
            obs[0] = self.state * (self.grid_size**2 / float(self._total))
        obs[1, self.agent_pos[0], self.agent_pos[1]] = 1.0
        return obs

    def _get_info(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "imbalance": self._imbalance(),
            "std": float(self.state.std()),
            "agent_pos": tuple(self.agent_pos),
            "balanced": bool(self._check_equitable_distribution()),
            # False when the last action was a move into the edge of the grid
            "redistributed": self.redistributed,
        }

    def render(self):
        """ansi: the grid as text, agent in brackets; human: print it; rgb_array: (h, w, 3) image."""
        if self.render_mode is None:
            gym.logger.warn("render() called without a render_mode; pass render_mode when creating the env")
            return None
        if self.render_mode == "rgb_array":
            return self._render_frame()

        x, y = self.agent_pos
        lines = []
        for row in range(self.grid_size):
            cells = []
            for col in range(self.grid_size):
                value = int(self.state[row, col])
                cells.append(f"[{value:2}]" if (row, col) == (x, y) else f" {value:2} ")
            lines.append("".join(cells))
        text = "\n".join(lines)
        if self.render_mode == "ansi":
            return text
        print(f"\033c{text}\nstep {self.steps}  imbalance {self._imbalance():.1f}", flush=True)
        return None

    def _render_frame(self, cell: int = 48) -> np.ndarray:
        """Blue above the fair share, orange below, the agent outlined."""
        from PIL import Image, ImageDraw, ImageFont

        size = self.grid_size * cell
        image = Image.new("RGB", (size, size + 28), (250, 250, 248))
        draw = ImageDraw.Draw(image)
        # The size argument needs Pillow 10.1, the minimum in requirements.txt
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
        status = "balanced" if self._check_equitable_distribution() else f"imbalance {self._imbalance():.0f}"
        draw.text((6, size + 6), f"step {self.steps}   {status}", fill=(30, 30, 30), font=font)
        return np.asarray(image)
