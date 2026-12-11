"""Hand-written policies; like an SB3 model they read only the observation and return (action, None)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from allocate.env import DOWN, LEFT, REDISTRIBUTE, RIGHT, UP, split_evenly


def _decode(obs: np.ndarray, resources: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Units per school and the agent's position; the observation holds resources in fair shares."""
    units_per_share = resources / obs[0].size
    counts = np.rint(np.asarray(obs[0], dtype=np.float64) * units_per_share).astype(np.int64)
    x, y = np.argwhere(obs[1] > 0.5)[0]
    return counts, (int(x), int(y))


def _step_towards(pos: tuple[int, int], target: tuple[int, int]) -> int:
    """Rows first on ties."""
    dx, dy = target[0] - pos[0], target[1] - pos[1]
    if abs(dx) >= abs(dy) and dx != 0:
        return DOWN if dx > 0 else UP
    if dy != 0:
        return RIGHT if dy > 0 else LEFT
    return REDISTRIBUTE


class RandomPolicy:
    name = "random"

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def predict(self, obs, deterministic: bool = True):
        return int(self.rng.integers(5)), None


class EvenSplitPolicy:
    """Sweeps the grid row by row in a snake pattern."""

    name = "even_split"

    def __init__(self, grid_size: int = 5, resources: int = 50):
        self.grid_size = grid_size
        self.resources = resources
        self.path = []
        for row in range(grid_size):
            cols = range(grid_size) if row % 2 == 0 else range(grid_size - 1, -1, -1)
            self.path.extend((row, col) for col in cols)
        self.direction = 1

    def reset(self) -> None:
        self.direction = 1

    def predict(self, obs, deterministic: bool = True):
        _, pos = _decode(obs, self.resources)
        index = self.path.index(pos)
        if not 0 <= index + self.direction < len(self.path):
            # Reached one end of the sweep: turn around
            self.direction = -self.direction
        target = self.path[index + self.direction]
        return _step_towards(pos, target), None


def _spread(counts: np.ndarray) -> int:
    """The imbalance times the number of schools, in whole numbers, so ties compare exactly."""
    total = int(counts.sum())
    scaled = counts.astype(np.int64) * counts.size
    return int(np.abs(scaled - total).sum())


class NeediestFirstPolicy:
    """
    Takes the action that lowers the imbalance most. When none helps, walks toward the poorest school
    if standing on a spare unit, otherwise toward the richest one to pick resources up. With a fractional
    fair share it keeps the same goal until it gets there, so it can't flip back and forth.
    """

    name = "neediest_first"

    def __init__(self, grid_size: int = 5, resources: int = 50):
        self.grid_size = grid_size
        self.resources = resources
        self.goal = None

    def reset(self) -> None:
        self.goal = None

    def _target(self, counts: np.ndarray, pos: tuple[int, int], value: int) -> tuple[int, int]:
        """The school holding `value` that is nearest to `pos`; the first in row order on ties."""
        candidates = [tuple(int(v) for v in c) for c in np.argwhere(counts == value)]
        return min(candidates, key=lambda c: (abs(c[0] - pos[0]) + abs(c[1] - pos[1]), c))

    def _best_action(self, counts: np.ndarray, pos: tuple[int, int]) -> Optional[int]:
        """The action that lowers the imbalance most, or None when no action lowers it."""
        before = _spread(counts)
        moves = {
            UP: (pos[0] - 1, pos[1]),
            DOWN: (pos[0] + 1, pos[1]),
            LEFT: (pos[0], pos[1] - 1),
            RIGHT: (pos[0], pos[1] + 1),
            REDISTRIBUTE: pos,
        }
        best_action, best_gain = None, 0
        for action, new_pos in moves.items():
            if not (0 <= new_pos[0] < self.grid_size and 0 <= new_pos[1] < self.grid_size):
                continue
            gain = before - _spread(split_evenly(counts, new_pos))
            if gain > best_gain:
                best_action, best_gain = action, gain
        return best_action

    def _choose_goal(self, counts: np.ndarray, pos: tuple[int, int]) -> tuple[int, int]:
        """The poorest school when standing on a spare unit, otherwise the richest one."""
        upper_share = np.ceil(float(counts.mean()))
        # Units above the fair share rounded up are spare; once no school is above it, a school at it has one too
        if counts.max() > upper_share:
            spare_above = upper_share
        else:
            spare_above = upper_share - 1
        if counts[pos] > spare_above:
            return self._target(counts, pos, counts.min())
        return self._target(counts, pos, counts.max())

    def predict(self, obs, deterministic: bool = True):
        counts, pos = _decode(obs, self.resources)
        action = self._best_action(counts, pos)
        if action is not None:
            self.goal = None
            return action, None

        # Nothing helps right now: carry a spare unit to the neediest school, or fetch one
        fair = float(counts.mean())
        if self.goal is None or self.goal == pos or fair.is_integer():
            self.goal = self._choose_goal(counts, pos)
        return _step_towards(pos, self.goal), None
