"""Allocate.ai: a reinforcement-learning environment for balancing resources across schools."""

from __future__ import annotations

from gymnasium.envs.registration import register

from allocate.env import ResourceAllocationEnv

__version__ = "1.0.0"
__all__ = ["ResourceAllocationEnv", "__version__"]

# Lets `gymnasium.make("allocate/ResourceAllocation-v0")` build the environment
register(id="allocate/ResourceAllocation-v0", entry_point="allocate.env:ResourceAllocationEnv")
