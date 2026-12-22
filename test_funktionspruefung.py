"""Functional tests for GridWorldEnv (rules and reward functions).

Run from the project root: python3 test_funktionspruefung.py
"""

import numpy as np
from stable_baselines3.common.env_checker import check_env

from gymnasium_env.envs.grid_world import GridWorldEnv

RIGHT, UP, LEFT, DOWN = 0, 1, 2, 3

# Fixed route from the start (4, 10) via the switch (2, 9) and the door (5, 6) to the target (9, 3)
PATH = [
    UP, UP, UP, LEFT, LEFT, DOWN, DOWN,             # start -> switch
    UP, UP, RIGHT, RIGHT, UP,                       # switch -> in front of the door
    RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT,       # through the door
    UP, UP, UP, LEFT,                               # -> target
]


def test_interface():
    """The environment satisfies the Gymnasium / Stable-Baselines3 interface."""
    check_env(GridWorldEnv(), warn=True)


def test_reset():
    """reset() returns the defined start state."""
    env = GridWorldEnv()
    obs, _ = env.reset(seed=0)
    assert list(obs) == [4, 10, 0, 250]


def test_walls_and_border():
    """Walls and the grid border block the agent."""
    env = GridWorldEnv()
    env.reset(seed=0)
    obs, *_ = env.step(LEFT)   # (3, 10) is a wall
    assert list(obs[:2]) == [4, 10]
    obs, *_ = env.step(DOWN)   # y = 11 is outside the grid
    assert list(obs[:2]) == [4, 10]


def test_door():
    """The door is closed before and open after the switch is activated."""
    env = GridWorldEnv()
    env.reset(seed=0)
    env._agent_location = np.array([4, 5])
    obs, *_ = env.step(RIGHT)
    assert list(obs[:2]) == [4, 5], "closed door must block the agent"

    env._switch_activated = True
    obs, *_ = env.step(RIGHT)
    assert list(obs[:2]) == [5, 5], "open door must be passable"


def test_sparse_reward():
    """Sparse: reward 0 on every step (also at the switch), +1 only at the target."""
    env = GridWorldEnv(reward_mode="sparse")
    env.reset(seed=0)

    for i, action in enumerate(PATH):
        obs, reward, terminated, truncated, info = env.step(action)
        last = i == len(PATH) - 1
        assert reward == (1 if last else 0)
        assert terminated == last
        assert not truncated
    assert info["is_success"]
    assert info["switch_activated"]


def test_pbrs_reward():
    """PBRS: F = gamma * phi(s') - phi(s), with phi = 0.5 after the switch and 0 at the end."""
    env = GridWorldEnv(reward_mode="pbrs")
    env.reset(seed=0)

    switch_was_active = False
    for i, action in enumerate(PATH):
        obs, reward, terminated, _, info = env.step(action)
        if i == len(PATH) - 1:
            expected = 1 + (0 - 0.5)           # target reached: +0.5
        elif obs[2] and not switch_was_active:
            expected = 0.99 * 0.5 - 0          # switch activated: +0.495
        elif obs[2]:
            expected = 0.99 * 0.5 - 0.5        # step with active switch: -0.005
        else:
            expected = 0.0                     # step before the switch
        assert np.isclose(reward, expected), f"step {i}: {reward} != {expected}"
        switch_was_active = bool(obs[2])
    assert info["is_success"]


def test_step_limit():
    """After 250 steps the episode ends without success and without reward."""
    for mode in ("sparse", "pbrs"):
        env = GridWorldEnv(reward_mode=mode)
        env.reset(seed=0)
        for step in range(1, 251):
            _, reward, terminated, _, info = env.step(LEFT)  # stays in place
            assert reward == 0
            assert terminated == (step == 250)
        assert not info["is_success"]


if __name__ == "__main__":
    tests = [test_interface, test_reset, test_walls_and_border, test_door,
             test_sparse_reward, test_pbrs_reward, test_step_limit]
    for test in tests:
        test()
        print(f"OK  {test.__name__}: {test.__doc__.splitlines()[0]}")
    print(f"\nAlle {len(tests)} Tests bestanden.")
