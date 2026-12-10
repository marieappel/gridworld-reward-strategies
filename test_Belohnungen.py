
"""Tests for GridWorldEnv: finite horizon, sparse rewards, and PBRS.
Run from the project root: python test_environment.py
"""

from collections import deque
import numpy as np
from gymnasium_env.envs.grid_world import GridWorldEnv


def shortest_actions(env, start, target, switch_active=False):
    """Find a legal route using the same walls and door rules as the environment."""
    directions = {
        0: (1, 0),   # right
        1: (0, -1),  # up
        2: (-1, 0),  # left
        3: (0, 1),   # down
    }
    queue = deque([(tuple(start), [])])
    visited = {tuple(start)}

    while queue:
        position, actions = queue.popleft()

        if position == tuple(target):
            return actions

        for action, (dx, dy) in directions.items():
            nxt = (position[0] + dx, position[1] + dy)

            if not (0 <= nxt[0] < env.size and 0 <= nxt[1] < env.size):
                continue
            if nxt in env._wall_locations:
                continue
            if nxt == tuple(env._door_location) and not switch_active:
                continue

            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, actions + [action]))

    raise AssertionError(f"No legal path from {start} to {target}")


def test_time_limit(reward_mode):
    env = GridWorldEnv(reward_mode=reward_mode)

    try:
        obs, _ = env.reset()
        assert obs.tolist() == [0, 8, 0, 200]

        for step in range(1, 201):
            obs, reward, terminated, truncated, _ = env.step(2)

            assert obs[3] == 200 - step
            assert truncated is False
            assert terminated == (step == 200)
            assert np.isclose(reward, 0.0)

        assert obs.tolist() == [0, 8, 0, 0]

    finally:
        env.close()

    print(f"PASS: 200-step termination ({reward_mode})")


def test_switch_and_shaping(reward_mode):
    env = GridWorldEnv(reward_mode=reward_mode)

    try:
        obs, _ = env.reset()
        actions = shortest_actions(env, (0, 8), (1, 0))

        assert len(actions) < env.max_steps

        for i, action in enumerate(actions):
            obs, reward, terminated, truncated, _ = env.step(action)

            assert not terminated
            assert not truncated

            if i < len(actions) - 1:
                assert np.isclose(reward, 0.0)
            else:
                expected = 0.495 if reward_mode == "pbrs" else 0.0
                assert np.isclose(reward, expected)

        assert obs[0:3].tolist() == [1, 0, 1]

        obs, reward, terminated, truncated, _ = env.step(2)

        expected = -0.005 if reward_mode == "pbrs" else 0.0

        assert np.isclose(reward, expected)
        assert not terminated
        assert not truncated

    finally:
        env.close()

    print(f"PASS: switch and shaping rewards ({reward_mode})")


def test_goal_and_total_discounted_reward(reward_mode):
    env = GridWorldEnv(reward_mode=reward_mode)

    try:
        obs, _ = env.reset()

        first = shortest_actions(
            env, (0, 8), (1, 0), switch_active=False
        )
        second = shortest_actions(
            env, (1, 0), (7, 2), switch_active=True
        )

        actions = first + second
        assert len(actions) <= 200

        discounted_return = 0.0

        for t, action in enumerate(actions):
            obs, reward, terminated, truncated, _ = env.step(action)

            discounted_return += (env.gamma ** t) * reward

            assert not truncated
            assert terminated == (t == len(actions) - 1)

            if t == len(actions) - 1:
                expected = 0.5 if reward_mode == "pbrs" else 1.0
                assert np.isclose(reward, expected)

        assert obs[0:3].tolist() == [7, 2, 1]

        expected_return = env.gamma ** (len(actions) - 1)

        assert np.isclose(
            discounted_return, expected_return, atol=1e-10
        )

    finally:
        env.close()

    print(f"PASS: goal and discounted PBRS invariance ({reward_mode})")


def test_pbrs_timeout_after_switch():
    env = GridWorldEnv(reward_mode="pbrs")

    try:
        env.reset()

        actions = shortest_actions(env, (0, 8), (1, 0))
        rewards = []

        for action in actions:
            _, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)

        # Stay near the switch until the 200-step limit.
        for step in range(len(actions), 200):
            action = 2 if step % 2 == 0 else 0

            obs, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)

            assert terminated == (step == 199)
            assert truncated is False

        assert obs[3] == 0
        assert np.isclose(rewards[-1], -0.5)

        discounted_shaping = sum(
            env.gamma ** t * r for t, r in enumerate(rewards)
        )

        assert np.isclose(
            discounted_shaping, 0.0, atol=1e-10
        )

    finally:
        env.close()

    print("PASS: PBRS potential reset at 200-step termination")


if __name__ == "__main__":
    for mode in ("sparse", "pbrs"):
        test_time_limit(mode)
        test_switch_and_shaping(mode)
        test_goal_and_total_discounted_reward(mode)

    test_pbrs_timeout_after_switch()

    print("\nAll tests passed!")
