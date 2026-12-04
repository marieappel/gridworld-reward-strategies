
import numpy as np
from gymnasium.utils.env_checker import check_env
from gymnasium_env.envs.grid_world import GridWorldEnv


# 1. Check the Gymnasium interface
print("Test 1: Gymnasium interface")

env = GridWorldEnv()
check_env(env)
env.close()

print("PASSED: Gymnasium interface")


# 2. Check the initial state
print("\nTest 2: Initial state")

env = GridWorldEnv()
observation, info = env.reset()

assert np.array_equal(observation, [0, 8, 0, 200])
assert env.observation_space.contains(observation)

print("PASSED: Initial state")


# 3. Check movement
print("\nTest 3: Movement")

observation, reward, terminated, truncated, info = env.step(1)

assert np.array_equal(observation[:2], [0, 7])
assert observation[3] == 199
assert reward == 0
assert not terminated
assert not truncated

print("PASSED: Movement")


# 4. Check the grid boundary
print("\nTest 4: Grid boundary")

env.reset()
observation, reward, terminated, truncated, info = env.step(2)

assert np.array_equal(observation[:2], [0, 8])
assert observation[3] == 199

print("PASSED: Grid boundary")


# 5. Check wall collision
print("\nTest 5: Wall collision")

env.reset()
env._agent_location = np.array([3, 8])

observation, reward, terminated, truncated, info = env.step(0)

assert np.array_equal(observation[:2], [3, 8])

print("PASSED: Wall collision")


# 6. Check the closed door
print("\nTest 6: Closed door")

env.reset()
env._agent_location = np.array([3, 4])

observation, reward, terminated, truncated, info = env.step(0)

assert np.array_equal(observation[:2], [3, 4])
assert observation[2] == 0

print("PASSED: Closed door")


# 7. Check switch activation
print("\nTest 7: Switch activation")

env.reset()
env._agent_location = np.array([0, 0])

observation, reward, terminated, truncated, info = env.step(0)

assert np.array_equal(observation[:2], [1, 0])
assert observation[2] == 1

print("PASSED: Switch activation")


# 8. Check the open door
print("\nTest 8: Open door")

env.reset()
env._agent_location = np.array([3, 4])
env._switch_activated = True

observation, reward, terminated, truncated, info = env.step(0)

assert np.array_equal(observation[:2], [4, 4])
assert observation[2] == 1

print("PASSED: Open door")


# 9. Check goal and sparse reward
print("\nTest 9: Goal and reward")

env.reset()
env._agent_location = np.array([7, 1])

observation, reward, terminated, truncated, info = env.step(3)

assert np.array_equal(observation[:2], [7, 2])
assert reward == 1
assert terminated
assert not truncated

print("PASSED: Goal and reward")


# 10. Check the time limit
print("\nTest 10: Time limit")

env.reset()

for i in range(200):
    observation, reward, terminated, truncated, info = env.step(2)

assert np.array_equal(observation[:2], [0, 8])
assert observation[3] == 0
assert reward == 0
assert not terminated
assert truncated

print("PASSED: Time limit")


env.close()

print("\nAll 10 tests passed!")
