
import numpy as np
from collections import deque
from gymnasium.utils.env_checker import check_env
from gymnasium_env.envs.grid_world import GridWorldEnv


# 1. Gymnasium-Schnittstelle
print("Test 1: Gymnasium interface")

env = GridWorldEnv(reward_mode="sparse")
check_env(env)

print("PASSED: Gymnasium interface")


# 2. Anfangszustand
print("\nTest 2: Initial state")

obs, info = env.reset()

print("Tatsächliche Beobachtung:", obs)
print("Maximale Schritte:", env.max_steps)

assert np.array_equal(obs, [0, 14, 0, 300])
assert env.observation_space.contains(obs)

print("PASSED: Initial state")


# 3. Bewegung
print("\nTest 3: Movement")

obs, reward, terminated, truncated, info = env.step(1)

assert np.array_equal(obs[:2], [0, 13])
assert obs[3] == env.max_steps - 1
assert reward == 0
assert not terminated
assert not truncated

print("PASSED: Movement")


# 4. Spielfeldgrenze
print("\nTest 4: Grid boundary")

env.reset()
obs, reward, terminated, truncated, info = env.step(2)

assert np.array_equal(obs[:2], [0, 14])
assert obs[3] == env.max_steps - 1

print("PASSED: Grid boundary")


# 5. Hindernis
print("\nTest 5: Wall collision")

env.reset()
env._agent_location = np.array([6, 6])

obs, reward, terminated, truncated, info = env.step(0)

assert np.array_equal(obs[:2], [6, 6])

print("PASSED: Wall collision")


# 6. Geschlossene Tür
print("\nTest 6: Closed door")

env.reset()
env._agent_location = np.array([6, 7])

obs, reward, terminated, truncated, info = env.step(0)

assert np.array_equal(obs[:2], [6, 7])
assert obs[2] == 0

print("PASSED: Closed door")


# 7. Schalter aktivieren
print("\nTest 7: Switch activation")

env.reset()
env._agent_location = np.array([3, 1])

obs, reward, terminated, truncated, info = env.step(1)

assert np.array_equal(obs[:2], [3, 0])
assert obs[2] == 1
assert env._switch_activated
assert reward == 0

print("PASSED: Switch activation")


# 8. Geöffnete Tür passieren
print("\nTest 8: Open door")

env.reset()
env._agent_location = np.array([6, 7])
env._switch_activated = True

obs, reward, terminated, truncated, info = env.step(0)

assert np.array_equal(obs[:2], [7, 7])
assert obs[2] == 1

# Auch die andere Seite der Tür muss erreichbar sein.
obs, reward, terminated, truncated, info = env.step(0)

assert np.array_equal(obs[:2], [8, 7])

print("PASSED: Open door")


# 9. Ziel und Sparse Reward
print("\nTest 9: Goal and reward")

env.reset()
env._agent_location = np.array([12, 3])
env._switch_activated = True

obs, reward, terminated, truncated, info = env.step(3)

assert np.array_equal(obs[:2], [12, 4])
assert reward == 1
assert terminated
assert not truncated
assert info["is_success"]

print("PASSED: Goal and reward")


# 10. Zeitlimit
print("\nTest 10: Time limit")

env.reset()

for i in range(env.max_steps):
    obs, reward, terminated, truncated, info = env.step(2)

assert np.array_equal(obs[:2], [0, 14])
assert obs[3] == 0
assert reward == 0
assert terminated
assert not truncated
assert not info["is_success"]

print("PASSED: Time limit")


# 11. Vollständigen Lösungsweg prüfen
print("\nTest 11: Complete task")

env.reset()

# Aktionen:
# 0 = rechts, 1 = oben, 2 = links, 3 = unten
directions = {
    0: (1, 0),
    1: (0, -1),
    2: (-1, 0),
    3: (0, 1),
}

start = (0, 14, False)
target = (12, 4)

walls = {tuple(wall) for wall in env._wall_locations}
switch = tuple(env._switch_location)
door = tuple(env._door_location)

# Breitensuche: einen gültigen Weg durch die Umgebung finden.
queue = deque([(start, [])])
visited = {start}
solution = None

while queue:
    (x, y, activated), actions = queue.popleft()

    if (x, y) == target and activated:
        solution = actions
        break

    for action, (dx, dy) in directions.items():
        nx, ny = x + dx, y + dy

        if not (0 <= nx < env.size and 0 <= ny < env.size):
            continue

        if (nx, ny) in walls:
            continue

        if (nx, ny) == door and not activated:
            continue

        new_activated = activated or (nx, ny) == switch
        state = (nx, ny, new_activated)

        if state not in visited:
            visited.add(state)
            queue.append((state, actions + [action]))

assert solution is not None, "Kein gültiger Lösungsweg gefunden!"
assert len(solution) <= env.max_steps, "Lösungsweg ist zu lang!"

# Den gefundenen Weg tatsächlich mit env.step() ausführen.
obs, info = env.reset()
switch_reached = False
door_passed = False

for action in solution:
    obs, reward, terminated, truncated, info = env.step(action)

    if obs[2] == 1:
        switch_reached = True

    if np.array_equal(obs[:2], door):
        door_passed = True

assert switch_reached, "Schalter wurde nicht aktiviert!"
assert door_passed, "Tür wurde nicht passiert!"
assert np.array_equal(obs[:2], target)
assert reward == 1
assert terminated
assert info["is_success"]

print(f"PASSED: Complete task ({len(solution)} steps)")
print("Schalter aktiviert, Tür passiert, Ziel erreicht!")


env.close()

print("\nAll 11 tests passed!")
