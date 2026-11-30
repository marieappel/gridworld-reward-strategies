
from gymnasium_env.envs.grid_world import GridWorldEnv
import time

# Create the Gridworld with a visible window
env = GridWorldEnv(render_mode="human")

# Start a new episode
observation, info = env.reset()

# Show the starting position
print("Startposition:", observation[:2])
time.sleep(2)

# Execute action 1 (= up)
observation, reward, terminated, truncated, info = env.step(1)

# Show the new position
print("Position nach Aktion 'up':", observation[:2])
time.sleep(3)

# Close the window
env.close()
