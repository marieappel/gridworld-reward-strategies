
from gymnasium_env.envs.grid_world import GridWorldEnv

# 1. Gridworld mit sichtbarem Fenster erstellen
env = GridWorldEnv(render_mode="human")

# 2. Eine neue Episode starten
observation, info = env.reset()

# 3. Den Agenten 100 zufällige Schritte ausführen lassen
for i in range(100):

    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)

    # Falls das Ziel erreicht wurde, neue Episode starten
    if terminated or truncated:
        observation, info = env.reset()

# 4. Fenster am Ende schließen
env.close()
