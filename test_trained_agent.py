
from stable_baselines3 import PPO
from gymnasium_env.envs.grid_world import GridWorldEnv

# Create the Gridworld
env = GridWorldEnv(
    render_mode="human",
    reward_mode="sparse"
)

# Load the trained agent
model = PPO.load("ppo_gridworld_sparse")

# Test the agent for 3 episodes
for episode in range(3):
    obs, info = env.reset()
    terminated = False
    truncated = False
    step_count = 0
    total_reward = 0

    print(f"\n--- Episode {episode + 1} ---")

    while not terminated and not truncated:
        # Select an action using the trained policy
        action, _ = model.predict(obs, deterministic=True)

        # Execute the action in the Gridworld
        obs, reward, terminated, truncated, info = env.step(
            int(action)
        )

        step_count += 1
        total_reward += reward

        print(
            f"Step: {step_count}, "
            f"Action: {int(action)}, "
            f"Observation: {obs}, "
            f"Reward: {reward}, "
            f"Terminated: {terminated}, "
            f"Truncated: {truncated}"
        )

    print(f"Episode finished after {step_count} steps.")
    print(f"Total reward: {total_reward}")

env.close()
