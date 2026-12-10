
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from gymnasium_env.envs.grid_world import GridWorldEnv


# 1. Create the Gridworld with sparse rewards
env = GridWorldEnv(reward_mode="sparse")

# 2. Check compatibility with Stable-Baselines3
check_env(env)

# 3. Create the PPO agent
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    seed=42,
    verbose=1,
    device="cpu"
)

# 4. Train the PPO agent
model.learn(total_timesteps=10_240)

# 5. Save the trained model
model.save("ppo_gridworld_sparse")

# 6. Close the environment
env.close()

print("Training completed! Model saved.")
