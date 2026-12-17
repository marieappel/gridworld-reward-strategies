from stable_baselines3.common.env_checker import check_env
from gymnasium_env.envs.grid_world import GridWorldEnv

for mode in ["sparse", "pbrs"]:
    print(f"Prüfe {mode} ...")

    env = GridWorldEnv(reward_mode=mode)
    try:
        check_env(env, warn=True)
        print(f"{mode}: Prüfung bestanden!")
    finally:
        env.close()