from gymnasium_env.envs.grid_world import GridWorldEnv
import pygame

env = GridWorldEnv(render_mode="human")
env.reset()

running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.KEYDOWN:
            keys = {
                pygame.K_RIGHT: 0,
                pygame.K_UP: 1,
                pygame.K_LEFT: 2,
                pygame.K_DOWN: 3,
            }

            if event.key in keys:
                _, _, terminated, truncated, _ = env.step(
                    keys[event.key]
                )

                if terminated or truncated:
                    env.reset()

env.close()