from enum import Enum
import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np


class Actions(Enum):
    right = 0
    up = 1
    left = 2
    down = 3


class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None,reward_mode="sparse"):
        self.size = 15  # The size of the square grid
        self.window_size = 700  # The size of the PyGame window
        self.max_steps = 300

        # Select the reward function
        if reward_mode not in ("sparse", "pbrs"):
            raise ValueError("reward_mode must be 'sparse' or 'pbrs'")

        self.reward_mode = reward_mode
        self.gamma = 0.99
        
        # Fixes Positions of the Target, the door and the Switch.
        self._target_location = np.array([12, 4])
        self._switch_location = np.array([3, 0])
        self._door_location = np.array([7, 7])

        # Wall positions
        self._wall_locations = [
            # Zentrale Wand mit Türöffnung bei (7, 7)
            *[(7, y) for y in range(15) if y != 7],

            # Hindernisse links oben
            (2, 0), (4, 0),
            (2, 1), (4, 1),
            (1, 2), (2, 2), (4, 2),

            # Hindernisse links mittig
            (1, 4), (2, 4), (3, 4), (4, 4),
            (4, 5),
            (2, 6), (3, 6), (4, 6),
            (2, 7),
            (2, 8), (3, 8), (4, 8),
            (4, 9),

            # Hindernisse links unten
            (4, 11), (5, 11), (6, 11),
            (2, 12), (3, 12), (4, 12),

            # Hindernisse rechts oben
            (13, 1),
            (11, 2), (12, 2), (13, 2),
            (11, 3), (11, 4),
            (11, 5), (12, 5), (13, 5),

            # Hindernisse rechts mittig
            (10, 7), (11, 7), (12, 7), (13, 7),
            (10, 8), (13, 8),
            (10, 9),

            # Hindernisse rechts unten
            (10, 10),
            (10, 11), (11, 11), (12, 11), (13, 11),
            (13, 12),
            (11, 13), (12, 13), (13, 13),
        ]

        # Observations are dictionaries with the agent's and the target's location.
        # Each location is encoded as an element of {0, ..., `size`}^2,
        # i.e. MultiDiscrete([size, size]).
        self.observation_space = spaces.MultiDiscrete(
            [15, 15, 2, self.max_steps + 1]
        )

        # We have 4 actions, corresponding to "right", "up", "left", "down", "right"
        self.action_space = spaces.Discrete(4)

        """
        The following dictionary maps abstract actions from `self.action_space` to 
        the direction we will walk in if that action is taken.
        i.e. 0 corresponds to "right", 1 to "up" etc.
        """
        self._action_to_direction = {
            Actions.right.value: np.array([1, 0]),
            Actions.up.value: np.array([0, -1]),
            Actions.left.value: np.array([-1, 0]),
            Actions.down.value: np.array([0, 1]),
        }

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        """
        If human-rendering is used, `self.window` will be a reference
        to the window that we draw to. `self.clock` will be a clock that is used
        to ensure that the environment is rendered at the correct framerate in
        human-mode. They will remain `None` until human-mode is used for the
        first time.
        """
        self.window = None
        self.clock = None

    def _get_obs(self):
        return np.array([
            self._agent_location[0],
            self._agent_location[1],
            int(self._switch_activated),
            self._remaining_steps
        ], dtype=np.int64)

    def _get_info(self):
        return {}

    def _potential(self, switch_activated, episode_ended):
        if switch_activated and not episode_ended:
            return 0.5
        return 0.0

    def reset(self, seed=None, options=None):
        # We need the following line to seed self.np_random
        super().reset(seed=seed)

        # Agent starts at the bottom-left corner
        self._agent_location = np.array([0, 14])

        # Switch is initially not activated
        self._switch_activated = False

        #sorgt dafür, dass der Agent zu Beginn jeder neuen Episode wieder die volle Anzahl an Schritten zur Verfügung hat.
        self._remaining_steps = self.max_steps

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(self, action):
        # Calculate the old potential only for PBRS
        if self.reward_mode == "pbrs":
            old_potential = self._potential(
                self._switch_activated,
                False
            )

        # Determine the direction of the selected action
        direction = self._action_to_direction[action]

        # Calculate the proposed new position
        new_location = self._agent_location + direction

        # Check whether the new position is inside the grid
        inside_grid = (
            0 <= new_location[0] < self.size
            and 0 <= new_location[1] < self.size
        )

        if inside_grid:
            position = tuple(new_location)

            # Check whether the new position is a wall
            is_wall = position in self._wall_locations

            # Check whether the door is closed
            is_closed_door = (
                np.array_equal(new_location, self._door_location)
                and not self._switch_activated
            )

            # Move only if the position is accessible
            if not is_wall and not is_closed_door:
                self._agent_location = new_location

        # Activate the switch when the agent reaches it
        if np.array_equal(self._agent_location, self._switch_location):
            self._switch_activated = True

        # Reduce the remaining number of steps
        self._remaining_steps -= 1

        # Check whether the goal has been reached
        goal_reached = np.array_equal(
            self._agent_location, self._target_location
        )

        # End the episode if the goal is reached or the 200 steps are used up
        terminated = goal_reached or self._remaining_steps == 0

        # No external time limit is used
        truncated = False

        # Original Sparse reward: +1 only for reaching the goal
        reward = 1 if goal_reached else 0

        # Add potential-based reward shaping
        if self.reward_mode == "pbrs":
            new_potential = self._potential(
                self._switch_activated,
                terminated
            )

            shaping_reward = (
                self.gamma * new_potential - old_potential
            )

            reward += shaping_reward

        # Get the new observation and additional information
        observation = self._get_obs()
        info = self._get_info()

        # Record whether the agent reached the goal
        info["is_success"] = bool(goal_reached)

        # Render the environment if requested
        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, truncated, info 

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((45, 45, 50))  # Fill the canvas with a dark background color
        pix_square_size = (
            self.window_size / self.size
        )  # The size of a single grid square in pixels

        # Draw the walls
        for wall in self._wall_locations:
            pygame.draw.rect(
                canvas,
                (110, 110, 110),
                pygame.Rect(
                    pix_square_size * np.array(wall),
                    (pix_square_size, pix_square_size),
                ),
            )


        # Draw switch
        x, y = (self._switch_location * pix_square_size).astype(int)
        s = int(pix_square_size)

        # Dunkles Bedienfeld
        pygame.draw.rect(canvas, (50, 60, 75),
                        (x + 6, y + 6, s - 12, s - 12),
                        border_radius=8)

        # Metallischer Rahmen
        pygame.draw.rect(canvas, (160, 175, 190),
                        (x + 6, y + 6, s - 12, s - 12),
                        width=3, border_radius=8)

        # Schalterknopf
        farbe = (0, 230, 120) if self._switch_activated else (255, 200, 0)

        pygame.draw.circle(canvas, farbe,
                        (x + s // 2, y + s // 2), int(s * 0.22))

        # Draw door
        x, y = (self._door_location * pix_square_size).astype(int)
        s = int(pix_square_size)

        # Silberner Türrahmen
        pygame.draw.rect(canvas, (160, 175, 190),
                        (x + 3, y + 3, s - 6, s - 6),
                        border_radius=5)

        if not self._switch_activated:
            # Geschlossene braune Tür
            pygame.draw.rect(canvas, (120, 70, 40),
                            (x + 8, y + 8, s - 16, s - 16))

            # Türspalt in der Mitte
            pygame.draw.line(canvas, (180, 140, 110),
                            (x + s // 2, y + 8),
                            (x + s // 2, y + s - 8), 2)

            # Zwei horizontale Türgriffe
            pygame.draw.line(canvas, (180, 140, 110),
                            (x + 12, y + s // 2),
                            (x + 22, y + s // 2), 3)

            pygame.draw.line(canvas, (180, 140, 110),
                            (x + s - 22, y + s // 2),
                            (x + s - 12, y + s // 2), 3)

        else:
            # Offene Tür: dunkler Durchgang
            pygame.draw.rect(canvas, (45, 45, 50),
                            (x + 8, y + 8, s - 16, s - 16))

            # Geöffnete Türflügel an den Seiten
            pygame.draw.rect(canvas, (120, 70, 40),
                            (x + 8, y + 8, 4, s - 16))

            pygame.draw.rect(canvas, (120, 70, 40),
                            (x + s - 12, y + 8, 4, s - 16))

        # First we draw the target
        # Zielposition
        x, y = (self._target_location * pix_square_size).astype(int)
        s = int(pix_square_size)

        # Dunkle Zielplattform
        pygame.draw.rect(canvas, (30, 100, 70),
                        (x + 5, y + 5, s - 10, s - 10),
                        border_radius=8)

        # Leuchtender grüner Rahmen
        pygame.draw.rect(canvas, (0, 255, 140),
                        (x + 5, y + 5, s - 10, s - 10),
                        width=3, border_radius=8)

        # Zielflagge
        mitte_x = x + s // 2
        mitte_y = y + s // 2

        # Fahnenmast
        pygame.draw.line(canvas, (255, 230, 80),
                        (mitte_x - 6, mitte_y - 12),
                        (mitte_x - 6, mitte_y + 12), 2)

        # Fahne
        pygame.draw.polygon(canvas, (255, 230, 80), [
            (mitte_x - 6, mitte_y - 12),
            (mitte_x + 10, mitte_y - 7),
            (mitte_x - 6, mitte_y - 2)
        ])

        # Agent als Roboter
        center = ((self._agent_location + 0.5) * pix_square_size).astype(int)
        x, y = center

        # Roboter insgesamt 3 Pixel nach unten verschieben
        y += 3

        # Roboterkopf
        pygame.draw.rect(
            canvas, (80, 190, 255),
            pygame.Rect(x - 15, y - 12, 30, 26),
            border_radius=6
        )

        # Dunkles Visier
        pygame.draw.rect(
            canvas, (30, 45, 65),
            pygame.Rect(x - 12, y - 8, 24, 15),
            border_radius=4
        )

        # Leuchtende Augen
        pygame.draw.circle(canvas, (0, 255, 255), (x - 6, y - 1), 3)
        pygame.draw.circle(canvas, (0, 255, 255), (x + 6, y - 1), 3)

        # Mund
        pygame.draw.line(
            canvas, (30, 45, 65),
            (x - 5, y + 10), (x + 5, y + 10), 2
        )

        # Antenne
        pygame.draw.line(
            canvas, (180, 220, 240),
            (x, y - 12), (x, y - 18), 2
        )
        pygame.draw.circle(canvas, (255, 210, 60), (x, y - 18), 3)

        # Finally, add some gridlines
        for x in range(self.size + 1):
            pygame.draw.line(
                canvas,
                0,
                (0, pix_square_size * x),
                (self.window_size, pix_square_size * x),
                width=3,
            )
            pygame.draw.line(
                canvas,
                0,
                (pix_square_size * x, 0),
                (pix_square_size * x, self.window_size),
                width=3,
            )

        if self.render_mode == "human":
            # The following line copies our drawings from `canvas` to the visible window
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

            # We need to ensure that human-rendering occurs at the predefined framerate.
            # The following line will automatically add a delay to
            # keep the framerate stable.
            self.clock.tick(self.metadata["render_fps"])
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
