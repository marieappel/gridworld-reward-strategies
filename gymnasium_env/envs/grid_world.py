from enum import Enum
import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np


class Actions(Enum):
    """Discrete actions the agent can take to solve the Navigation task."""
    right = 0
    up = 1
    left = 2
    down = 3


class GridWorldEnv(gym.Env):
    """
    11x11 grid world:

    The grid is divided by a central wall. The only passage is a door,
    which is closed at the start of each episode. The agent must first
    reach the switch to open the door and can then pass through it
    to reach the target.

    Two reward modes are supported:
        - "sparse": +1 only when the target is reached, 0 otherwise.
        - "pbrs":   sparse reward plus potential-based reward shaping
                    (Ng et al., 1999) that rewards activating the switch.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None,reward_mode="sparse"):
        self.size = 11          # Width and height of the square grid (cells)
        self.window_size = 700  # Width and height of the PyGame window (pixels)
        self.max_steps = 250    # Maximum number of steps per episode

        # Validate and store the selected reward function
        if reward_mode not in ("sparse", "pbrs"):
            raise ValueError("reward_mode must be 'sparse' or 'pbrs'")

        self.reward_mode = reward_mode
        self.gamma = 0.99  # Discount factor used for the shaping term.

        # Fixed positions of the target, the switch and the door
        self._target_location = np.array([9, 3])
        self._switch_location = np.array([2, 9])
        self._door_locations =  [(5, 4), (5, 5), (5, 6)]  # Door cells: blocked while the door is closed

        # Wall cells the agent cannot enter
        self._wall_locations = [
            # Central dividing wall with gap at y = 4, 5, 6 for the door
            *[(5, y) for y in range(self.size) if y not in (4, 5, 6)],

            # Obstacles top left
            (0, 2), (1, 2), (2, 2),

            # Obstacles bottom left
            (3, 10), (3, 9), (3, 8),

            # Obstacles top right
            (7, 1), (8, 1),
            (8, 2), (8, 3),
            (8, 4), (9, 4),

            # Obstacles bottom right
            (8, 8), (9, 8), (10, 8),
            (8, 9),
        ]

        # Observation: [agent_x, agent_y, switch_activated, remaining_steps]
        #   agent_x, agent_y   ∈ {0, ..., size - 1}
        #   switch_activated   ∈ {0, 1}
        #   remaining_steps    ∈ {0, ..., max_steps}
        self.observation_space = spaces.MultiDiscrete(
            [self.size, self.size, 2, self.max_steps + 1]
        )

        # 4 discrete actions: right, up, left, down
        self.action_space = spaces.Discrete(4)

        """
        Maps the abstract actions from self.action_space to the direction.
        x increases to the right, y increases downwards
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
        If human rendering is used, self.window is a reference to the window
        we draw to and self.clock keeps the rendering at the correct frame rate.
        Both stay None until human mode is used for the first time.
        """
        self.window = None
        self.clock = None

    def _get_obs(self):
        """Return the current observation as an integer vector."""
        return np.array([
            self._agent_location[0],
            self._agent_location[1],
            int(self._switch_activated),
            self._remaining_steps
        ], dtype=np.int64)

    def _get_info(self):
        """Return additional information, which is further populated within the step method"""
        return {}

    def _potential(self, switch_activated, episode_ended):
        """
        Potential function Φ(s) for potential-based reward shaping.

        Returns 0.5 once the switch has been activated, 0 otherwise.
        For terminal states the potential is set to 0 so that the
        shaping does not change the optimal policy.
        """
        if switch_activated and not episode_ended:
            return 0.5
        return 0.0

    def reset(self, seed=None, options=None):
        """Reset the environment to the initial state of a new episode."""
        # Seed self.np_random (required by Gymnasium)
        super().reset(seed=seed)

        # Agent always starts at the same fixed position: bottom left area
        self._agent_location = np.array([4, 10])

        # Switch is not activated at the start, so the door is closed
        self._switch_activated = False

        # Give the agent the full step budget for the new episode
        self._remaining_steps = self.max_steps

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(self, action):
        """
        Execute one action and return => observation, reward, terminated, truncated, info
        """
        # Store the potential of the current state: only needed for Pbrs
        if self.reward_mode == "pbrs":
            old_potential = self._potential(
                self._switch_activated,
                False
            )

        # Translate the action into a movement direction
        direction = self._action_to_direction[action]

        # Compute the proposed new position
        new_location = self._agent_location + direction

        # Check whether the new position lies inside the grid
        inside_grid = (
            0 <= new_location[0] < self.size
            and 0 <= new_location[1] < self.size
        )

        if inside_grid:
            position = tuple(new_location)

            # Check whether the new position is a wall
            is_wall = position in self._wall_locations

            # Check whether the new position is part of the door while it is closed
            is_closed_door = (
                tuple(new_location) in self._door_locations
                and not self._switch_activated
            )

            # Move only if the cell is accessible, otherwise the agent stays in place
            if not is_wall and not is_closed_door:
                self._agent_location = new_location

        # Activate the switch and thereby open the door, when the agent stands on it
        if np.array_equal(self._agent_location, self._switch_location):
            self._switch_activated = True

        # Reduce the step budget by one, since the agent has taken an action
        self._remaining_steps -= 1

        # Check whether the target has been reached
        goal_reached = np.array_equal(
            self._agent_location, self._target_location
        )

        # End the episode if the target is reached or the step budget is used up
        terminated = goal_reached or self._remaining_steps == 0

        # No external time limit is used: the step limit is handled via terminated
        truncated = False

        # Sparse base reward: +1 only for reaching the target
        reward = 1 if goal_reached else 0

        # Add potential-based shaping: F = γ·Φ(s') − Φ(s)
        if self.reward_mode == "pbrs":
            new_potential = self._potential(
                self._switch_activated,
                terminated
            )

            shaping_reward = (
                self.gamma * new_potential - old_potential
            )

            reward += shaping_reward

        # Build the new observation and info dictionary
        observation = self._get_obs()
        info = self._get_info()

        # Additional information for evaluation and logging purposes
        info["is_success"] = bool(goal_reached)
        info["switch_activated"] = bool(self._switch_activated)

        # Render the new state if human mode is active
        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, truncated, info 

    def render(self):
        """Return an RGB image of the current state when using "rgb_array" mode."""
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self):
        """Draw the current state of the environment with PyGame."""
        # create the window and clock on first use in human mode
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((45, 45, 50))  # Dark background color for the grid
        pix_square_size = (
            self.window_size / self.size
        )  # Size of a single grid cell in pixels

        # representation of the walls
        for wall in self._wall_locations:
            pygame.draw.rect(
                canvas,
                (110, 110, 110),
                pygame.Rect(
                    pix_square_size * np.array(wall),
                    (pix_square_size, pix_square_size),
                ),
            )


        # Switch
        x, y = (self._switch_location * pix_square_size).astype(int)
        s = int(pix_square_size)

        # Dark control panel
        pygame.draw.rect(canvas, (50, 60, 75),
                        (x + 6, y + 6, s - 12, s - 12),
                        border_radius=8)

        # Metallic frame
        pygame.draw.rect(canvas, (160, 175, 190),
                        (x + 6, y + 6, s - 12, s - 12),
                        width=3, border_radius=8)

        # Switch button: green when activated, yellow otherwise
        farbe = (0, 230, 120) if self._switch_activated else (255, 200, 0)

        pygame.draw.circle(canvas, farbe,
                        (x + s // 2, y + s // 2), int(s * 0.22))

        # 3 Doors: drawn on every cell in self._door_locations
        s = int(pix_square_size)

        for door in self._door_locations:
            x, y = (np.array(door) * pix_square_size).astype(int)

            # Silver door frame
            pygame.draw.rect(canvas, (160, 175, 190),
                            (x + 3, y + 3, s - 6, s - 6),
                            border_radius=5)

            if not self._switch_activated:
                # Closed brown door
                pygame.draw.rect(canvas, (120, 70, 40),
                                (x + 8, y + 8, s - 16, s - 16))

                # Gap between the two door leaves
                pygame.draw.line(canvas, (180, 140, 110),
                                (x + s // 2, y + 8),
                                (x + s // 2, y + s - 8), 2)

                # Two horizontal door handles
                pygame.draw.line(canvas, (180, 140, 110),
                                (x + 12, y + s // 2),
                                (x + 22, y + s // 2), 3)

                pygame.draw.line(canvas, (180, 140, 110),
                                (x + s - 22, y + s // 2),
                                (x + s - 12, y + s // 2), 3)

            else:
                # Open door: dark passage
                pygame.draw.rect(canvas, (45, 45, 50),
                                (x + 8, y + 8, s - 16, s - 16))

                # Opened door leaves on both sides
                pygame.draw.rect(canvas, (120, 70, 40),
                                (x + 8, y + 8, 4, s - 16))

                pygame.draw.rect(canvas, (120, 70, 40),
                                (x + s - 12, y + 8, 4, s - 16))

        # Target
        x, y = (self._target_location * pix_square_size).astype(int)
        s = int(pix_square_size)

        # Dark target platform
        pygame.draw.rect(canvas, (30, 100, 70),
                        (x + 5, y + 5, s - 10, s - 10),
                        border_radius=8)

        # Glowing green border
        pygame.draw.rect(canvas, (0, 255, 140),
                        (x + 5, y + 5, s - 10, s - 10),
                        width=3, border_radius=8)

        # Goal flag: centered in the cell
        mitte_x = x + s // 2
        mitte_y = y + s // 2

        # Flagpole
        pygame.draw.line(canvas, (255, 230, 80),
                        (mitte_x - 6, mitte_y - 12),
                        (mitte_x - 6, mitte_y + 12), 2)

        # Flag
        pygame.draw.polygon(canvas, (255, 230, 80), [
            (mitte_x - 6, mitte_y - 12),
            (mitte_x + 10, mitte_y - 7),
            (mitte_x - 6, mitte_y - 2)
        ])

        # Agent is drawn as a robot
        center = ((self._agent_location + 0.5) * pix_square_size).astype(int)
        x, y = center

        # Shift the robot down by 3 pixels so it stays inside its cell
        y += 3

        # Robot head
        pygame.draw.rect(
            canvas, (80, 190, 255),
            pygame.Rect(x - 15, y - 12, 30, 26),
            border_radius=6
        )

        # Dark visor
        pygame.draw.rect(
            canvas, (30, 45, 65),
            pygame.Rect(x - 12, y - 8, 24, 15),
            border_radius=4
        )

        # Glowing eyes
        pygame.draw.circle(canvas, (0, 255, 255), (x - 6, y - 1), 3)
        pygame.draw.circle(canvas, (0, 255, 255), (x + 6, y - 1), 3)

        # Mouth
        pygame.draw.line(
            canvas, (30, 45, 65),
            (x - 5, y + 10), (x + 5, y + 10), 2
        )

        # Antenna with a yellow tip
        pygame.draw.line(
            canvas, (180, 220, 240),
            (x, y - 12), (x, y - 18), 2
        )
        pygame.draw.circle(canvas, (255, 210, 60), (x, y - 18), 3)

        # Gridlines
        for x in range(self.size + 1):
            # Horizontal line
            pygame.draw.line(
                canvas,
                0,
                (0, pix_square_size * x),
                (self.window_size, pix_square_size * x),
                width=3,
            )
            # Vertical line
            pygame.draw.line(
                canvas,
                0,
                (pix_square_size * x, 0),
                (pix_square_size * x, self.window_size),
                width=3,
            )

        if self.render_mode == "human":
            # Copy the drawing from the canvas to the visible window
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

            # Add a delay to keep the frame rate stable at render_fps
            self.clock.tick(self.metadata["render_fps"])
        else:  # rgb_array
            # PyGame uses (width, height, channels); convert to (height, width, channels)
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        """Close the PyGame window and release its resources."""
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()


