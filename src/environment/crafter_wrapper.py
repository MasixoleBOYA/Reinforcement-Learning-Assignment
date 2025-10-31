# import gymnasium as gym
# import numpy as np
# from typing import Tuple, Dict, Any
# import crafter  # This registers Crafter environments with gymnasium

# class CrafterWrapper(gym.Wrapper):
#     """
#     Wrapper for Crafter environment to ensure Gymnasium compatibility.
    
#     This wrapper handles:
#     - API compatibility between different Gym/Gymnasium versions
#     - Achievement tracking
#     - Optional reward shaping
    
#     DO NOT MODIFY: Basic wrapper structure
#     YOU CAN MODIFY: Reward shaping logic (if use_reward_shaping=True)
#     """
    
#     def __init__(self, env_name: str = "CrafterPartial-v1", 
#                  use_reward_shaping: bool = False,
#                  achievement_bonus: float = 10.0):
#         """
#         Initialize the Crafter wrapper.
        
#         Args:
#             env_name: Name of the Crafter environment
#             use_reward_shaping: Whether to apply reward shaping
#             achievement_bonus: Bonus reward for unlocking achievements
#         """
#         # Create the base environment
#         # env = gym.make(env_name)
#         import crafter
#         env = crafter.Env()


#         super().__init__(env)
        
#         # Achievement tracking
#         self.achievements = {}
#         self.episode_achievements = []
#         self.total_achievements = 22  # Crafter has 22 achievements
        
#         # Reward shaping parameters
#         self.use_reward_shaping = use_reward_shaping
#         self.achievement_bonus = achievement_bonus
        
#         # Episode statistics
#         self.episode_reward = 0
#         self.episode_length = 0
        
#     def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
#         """
#         Reset the environment.
        
#         DO NOT MODIFY: This handles API compatibility.
#         """
#         obs, info = self.env.reset(**kwargs)
        
#         # Reset episode statistics
#         self.episode_reward = 0
#         self.episode_length = 0
#         self.episode_achievements = []
        
#         return obs, info
    
#     def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
#         """
#         Take a step in the environment.
        
#         DO NOT MODIFY: Basic step logic
#         YOU CAN MODIFY: Reward shaping in _shape_reward method
#         """
#         # Take step in base environment
#         obs, reward, terminated, truncated, info = self.env.step(action)
        
#         # Track episode statistics
#         self.episode_length += 1
#         original_reward = reward
        
#         # Apply reward shaping if enabled
#         if self.use_reward_shaping:
#             reward = self._shape_reward(reward, info)
        
#         self.episode_reward += original_reward
        
#         # Track achievements
#         if 'achievements' in info:
#             for achievement, unlocked in info['achievements'].items():
#                 if unlocked and achievement not in self.episode_achievements:
#                     self.episode_achievements.append(achievement)
        
#         # Add episode summary to info when episode ends
#         if terminated or truncated:
#             info['episode'] = {
#                 'r': self.episode_reward,
#                 'l': self.episode_length,
#                 'achievements': len(self.episode_achievements)
#             }
        
#         return obs, reward, terminated, truncated, info
    
#     def _shape_reward(self, reward: float, info: Dict[str, Any]) -> float:
#         """
#         Apply reward shaping.
        
#         YOU CAN MODIFY THIS: Implement your reward shaping here.
        
#         Args:
#             reward: Original reward
#             info: Info dictionary from environment
            
#         Returns:
#             Shaped reward
#         """
#         shaped_reward = reward
        
#         # Add bonus for unlocking new achievements
#         if 'achievements' in info:
#             for achievement, unlocked in info['achievements'].items():
#                 if unlocked and achievement not in self.episode_achievements:
#                     shaped_reward += self.achievement_bonus
        
#         return shaped_reward


# def make_crafter_env(use_reward_shaping: bool = False,
#                      achievement_bonus: float = 10.0) -> gym.Env:
#     """
#     Factory function to create Crafter environment.
    
#     Args:
#         use_reward_shaping: Whether to apply reward shaping
#         achievement_bonus: Bonus reward for achievements
        
#     Returns:
#         Wrapped Crafter environment
#     """
#     return CrafterWrapper(
#         env_name="CrafterPartial-v1",
#         use_reward_shaping=use_reward_shaping,
#         achievement_bonus=achievement_bonus
#     )

import gymnasium as gym
import numpy as np
from typing import Tuple, Dict, Any
import crafter  # This registers Crafter environments with gymnasium


class CrafterWrapper(gym.Env):
    """
    Wrapper for Crafter environment to ensure Gymnasium + Stable-Baselines3 compatibility.
    """

    metadata = {"render.modes": ["human", "rgb_array"]}

    def __init__(self,
                 env_name: str = "CrafterPartial-v1",
                 use_reward_shaping: bool = False,
                 achievement_bonus: float = 10.0):
        super().__init__()
        self.env = crafter.Env()  # Base Crafter environment

        # Initialize observation and action spaces
        obs = self.env.reset()
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=obs.shape, dtype=np.uint8
        )
        self.action_space = gym.spaces.Discrete(self.env.action_space.n)

        # Achievement tracking
        self.achievements = {}
        self.episode_achievements = []
        self.total_achievements = 22  # Crafter has 22 achievements

        # Reward shaping parameters
        self.use_reward_shaping = use_reward_shaping
        self.achievement_bonus = achievement_bonus

        # Episode statistics
        self.episode_reward = 0
        self.episode_length = 0

    
    @property
    def unwrapped(self):
            return self

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs = self.env.reset()
        info = {}
        self.episode_reward = 0
        self.episode_length = 0
        self.episode_achievements = []
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs, reward, done, info = self.env.step(action)

        # Gymnasium expects terminated/truncated separation
        terminated, truncated = done, False

        self.episode_length += 1
        original_reward = reward

        if self.use_reward_shaping:
            reward = self._shape_reward(reward, info)

        self.episode_reward += original_reward

        if 'achievements' in info:
            for achievement, unlocked in info['achievements'].items():
                if unlocked and achievement not in self.episode_achievements:
                    self.episode_achievements.append(achievement)

        if terminated or truncated:
            info['episode'] = {
                'r': self.episode_reward,
                'l': self.episode_length,
                'achievements': len(self.episode_achievements)
            }

        return obs, reward, terminated, truncated, info

    def render(self, mode="human"):
        return self.env.render(mode)

    def close(self):
        # Some environments like crafter.Env() may not have a close method
        if hasattr(self.env, "close"):
            self.env.close()

    def _shape_reward(self, reward: float, info: Dict[str, Any]) -> float:
        shaped_reward = reward
        if 'achievements' in info:
            for achievement, unlocked in info['achievements'].items():
                if unlocked and achievement not in self.episode_achievements:
                    shaped_reward += self.achievement_bonus
        return shaped_reward


def make_crafter_env(use_reward_shaping: bool = False,
                     achievement_bonus: float = 10.0,
                     shaping_scale: float = 0.1) -> gym.Env:
    """
    Factory function to create Crafter environment with optional advanced reward shaping.
    """
    env = CrafterWrapper(
        env_name="CrafterPartial-v1",
        use_reward_shaping=use_reward_shaping,
        achievement_bonus=achievement_bonus
    )
    
    # Apply advanced reward shaping if requested
    if use_reward_shaping and shaping_scale > 0:
        from .reward_shaping import CrafterRewardShaping
        env = CrafterRewardShaping(env, shaping_scale=shaping_scale)
    
    return env
