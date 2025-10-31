import gymnasium as gym
import numpy as np
from collections import deque
from typing import Tuple, Dict, Any


class GrayscaleWrapper(gym.ObservationWrapper):
    """
    Convert RGB observations to grayscale.
    
    This reduces the observation space from 64x64x3 to 64x64x1,
    which can speed up training and reduce memory usage.
    """
    
    def __init__(self, env: gym.Env):
        super().__init__(env)
        
        # Update observation space
        old_shape = self.observation_space.shape
        new_shape = (old_shape[0], old_shape[1], 1)
        
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=new_shape,
            dtype=np.uint8
        )
    
    def observation(self, obs: np.ndarray) -> np.ndarray:
        """
        Convert RGB observation to grayscale.
        
        Args:
            obs: RGB observation (H, W, 3)
            
        Returns:
            Grayscale observation (H, W, 1)
        """
        # Convert to grayscale using standard weights
        grayscale = np.dot(obs[..., :3], [0.299, 0.587, 0.114])
        return np.expand_dims(grayscale, axis=-1).astype(np.uint8)


class FrameStack(gym.Wrapper):
    """
    Stack multiple consecutive frames together.
    
    This helps the agent understand motion and temporal patterns.
    """
    
    def __init__(self, env: gym.Env, num_stack: int = 4):
        super().__init__(env)
        self.num_stack = num_stack
        self.frames = deque(maxlen=num_stack)
        
        # Update observation space
        old_shape = self.observation_space.shape
        new_shape = (old_shape[0], old_shape[1], old_shape[2] * num_stack)
        
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=new_shape,
            dtype=np.uint8
        )
    
    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset and initialize frame stack."""
        obs, info = self.env.reset(**kwargs)
        
        # Fill frame stack with initial observation
        for _ in range(self.num_stack):
            self.frames.append(obs)
        
        return self._get_observation(), info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take step and update frame stack."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return self._get_observation(), reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Stack frames along the channel dimension."""
        return np.concatenate(list(self.frames), axis=-1)


def wrap_preprocessing(env: gym.Env, 
                       preprocessing_type: str = "grayscale_stack",
                       frame_stack: int = 4) -> gym.Env:
    """
    Apply preprocessing wrappers to environment.
    
    Args:
        env: Base environment
        preprocessing_type: Type of preprocessing to apply
        frame_stack: Number of frames to stack
        
    Returns:
        Wrapped environment
    """
    if preprocessing_type == "grayscale_stack":
        env = GrayscaleWrapper(env)
        env = FrameStack(env, num_stack=frame_stack)
    elif preprocessing_type == "grayscale":
        env = GrayscaleWrapper(env)
    
    return env