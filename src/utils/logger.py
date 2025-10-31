from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import json
import os
from typing import Dict, List


class TrainingLogger(BaseCallback):
    """
    Callback to log training metrics during training.
    """
    
    def __init__(self, log_dir: str, verbose: int = 1):
        super().__init__(verbose)
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        # Metrics storage
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_achievements = []
        self.timesteps = []
        
    def _on_step(self) -> bool:
        """Called after each environment step."""
        # Check if episode ended
        if len(self.locals.get('infos', [])) > 0:
            for info in self.locals['infos']:
                if 'episode' in info:
                    # Log episode statistics
                    self.episode_rewards.append(info['episode']['r'])
                    self.episode_lengths.append(info['episode']['l'])
                    self.episode_achievements.append(info['episode'].get('achievements', 0))
                    self.timesteps.append(self.num_timesteps)
                    
                    if self.verbose > 0:
                        print(f"Episode: Reward={info['episode']['r']:.2f}, "
                              f"Length={info['episode']['l']}, "
                              f"Achievements={info['episode'].get('achievements', 0)}")
        
        return True
    
    def _on_training_end(self) -> None:
        """Called at the end of training."""
        # Save logged data
        data = {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'episode_achievements': self.episode_achievements,
            'timesteps': self.timesteps
        }
        
        log_path = os.path.join(self.log_dir, 'training_log.json')
        with open(log_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Training log saved to {log_path}")