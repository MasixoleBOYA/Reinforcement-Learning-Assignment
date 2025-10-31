from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
import gymnasium as gym
from typing import Dict, Any
import os


class DQNAgent:
    """
    DQN Agent - Algorithm FROM the course.
    
    Deep Q-Network (DQN) is an off-policy algorithm that uses:
    1. Experience Replay: Store and reuse past experiences
    2. Target Network: Stabilize learning by using a separate target network
    3. Epsilon-Greedy Exploration: Balance exploration and exploitation
    
    DQN learns a Q-function Q(s,a) that estimates the expected return
    for taking action a in state s. The policy selects actions with
    highest Q-value (greedy) with occasional random exploration.
    
    DQN is typically covered in RL courses as a foundational algorithm
    that introduced deep learning to Q-learning.
    """
    
    def __init__(self, env: gym.Env, config: Dict[str, Any], save_dir: str):
        self.env = env
        self.config = config
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Create DQN model
        self.model = DQN(
            "CnnPolicy",  # CNN policy for image observations
            env,
            learning_rate=config['learning_rate'],
            buffer_size=config['buffer_size'],
            learning_starts=config['learning_starts'],
            batch_size=config['batch_size'],
            tau=config['tau'],
            gamma=config['gamma'],
            train_freq=config['train_freq'],
            gradient_steps=config['gradient_steps'],
            target_update_interval=config['target_update_interval'],
            exploration_fraction=config['exploration_fraction'],
            exploration_initial_eps=config['exploration_initial_eps'],
            exploration_final_eps=config['exploration_final_eps'],
            verbose=1,
            tensorboard_log=os.path.join(save_dir, 'tensorboard')
        )
    
    def train(self, total_timesteps: int, callback=None):
        """Train the DQN agent."""
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=True
        )
    
    def save(self, filename: str):
        """Save the trained model."""
        path = os.path.join(self.save_dir, filename)
        self.model.save(path)
        print(f"Model saved to {path}")
    
    def load(self, filename: str):
        """Load a trained model."""
        path = os.path.join(self.save_dir, filename)
        self.model = DQN.load(path, env=self.env)
        print(f"Model loaded from {path}")
    
    def predict(self, observation, deterministic: bool = True):
        """Get action from trained policy."""
        return self.model.predict(observation, deterministic=deterministic)


def create_dqn_agent(env: gym.Env, config: Dict[str, Any], save_dir: str) -> DQNAgent:
    """
    Factory function to create DQN agent.
    
    Args:
        env: Gymnasium environment
        config: Configuration dictionary
        save_dir: Directory to save models
        
    Returns:
        DQN agent instance
    """
    # Check if we should use improved agent
    agent_type = config.get('agent_type', 'baseline')
    
    if agent_type == 'improved':
        from .dqn_agent_improved import ImprovedDQN
        
        # Create improved DQN with enhanced features
        improved_agent = ImprovedDQN(
            "CnnPolicy",
            env,
            learning_rate=config['learning_rate'],
            buffer_size=config['buffer_size'],
            learning_starts=config['learning_starts'],
            batch_size=config['batch_size'],
            tau=config['tau'],
            gamma=config['gamma'],
            train_freq=config['train_freq'],
            gradient_steps=config['gradient_steps'],
            target_update_interval=config['target_update_interval'],
            exploration_fraction=config['exploration_fraction'],
            exploration_initial_eps=config['exploration_initial_eps'],
            exploration_final_eps=config['exploration_final_eps'],
            prioritized_replay=config.get('prioritized_replay', True),
            alpha=config.get('alpha', 0.6),
            beta=config.get('beta', 0.4),
            double_q=config.get('double_q', True),
            dueling=config.get('dueling', False),
            verbose=1,
            tensorboard_log=os.path.join(save_dir, 'tensorboard')
        )
        
        # Wrap in our agent class for compatibility
        class ImprovedDQNAgent:
            def __init__(self, model):
                self.model = model
                self.save_dir = save_dir
                self.config = config
                
            def train(self, total_timesteps: int, callback=None):
                self.model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=True)
                
            def save(self, filename: str):
                path = os.path.join(self.save_dir, filename)
                self.model.save(path)
                print(f"Model saved to {path}")
                
            def load(self, filename: str):
                path = os.path.join(self.save_dir, filename)
                self.model = ImprovedDQN.load(path, env=env)
                print(f"Model loaded from {path}")
                
            def predict(self, observation, deterministic: bool = True):
                return self.model.predict(observation, deterministic=deterministic)
        
        return ImprovedDQNAgent(improved_agent)
    else:
        return DQNAgent(env, config, save_dir)