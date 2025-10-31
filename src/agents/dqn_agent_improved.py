"""
Improved DQN Agent for Crafter with Prioritized Experience Replay
Based on research insights and Crafter-specific optimizations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.dqn.policies import DQNPolicy
from stable_baselines3.common.type_aliases import ReplayBufferSamples
import logging
from typing import Any, Dict, List, Optional, Tuple, Type, Union

logger = logging.getLogger(__name__)


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized Experience Replay Buffer implementation.
    """
    
    def __init__(
        self,
        buffer_size: int,
        observation_space,
        action_space,
        device: Union[torch.device, str] = "auto",
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001,
        eps: float = 1e-6,
        **kwargs
    ):
        super().__init__(buffer_size, observation_space, action_space, device, **kwargs)
        
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.eps = eps
        
        # Priority storage
        self.priorities = np.zeros((buffer_size,), dtype=np.float32)
        self.max_priority = 1.0
        
        # Segment tree for efficient sampling
        self._build_segment_tree()
        
        logger.info(f"Initialized PrioritizedReplayBuffer with alpha={alpha}, beta={beta}")
    
    def _build_segment_tree(self):
        """Build segment tree for efficient priority sampling."""
        tree_size = 1
        while tree_size < self.buffer_size:
            tree_size *= 2
        
        self.tree_size = tree_size
        self.sum_tree = np.zeros(2 * tree_size)
        self.min_tree = np.full(2 * tree_size, float('inf'))
    
    def _update_tree(self, idx: int, priority: float):
        """Update segment tree with new priority."""
        tree_idx = idx + self.tree_size
        
        # Update sum tree
        self.sum_tree[tree_idx] = priority
        while tree_idx > 1:
            tree_idx //= 2
            self.sum_tree[tree_idx] = (self.sum_tree[2 * tree_idx] + 
                                      self.sum_tree[2 * tree_idx + 1])
        
        # Update min tree
        tree_idx = idx + self.tree_size
        self.min_tree[tree_idx] = priority
        while tree_idx > 1:
            tree_idx //= 2
            self.min_tree[tree_idx] = min(self.min_tree[2 * tree_idx],
                                         self.min_tree[2 * tree_idx + 1])
    
    def add(
        self,
        obs,
        next_obs,
        action,
        reward,
        done,
        infos: List[Dict[str, Any]]
    ) -> None:
        """Add transition with maximum priority."""
        # Add to buffer
        super().add(obs, next_obs, action, reward, done, infos)
        
        # Set maximum priority for new experience
        idx = (self.pos - 1) % self.buffer_size
        self.priorities[idx] = self.max_priority
        self._update_tree(idx, self.max_priority)
    
    def sample(self, batch_size: int, env=None):
        """Sample batch with prioritized sampling."""
        if self.size() < batch_size:
            batch_size = self.size()
        
        # Sample indices based on priorities
        indices = self._sample_indices(batch_size)
        
        # Calculate importance sampling weights
        weights = self._calculate_weights(indices)
        
        # Get transitions using parent class method
        batch = super().sample(batch_size, env=env)
        
        # Store indices and weights for priority updates
        self._last_indices = indices
        self._last_weights = weights
        
        return batch
    
    def sample_with_priorities(self, batch_size: int, env=None):
        """Sample batch with prioritized sampling, returning priorities info."""
        if self.size() < batch_size:
            batch_size = self.size()
        
        # Sample indices based on priorities
        indices = self._sample_indices(batch_size)
        
        # Calculate importance sampling weights
        weights = self._calculate_weights(indices)
        
        # Get transitions using parent class method
        batch = super().sample(batch_size, env=env)
        
        # Store indices and weights for priority updates
        self._last_indices = indices
        self._last_weights = weights
        
        return batch, indices, weights
    
    def _sample_indices(self, batch_size: int) -> np.ndarray:
        """Sample indices based on priorities."""
        indices = []
        segment = self.sum_tree[1] / batch_size
        
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            value = np.random.uniform(a, b)
            idx = self._retrieve(value)
            indices.append(idx)
        
        return np.array(indices)
    
    def _retrieve(self, value: float) -> int:
        """Retrieve index from segment tree."""
        idx = 1
        while idx < self.tree_size:
            left = 2 * idx
            right = left + 1
            
            if value <= self.sum_tree[left]:
                idx = left
            else:
                value -= self.sum_tree[left]
                idx = right
        
        return idx - self.tree_size
    
    def _calculate_weights(self, indices: np.ndarray) -> np.ndarray:
        """Calculate importance sampling weights."""
        min_prob = self.min_tree[1] / self.sum_tree[1]
        max_weight = (min_prob * self.size()) ** (-self.beta)
        
        weights = []
        for idx in indices:
            prob = self.priorities[idx] / self.sum_tree[1]
            weight = (prob * self.size()) ** (-self.beta)
            weights.append(weight / max_weight)
        
        return np.array(weights, dtype=np.float32)
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        """Update priorities for given indices."""
        for idx, priority in zip(indices, priorities):
            priority = max(priority, self.eps)
            self.priorities[idx] = priority ** self.alpha
            self._update_tree(idx, self.priorities[idx])
            self.max_priority = max(self.max_priority, self.priorities[idx])
        
        # Increase beta
        self.beta = min(1.0, self.beta + self.beta_increment)


class ImprovedDQN(DQN):
    """
    Enhanced DQN with Prioritized Experience Replay and Crafter-specific improvements.
    """
    
    def __init__(
        self,
        policy,
        env,
        learning_rate: float = 1e-4,
        buffer_size: int = 1000000,
        learning_starts: int = 50000,
        batch_size: int = 32,
        tau: float = 1.0,
        gamma: float = 0.99,
        train_freq: Union[int, Tuple[int, str]] = 4,
        gradient_steps: int = 1,
        replay_buffer_class: Optional[Type[ReplayBuffer]] = None,
        target_update_interval: int = 10000,
        exploration_fraction: float = 0.1,
        exploration_initial_eps: float = 1.0,
        exploration_final_eps: float = 0.05,
        max_grad_norm: float = 10,
        prioritized_replay: bool = True,
        alpha: float = 0.6,
        beta: float = 0.4,
        double_q: bool = True,
        dueling: bool = False,
        **kwargs
    ):
        
        # Set prioritized replay buffer if enabled
        if prioritized_replay and replay_buffer_class is None:
            replay_buffer_class = PrioritizedReplayBuffer
            replay_buffer_kwargs = {
                'alpha': alpha,
                'beta': beta,
                'beta_increment': 0.001
            }
            kwargs['replay_buffer_kwargs'] = replay_buffer_kwargs
        
        super().__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            batch_size=batch_size,
            tau=tau,
            gamma=gamma,
            train_freq=train_freq,
            gradient_steps=gradient_steps,
            replay_buffer_class=replay_buffer_class,
            target_update_interval=target_update_interval,
            exploration_fraction=exploration_fraction,
            exploration_initial_eps=exploration_initial_eps,
            exploration_final_eps=exploration_final_eps,
            max_grad_norm=max_grad_norm,
            **kwargs
        )
        
        self.prioritized_replay = prioritized_replay
        self.double_q = double_q
        self.dueling = dueling
        
        # Enhanced exploration parameters
        self.exploration_schedule = self._make_exploration_schedule()
        
        # Training statistics
        self.td_error_history = []
        self.priority_stats = {'mean': 0.0, 'max': 0.0, 'min': 0.0}
        
        logger.info(f"Initialized ImprovedDQN with prioritized_replay={prioritized_replay}, "
                   f"double_q={double_q}, dueling={dueling}")
    
    def _make_exploration_schedule(self):
        """Create enhanced exploration schedule."""
        def schedule(progress_remaining: float) -> float:
            """
            Enhanced exploration schedule with warm restart.
            """
            # Basic linear decay
            linear_decay = self.exploration_initial_eps + progress_remaining * (
                self.exploration_final_eps - self.exploration_initial_eps
            )
            
            # Add periodic exploration boosts for better coverage
            boost_cycle = 0.1  # Boost every 10% of training
            cycle_progress = (1 - progress_remaining) % boost_cycle
            if cycle_progress < 0.02:  # 2% of training with boost
                boost = 0.1 * np.sin(cycle_progress / 0.02 * np.pi)
                return min(1.0, linear_decay + boost)
            
            return linear_decay
        
        return schedule
    
    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        """Enhanced training with prioritized replay."""
        # Switch to train mode
        self.policy.set_training_mode(True)
        
        # Update learning rate according to schedule
        self._update_learning_rate(self.policy.optimizer)
        
        losses = []
        td_errors_batch = []
        
        for _ in range(gradient_steps):
            # Sample replay buffer
            if self.prioritized_replay:
                replay_data, indices, weights = self.replay_buffer.sample_with_priorities(batch_size, env=self._vec_normalize_env)
                weights = torch.FloatTensor(weights).to(self.device)
            else:
                replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
                weights = torch.ones(batch_size).to(self.device)
                indices = None
            
            # Compute TD errors and loss
            td_errors, loss = self._compute_td_loss(replay_data, weights)
            td_errors_batch.extend(td_errors.detach().cpu().numpy())
            
            # Update priorities if using prioritized replay
            if self.prioritized_replay and indices is not None:
                priorities = np.abs(td_errors.detach().cpu().numpy()) + 1e-6
                self.replay_buffer.update_priorities(indices, priorities)
                
                # Update priority statistics
                self.priority_stats = {
                    'mean': np.mean(priorities),
                    'max': np.max(priorities),
                    'min': np.min(priorities)
                }
            
            losses.append(loss.item())
            
            # Optimize the policy
            self.policy.optimizer.zero_grad()
            loss.backward()
            
            # Clip gradient norm
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            
            self.policy.optimizer.step()
        
        # Update TD error history
        self.td_error_history.extend(td_errors_batch)
        if len(self.td_error_history) > 10000:
            self.td_error_history = self.td_error_history[-5000:]
        
        # Increase update counter
        self._n_updates += gradient_steps
        
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))
        if self.prioritized_replay:
            self.logger.record("train/td_error_mean", np.mean(td_errors_batch))
            self.logger.record("train/priority_mean", self.priority_stats['mean'])
    
    def _compute_td_loss(self, replay_data: ReplayBufferSamples, weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute TD loss with optional double Q-learning."""
        with torch.no_grad():
            if self.double_q:
                # Double Q-learning: use main network to select actions
                next_q_values = self.q_net(replay_data.next_observations)
                next_actions = torch.argmax(next_q_values, dim=1, keepdim=True)
                
                # Use target network to evaluate selected actions
                next_q_values_target = self.q_net_target(replay_data.next_observations)
                next_q_values = next_q_values_target.gather(1, next_actions).squeeze(-1)
            else:
                # Standard DQN
                next_q_values = self.q_net_target(replay_data.next_observations).max(dim=1)[0]
            
            # Compute target Q values
            target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values
        
        # Get current Q values
        current_q_values = self.q_net(replay_data.observations).gather(dim=1, index=replay_data.actions.long()).squeeze(-1)
        
        # Compute TD errors
        td_errors = target_q_values - current_q_values
        
        # Compute weighted loss - ensure proper dimensions
        mse_loss = F.mse_loss(current_q_values, target_q_values, reduction='none')
        # Ensure weights match the batch dimension only (weights should be 1D)
        if weights.dim() > 1:
            weights = weights.squeeze()
        if mse_loss.dim() > 1:
            mse_loss = mse_loss.squeeze()
        # Both should now be 1D with same batch size
        loss = (weights * mse_loss).mean()
        
        return td_errors, loss
    
    def _get_current_exploration_rate(self) -> float:
        """Get current exploration rate with enhanced schedule."""
        progress_remaining = 1.0 - self.num_timesteps / self._total_timesteps
        return self.exploration_schedule(progress_remaining)
    
    def predict(
        self,
        observation,
        state=None,
        episode_start=None,
        deterministic: bool = False,
    ):
        """Enhanced prediction with improved exploration."""
        if not deterministic:
            # Use enhanced exploration schedule
            exploration_rate = self._get_current_exploration_rate()
            if np.random.rand() < exploration_rate:
                return np.array([self.action_space.sample()]), state
        
        return super().predict(observation, state, episode_start, deterministic)
    
    def get_training_stats(self) -> Dict[str, Any]:
        """Get enhanced training statistics."""
        stats = {
            'num_timesteps': self.num_timesteps,
            'n_updates': self._n_updates,
            'exploration_rate': self._get_current_exploration_rate(),
        }
        
        if self.prioritized_replay:
            stats.update(self.priority_stats)
            if self.td_error_history:
                stats['td_error_mean'] = np.mean(self.td_error_history[-1000:])
                stats['td_error_std'] = np.std(self.td_error_history[-1000:])
        
        return stats