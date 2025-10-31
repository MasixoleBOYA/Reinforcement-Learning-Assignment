import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gymnasium as gym
from typing import Dict, Any, Tuple, List
import os
import pickle
from stable_baselines3.common.policies import ActorCriticCnnPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class CrafterCNN(BaseFeaturesExtractor):
    """
    CNN feature extractor for Crafter environment.
    Uses the same architecture as DQN's CnnPolicy for consistency.
    """
    
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 512):
        super().__init__(observation_space, features_dim)
        
        # CNN layers (adapted for Crafter's smaller images)
        n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            n_flatten = self.cnn(
                torch.as_tensor(observation_space.sample()[None]).float()
            ).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU()
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))


class CrafterPolicy(nn.Module):
    """
    Policy network for Crafter using CNN feature extraction.
    Outputs action probabilities for discrete action space.
    """
    
    def __init__(self, observation_space: gym.spaces.Box, action_space: gym.spaces.Discrete):
        super().__init__()
        self.features_extractor = CrafterCNN(observation_space, features_dim=512)
        self.policy_head = nn.Linear(512, action_space.n)
        
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        features = self.features_extractor(observations)
        logits = self.policy_head(features)
        return F.softmax(logits, dim=-1)
    
    def get_action_probabilities(self, observations: torch.Tensor) -> torch.Tensor:
        """Get action probabilities for given observations."""
        return self.forward(observations)
    
    def sample_action(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample action from policy and return action + log probability."""
        probs = self.forward(observations)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob


class CEMAgent:
    """
    Cross-Entropy Method (CEM) Agent - Algorithm NOT FROM the course.
    
    CEM is an evolutionary optimization algorithm that:
    1. Maintains a population of neural network policies
    2. Evaluates each policy by running episodes
    3. Selects elite (top-performing) policies
    4. Updates parameter distribution based on elite policies
    5. Samples new population from updated distribution
    
    CEM is model-free and doesn't use gradients, making it fundamentally
    different from gradient-based RL algorithms typically taught in courses.
    """
    
    def __init__(self, env: gym.Env, config: Dict[str, Any], save_dir: str):
        self.env = env
        self.config = config
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # CEM parameters
        self.population_size = config['population_size']
        self.elite_fraction = config['elite_fraction']
        self.elite_size = int(self.population_size * self.elite_fraction)
        self.noise_std = config['noise_std']
        self.learning_rate = config['learning_rate']
        
        # Create template policy network
        self.template_policy = CrafterPolicy(env.observation_space, env.action_space)
        
        # Initialize parameter distribution (mean and std for each parameter)
        self.param_mean = self._get_flat_params(self.template_policy)
        self.param_std = torch.ones_like(self.param_mean) * self.noise_std
        
        # Training statistics
        self.generation = 0
        self.best_reward = float('-inf')
        self.best_policy_params = self.param_mean.clone()
        
        # Setup tensorboard logging directory
        self.tensorboard_dir = os.path.join(save_dir, 'tensorboard')
        os.makedirs(self.tensorboard_dir, exist_ok=True)
        
    def _get_flat_params(self, policy: nn.Module) -> torch.Tensor:
        """Get flattened parameters from policy network."""
        params = []
        for param in policy.parameters():
            params.append(param.data.flatten())
        return torch.cat(params)
    
    def _set_flat_params(self, policy: nn.Module, flat_params: torch.Tensor):
        """Set policy parameters from flattened parameter vector."""
        idx = 0
        for param in policy.parameters():
            param_length = param.numel()
            param.data = flat_params[idx:idx + param_length].view(param.shape)
            idx += param_length
    
    def _sample_population(self) -> List[torch.Tensor]:
        """Sample population of parameter vectors from current distribution."""
        population = []
        for _ in range(self.population_size):
            # Sample from normal distribution
            noise = torch.randn_like(self.param_mean) * self.param_std
            individual = self.param_mean + noise
            population.append(individual)
        return population
    
    def _evaluate_individual(self, params: torch.Tensor, n_episodes: int = 1) -> float:
        """Evaluate a single individual (parameter vector) over multiple episodes."""
        # Create policy with these parameters
        policy = CrafterPolicy(self.env.observation_space, self.env.action_space)
        self._set_flat_params(policy, params)
        policy.eval()
        
        total_reward = 0.0
        for _ in range(n_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0.0
            done = False
            
            while not done:
                with torch.no_grad():
                    obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                    action_probs = policy.get_action_probabilities(obs_tensor)
                    
                    # Check for NaN/inf and handle gracefully
                    if torch.any(torch.isnan(action_probs)) or torch.any(torch.isinf(action_probs)):
                        # Use random action if probabilities are invalid
                        action = np.random.randint(0, action_probs.shape[-1])
                    else:
                        # Ensure probabilities are normalized and positive
                        action_probs = torch.clamp(action_probs, min=1e-8)
                        action_probs = action_probs / action_probs.sum(dim=-1, keepdim=True)
                        action = torch.multinomial(action_probs, 1).item()
                
                obs, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                episode_reward += reward
            
            total_reward += episode_reward
        
        return total_reward / n_episodes
    
    def _update_distribution(self, elite_params: List[torch.Tensor]):
        """Update parameter distribution based on elite individuals."""
        # Stack elite parameters
        elite_stack = torch.stack(elite_params)
        
        # Update mean and std
        new_mean = elite_stack.mean(dim=0)
        
        # Handle std calculation safely
        if len(elite_params) > 1:
            new_std = elite_stack.std(dim=0) + 1e-8
        else:
            # If only one elite, use current std scaled down
            new_std = self.param_std * 0.9
        
        # Apply learning rate
        self.param_mean = self.learning_rate * new_mean + (1 - self.learning_rate) * self.param_mean
        self.param_std = self.learning_rate * new_std + (1 - self.learning_rate) * self.param_std
        
        # Ensure minimum std for exploration
        self.param_std = torch.clamp(self.param_std, min=0.01)
    
    def train(self, total_timesteps: int, callback=None):
        """Train the CEM agent."""
        n_episodes_per_eval = self.config.get('n_episodes_per_eval', 1)
        max_generations = total_timesteps // (self.population_size * 200)  # Rough estimate
        
        print(f"Starting CEM training for {max_generations} generations...")
        
        for generation in range(max_generations):
            self.generation = generation
            
            # Sample population
            population = self._sample_population()
            
            # Evaluate population
            fitness_scores = []
            for i, individual in enumerate(population):
                fitness = self._evaluate_individual(individual, n_episodes_per_eval)
                fitness_scores.append(fitness)
                
                # CEM doesn't use stable-baselines3 callbacks
                # Logging is handled directly in the training loop
            
            # Select elite individuals
            elite_indices = np.argsort(fitness_scores)[-self.elite_size:]
            elite_params = [population[i] for i in elite_indices]
            elite_fitness = [fitness_scores[i] for i in elite_indices]
            
            # Update best policy if improved
            best_gen_fitness = max(fitness_scores)
            if best_gen_fitness > self.best_reward:
                self.best_reward = best_gen_fitness
                best_idx = np.argmax(fitness_scores)
                self.best_policy_params = population[best_idx].clone()
            
            # Update distribution
            self._update_distribution(elite_params)
            
            # Print progress
            if generation % 10 == 0:
                avg_fitness = np.mean(fitness_scores)
                elite_avg = np.mean(elite_fitness)
                print(f"Generation {generation}: Avg={avg_fitness:.2f}, Elite Avg={elite_avg:.2f}, Best={self.best_reward:.2f}")
    
    def save(self, filename: str):
        """Save the trained model."""
        path = os.path.join(self.save_dir, filename)
        
        # Create policy with best parameters
        best_policy = CrafterPolicy(self.env.observation_space, self.env.action_space)
        self._set_flat_params(best_policy, self.best_policy_params)
        
        # Save state dict and additional info
        save_dict = {
            'policy_state_dict': best_policy.state_dict(),
            'param_mean': self.param_mean,
            'param_std': self.param_std,
            'best_reward': self.best_reward,
            'generation': self.generation
        }
        
        torch.save(save_dict, path + '.pt')
        print(f"Model saved to {path}.pt")
    
    def load(self, filename: str):
        """Load a trained model."""
        path = os.path.join(self.save_dir, filename + '.pt')
        save_dict = torch.load(path)
        
        # Create policy and load state
        self.template_policy = CrafterPolicy(self.env.observation_space, self.env.action_space)
        self.template_policy.load_state_dict(save_dict['policy_state_dict'])
        
        # Load CEM state
        self.param_mean = save_dict['param_mean']
        self.param_std = save_dict['param_std']
        self.best_reward = save_dict['best_reward']
        self.generation = save_dict['generation']
        
        print(f"Model loaded from {path}")
    
    def predict(self, observation, deterministic: bool = True):
        """Get action from trained policy."""
        # Use best policy for prediction
        policy = CrafterPolicy(self.env.observation_space, self.env.action_space)
        self._set_flat_params(policy, self.best_policy_params)
        policy.eval()
        
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(observation).unsqueeze(0)
            action_probs = policy.get_action_probabilities(obs_tensor)
            
            if deterministic:
                action = torch.argmax(action_probs, dim=-1).item()
            else:
                action = torch.multinomial(action_probs, 1).item()
        
        return action, None  # Return format compatible with evaluator


def create_cem_agent(env: gym.Env, config: Dict[str, Any], save_dir: str) -> CEMAgent:
    """
    Factory function to create CEM agent.
    
    Args:
        env: Gymnasium environment
        config: Configuration dictionary
        save_dir: Directory to save models
        
    Returns:
        CEM agent instance
    """
    # Check if we should use improved agent
    agent_type = config.get('agent_type', 'baseline')
    
    if agent_type == 'improved':
        from .cem_agent_improved import ImprovedCEMAgent
        return ImprovedCEMAgent(
            env.observation_space,
            env.action_space,
            population_size=config.get('population_size', 30),
            elite_frac=config.get('elite_fraction', 0.2),
            noise_std=config.get('noise_std', 0.5),
            diversity_threshold=config.get('diversity_threshold', 0.1),
            adaptive_population=config.get('adaptive_population', True),
            fitness_smoothing=config.get('fitness_smoothing', 0.9),
            env=env,
            config=config,
            save_dir=save_dir
        )
    else:
        return CEMAgent(env, config, save_dir)