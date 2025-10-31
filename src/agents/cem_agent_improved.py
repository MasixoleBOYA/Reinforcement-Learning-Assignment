"""
Improved Cross-Entropy Method (CEM) Agent for Crafter
Implements elite diversity mechanisms and better parameter management.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import deque
import logging
from .cem_agent import CEMAgent, CrafterCNN

logger = logging.getLogger(__name__)


class ImprovedCEMAgent(CEMAgent):
    """
    Enhanced CEM Agent with:
    1. Elite diversity mechanisms
    2. Adaptive population sizing
    3. Better parameter exploration
    4. Improved fitness evaluation
    """
    
    def __init__(
        self,
        observation_space,
        action_space,
        population_size=50,
        elite_frac=0.2,
        noise_std=0.5,
        diversity_threshold=0.1,
        adaptive_population=True,
        fitness_smoothing=0.9,
        env=None,
        config=None,
        save_dir=None,
        **kwargs
    ):
        # Initialize base CEM agent
        super().__init__(
            env=env, 
            config=config or {
                'population_size': population_size,
                'elite_fraction': elite_frac,
                'noise_std': noise_std,
                'learning_rate': 0.7,
                'n_episodes_per_eval': 1
            }, 
            save_dir=save_dir or "results/temp"
        )
        
        # Elite diversity parameters
        self.diversity_threshold = diversity_threshold
        self.adaptive_population = adaptive_population
        self.fitness_smoothing = fitness_smoothing
        
        # Enhanced tracking
        self.fitness_history = deque(maxlen=10)
        self.diversity_history = deque(maxlen=10)
        self.generation_count = 0
        
        # Adaptive parameters
        self.min_population = max(20, population_size // 2)
        self.max_population = population_size * 2
        self.current_population_size = population_size
        
        # Elite diversity tracking
        self.elite_archive = []
        self.max_archive_size = 50
        
        logger.info(f"Initialized ImprovedCEMAgent with diversity_threshold={diversity_threshold}")
    
    def update_population(self, population_rewards):
        """
        Enhanced population update with elite diversity mechanisms.
        """
        self.generation_count += 1
        
        # Calculate smoothed fitness
        current_mean_fitness = np.mean(population_rewards)
        if self.fitness_history:
            smoothed_fitness = (self.fitness_smoothing * self.fitness_history[-1] + 
                              (1 - self.fitness_smoothing) * current_mean_fitness)
        else:
            smoothed_fitness = current_mean_fitness
            
        self.fitness_history.append(smoothed_fitness)
        
        # Get elite indices
        num_elites = max(1, int(self.elite_frac * len(population_rewards)))
        elite_indices = np.argsort(population_rewards)[-num_elites:]
        
        # Extract elite parameters
        elite_params = []
        elite_rewards = []
        
        for idx in elite_indices:
            params = {}
            reward = population_rewards[idx]
            
            # Get parameters from the specific network
            for name, param in self.population[idx].named_parameters():
                params[name] = param.data.clone()
            
            elite_params.append(params)
            elite_rewards.append(reward)
        
        # Apply diversity-based elite selection
        diverse_elites = self._select_diverse_elites(elite_params, elite_rewards)
        
        # Update elite archive
        self._update_elite_archive(diverse_elites, elite_rewards)
        
        # Calculate elite diversity
        diversity_score = self._calculate_diversity(diverse_elites)
        self.diversity_history.append(diversity_score)
        
        # Adaptive population sizing
        if self.adaptive_population:
            self._adapt_population_size(diversity_score, smoothed_fitness)
        
        # Generate new population from diverse elites
        self._generate_new_population(diverse_elites)
        
        # Log generation statistics
        if self.generation_count % 5 == 0:
            logger.info(f"Generation {self.generation_count}: "
                       f"Mean Fitness={current_mean_fitness:.3f}, "
                       f"Diversity={diversity_score:.3f}, "
                       f"Population Size={self.current_population_size}")
    
    def _select_diverse_elites(self, elite_params, elite_rewards):
        """
        Select elites that maintain diversity while preserving high fitness.
        """
        if len(elite_params) <= 2:
            return elite_params
        
        # Start with the best performer
        best_idx = np.argmax(elite_rewards)
        diverse_elites = [elite_params[best_idx]]
        remaining_indices = [i for i in range(len(elite_params)) if i != best_idx]
        
        # Greedily add elites that maximize diversity
        while remaining_indices and len(diverse_elites) < len(elite_params):
            best_candidate_idx = None
            best_diversity_score = -1
            
            for idx in remaining_indices:
                candidate = elite_params[idx]
                
                # Calculate minimum distance to already selected elites
                min_distance = float('inf')
                for selected in diverse_elites:
                    distance = self._parameter_distance(candidate, selected)
                    min_distance = min(min_distance, distance)
                
                # Weight by fitness and diversity
                fitness_weight = elite_rewards[idx] / max(elite_rewards)
                diversity_weight = min_distance
                combined_score = 0.7 * fitness_weight + 0.3 * diversity_weight
                
                if combined_score > best_diversity_score:
                    best_diversity_score = combined_score
                    best_candidate_idx = idx
            
            if best_candidate_idx is not None:
                diverse_elites.append(elite_params[best_candidate_idx])
                remaining_indices.remove(best_candidate_idx)
            else:
                break
        
        return diverse_elites
    
    def _parameter_distance(self, params1, params2):
        """
        Calculate L2 distance between two parameter sets.
        """
        total_distance = 0.0
        total_elements = 0
        
        for name in params1.keys():
            if name in params2:
                diff = params1[name] - params2[name]
                total_distance += torch.sum(diff ** 2).item()
                total_elements += diff.numel()
        
        if total_elements > 0:
            return np.sqrt(total_distance / total_elements)
        else:
            return 0.0
    
    def _calculate_diversity(self, elite_params):
        """
        Calculate average pairwise diversity among elites.
        """
        if len(elite_params) <= 1:
            return 0.0
        
        distances = []
        for i in range(len(elite_params)):
            for j in range(i + 1, len(elite_params)):
                distance = self._parameter_distance(elite_params[i], elite_params[j])
                distances.append(distance)
        
        return np.mean(distances) if distances else 0.0
    
    def _update_elite_archive(self, elite_params, elite_rewards):
        """
        Maintain an archive of diverse high-performing elites across generations.
        """
        # Add new elites to archive
        for params, reward in zip(elite_params, elite_rewards):
            self.elite_archive.append({
                'params': params,
                'reward': reward,
                'generation': self.generation_count
            })
        
        # Sort by reward and maintain diversity
        self.elite_archive.sort(key=lambda x: x['reward'], reverse=True)
        
        # Remove similar elites, keeping the better ones
        filtered_archive = []
        for candidate in self.elite_archive:
            is_diverse = True
            for existing in filtered_archive:
                distance = self._parameter_distance(
                    candidate['params'], existing['params']
                )
                if distance < self.diversity_threshold:
                    is_diverse = False
                    break
            
            if is_diverse:
                filtered_archive.append(candidate)
            
            if len(filtered_archive) >= self.max_archive_size:
                break
        
        self.elite_archive = filtered_archive
    
    def _adapt_population_size(self, diversity_score, fitness_score):
        """
        Adaptively adjust population size based on diversity and fitness trends.
        """
        if len(self.diversity_history) < 3:
            return
        
        # Check diversity trend
        recent_diversity = np.mean(list(self.diversity_history)[-3:])
        
        # Check fitness trend
        recent_fitness = np.mean(list(self.fitness_history)[-3:])
        
        # Increase population if diversity is too low
        if recent_diversity < self.diversity_threshold:
            new_size = min(self.max_population, 
                          int(self.current_population_size * 1.2))
            if new_size != self.current_population_size:
                logger.info(f"Increasing population size to {new_size} due to low diversity")
                self.current_population_size = new_size
        
        # Decrease population if fitness is stagnating and diversity is high
        elif (len(self.fitness_history) >= 5 and 
              np.std(list(self.fitness_history)[-5:]) < 0.1 and 
              recent_diversity > self.diversity_threshold * 2):
            new_size = max(self.min_population, 
                          int(self.current_population_size * 0.9))
            if new_size != self.current_population_size:
                logger.info(f"Decreasing population size to {new_size} due to fitness stagnation")
                self.current_population_size = new_size
    
    def _generate_new_population(self, elite_params):
        """
        Generate new population with enhanced exploration strategies.
        """
        # Adjust population size if needed
        if len(self.population) != self.current_population_size:
            # Create new population list
            new_population = []
            for _ in range(self.current_population_size):
                net = CrafterCNN(self.observation_space, self.action_space.n)
                if self.device:
                    net = net.to(self.device)
                new_population.append(net)
            self.population = new_population
        
        # Calculate mean and std from diverse elites
        mean_params = {}
        std_params = {}
        
        # Initialize mean calculation
        for name, param in elite_params[0].items():
            mean_params[name] = torch.zeros_like(param)
            
        # Calculate mean
        for params in elite_params:
            for name, param in params.items():
                mean_params[name] += param / len(elite_params)
        
        # Calculate standard deviation with diversity boost
        for name, param in elite_params[0].items():
            variance = torch.zeros_like(param)
            for params in elite_params:
                diff = params[name] - mean_params[name]
                variance += diff ** 2 / len(elite_params)
            
            # Add minimum exploration noise
            min_std = self.noise_std * 0.5
            std_params[name] = torch.clamp(torch.sqrt(variance), min=min_std)
        
        # Generate new population
        for i, net in enumerate(self.population):
            # Use elite parameters with added noise
            elite_idx = i % len(elite_params)
            base_params = elite_params[elite_idx]
            
            # Add diversity-based noise
            diversity_factor = 1.0
            if len(self.diversity_history) > 0:
                recent_diversity = self.diversity_history[-1]
                if recent_diversity < self.diversity_threshold:
                    diversity_factor = 2.0  # Increase exploration
                elif recent_diversity > self.diversity_threshold * 3:
                    diversity_factor = 0.5  # Reduce exploration
            
            for name, param in net.named_parameters():
                if name in base_params:
                    # Sample from enhanced distribution
                    noise = torch.randn_like(param) * std_params[name] * diversity_factor
                    param.data.copy_(base_params[name] + noise)
                    
                    # Ensure parameters don't become too extreme
                    param.data.clamp_(-5.0, 5.0)
    
    def get_training_stats(self):
        """
        Get enhanced training statistics including diversity metrics.
        """
        stats = super().get_training_stats()
        
        if self.diversity_history:
            stats.update({
                'diversity_score': self.diversity_history[-1],
                'avg_diversity': np.mean(self.diversity_history),
                'population_size': self.current_population_size,
                'elite_archive_size': len(self.elite_archive),
                'generation_count': self.generation_count
            })
        
        return stats