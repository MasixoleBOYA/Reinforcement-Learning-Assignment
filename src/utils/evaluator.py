import numpy as np
import gymnasium as gym
from typing import Dict, List, Tuple
from collections import defaultdict
import json
import os


def evaluate_agent(agent, env: gym.Env, n_episodes: int = 100) -> Dict:
    """
    Evaluate agent performance.
    
    Args:
        agent: Trained agent
        env: Environment to evaluate on
        n_episodes: Number of episodes to evaluate
        
    Returns:
        Dictionary containing evaluation metrics
    """
    episode_rewards = []
    episode_lengths = []
    achievement_counts = defaultdict(int)
    total_achievements_per_episode = []
    
    print(f"Evaluating agent for {n_episodes} episodes...")
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        episode_achievements = set()
        done = False
        
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_length += 1
            done = terminated or truncated
            
            # Track achievements
            if 'achievements' in info:
                for achievement, unlocked in info['achievements'].items():
                    if unlocked:
                        achievement_counts[achievement] += 1
                        episode_achievements.add(achievement)
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        total_achievements_per_episode.append(len(episode_achievements))
        
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}/{n_episodes} completed")
    
    # Compute metrics
    metrics = compute_metrics(
        episode_rewards,
        episode_lengths,
        achievement_counts,
        total_achievements_per_episode,
        n_episodes
    )
    
    return metrics


def compute_metrics(episode_rewards: List[float],
                   episode_lengths: List[int],
                   achievement_counts: Dict[str, int],
                   total_achievements: List[int],
                   n_episodes: int) -> Dict:
    """
    Compute evaluation metrics.
    
    Args:
        episode_rewards: List of episode rewards
        episode_lengths: List of episode lengths
        achievement_counts: Dictionary of achievement unlock counts
        total_achievements: List of total achievements per episode
        n_episodes: Number of evaluation episodes
        
    Returns:
        Dictionary of computed metrics
    """
    # Achievement unlock rates
    achievement_rates = {
        achievement: count / n_episodes
        for achievement, count in achievement_counts.items()
    }
    
    # Geometric mean of achievement unlock rates
    rates = list(achievement_rates.values())
    if len(rates) > 0:
        geometric_mean = np.exp(np.mean(np.log(np.array(rates) + 1e-10)))
    else:
        geometric_mean = 0.0
    
    metrics = {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'mean_survival_time': np.mean(episode_lengths),
        'std_survival_time': np.std(episode_lengths),
        'mean_achievements': np.mean(total_achievements),
        'std_achievements': np.std(total_achievements),
        'geometric_mean_achievement_rate': geometric_mean,
        'achievement_rates': achievement_rates,
        'total_unique_achievements': len(achievement_counts)
    }
    
    return metrics


def save_evaluation_results(metrics: Dict, save_path: str):
    """Save evaluation results to JSON file."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Evaluation results saved to {save_path}")


def print_metrics(metrics: Dict, title: str = "Evaluation Results"):
    """Print evaluation metrics in readable format."""
    print(f"\n{'='*60}")
    print(f"{title:^60}")
    print(f"{'='*60}")
    print(f"Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
    print(f"Mean Survival Time: {metrics['mean_survival_time']:.2f} ± {metrics['std_survival_time']:.2f}")
    print(f"Mean Achievements: {metrics['mean_achievements']:.2f} ± {metrics['std_achievements']:.2f}")
    print(f"Geometric Mean Achievement Rate: {metrics['geometric_mean_achievement_rate']:.4f}")
    print(f"Total Unique Achievements Unlocked: {metrics['total_unique_achievements']}/22")
    print(f"{'='*60}\n")