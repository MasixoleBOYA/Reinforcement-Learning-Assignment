"""
Main experiment runner script.

This script runs all experiments in sequence:
- CEM baseline, improvement 1, improvement 2
- DQN baseline, improvement 1, improvement 2

Then generates comparison plots and final report.
"""

import os
import sys
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from experiments.train_cem import train_cem
from experiments.train_dqn import train_dqn

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def run_all_experiments():
    """Run all training experiments."""
    print("\n" + "="*80)
    print("RUNNING ALL EXPERIMENTS")
    print("="*80 + "\n")
    
    # CEM experiments
    print("Phase 1: Training CEM agents...")
    for iteration in ["baseline", "improvement_1", "improvement_2"]:
        try:
            train_cem(iteration)
        except Exception as e:
            print(f"Error training CEM {iteration}: {e}")
    
    # DQN experiments
    print("\nPhase 2: Training DQN agents...")
    for iteration in ["baseline", "improvement_1", "improvement_2"]:
        try:
            train_dqn(iteration)
        except Exception as e:
            print(f"Error training DQN {iteration}: {e}")
    
    print("\n" + "="*80)
    print("ALL EXPERIMENTS COMPLETED")
    print("="*80 + "\n")


def load_results(agent_name: str, iteration: str):
    """Load evaluation results for an agent iteration."""
    results_path = os.path.join("results", "logs", f"{agent_name}_{iteration}", "evaluation_results.json")
    
    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            return json.load(f)
    return None


def plot_comparison():
    """Generate comparison plots for all agents."""
    print("\nGenerating comparison plots...")
    
    # Create plots directory
    plots_dir = os.path.join("results", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    agents = ["cem", "dqn"]
    iterations = ["baseline", "improvement_1", "improvement_2"]
    iteration_labels = ["Baseline", "Improvement 1", "Improvement 2"]
    
    # Load all results
    results = {}
    for agent in agents:
        results[agent] = {}
        for iteration in iterations:
            results[agent][iteration] = load_results(agent, iteration)
    
    # Plot 1: Mean Reward Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(iterations))
    width = 0.35
    
    cem_rewards = [results['cem'][it]['mean_reward'] if results['cem'][it] else 0 for it in iterations]
    dqn_rewards = [results['dqn'][it]['mean_reward'] if results['dqn'][it] else 0 for it in iterations]
    
    ax.bar(x - width/2, cem_rewards, width, label='CEM', alpha=0.8)
    ax.bar(x + width/2, dqn_rewards, width, label='DQN', alpha=0.8)
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Mean Reward', fontsize=12)
    ax.set_title('Mean Reward Comparison Across Iterations', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(iteration_labels)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'reward_comparison.png'), dpi=300)
    plt.close()
    
    # Plot 2: Survival Time Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    
    cem_survival = [results['cem'][it]['mean_survival_time'] if results['cem'][it] else 0 for it in iterations]
    dqn_survival = [results['dqn'][it]['mean_survival_time'] if results['dqn'][it] else 0 for it in iterations]
    
    ax.bar(x - width/2, cem_survival, width, label='CEM', alpha=0.8)
    ax.bar(x + width/2, dqn_survival, width, label='DQN', alpha=0.8)
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Mean Survival Time (steps)', fontsize=12)
    ax.set_title('Survival Time Comparison Across Iterations', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(iteration_labels)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'survival_comparison.png'), dpi=300)
    plt.close()
    
    # Plot 3: Achievement Performance
    fig, ax = plt.subplots(figsize=(10, 6))
    
    cem_achievements = [results['cem'][it]['mean_achievements'] if results['cem'][it] else 0 for it in iterations]
    dqn_achievements = [results['dqn'][it]['mean_achievements'] if results['dqn'][it] else 0 for it in iterations]
    
    ax.bar(x - width/2, cem_achievements, width, label='CEM', alpha=0.8)
    ax.bar(x + width/2, dqn_achievements, width, label='DQN', alpha=0.8)
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Mean Achievements per Episode', fontsize=12)
    ax.set_title('Achievement Performance Across Iterations', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(iteration_labels)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'achievements_comparison.png'), dpi=300)
    plt.close()
    
    # Plot 4: Geometric Mean Achievement Rate
    fig, ax = plt.subplots(figsize=(10, 6))
    
    cem_geo_mean = [results['cem'][it]['geometric_mean_achievement_rate'] if results['cem'][it] else 0 for it in iterations]
    dqn_geo_mean = [results['dqn'][it]['geometric_mean_achievement_rate'] if results['dqn'][it] else 0 for it in iterations]
    
    ax.bar(x - width/2, cem_geo_mean, width, label='CEM', alpha=0.8)
    ax.bar(x + width/2, dqn_geo_mean, width, label='DQN', alpha=0.8)
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Geometric Mean Achievement Rate', fontsize=12)
    ax.set_title('Overall Achievement Score Across Iterations', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(iteration_labels)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'geometric_mean_comparison.png'), dpi=300)
    plt.close()
    
    print(f"Plots saved to {plots_dir}/")
    
    # Generate summary table
    generate_summary_table(results)


def generate_summary_table(results):
    """Generate summary table of all results."""
    print("\n" + "="*100)
    print("FINAL RESULTS SUMMARY")
    print("="*100)
    
    header = f"{'Agent':<15} {'Iteration':<20} {'Reward':<15} {'Survival':<15} {'Achievements':<15} {'Geo Mean':<15}"
    print(header)
    print("-"*100)
    
    for agent in ['cem', 'dqn']:
        for iteration in ['baseline', 'improvement_1', 'improvement_2']:
            res = results[agent][iteration]
            if res:
                iteration_label = iteration.replace('_', ' ').title()
                row = f"{agent.upper():<15} {iteration_label:<20} {res['mean_reward']:<15.2f} {res['mean_survival_time']:<15.2f} {res['mean_achievements']:<15.2f} {res['geometric_mean_achievement_rate']:<15.4f}"
                print(row)
        print("-"*100)
    
    print("="*100 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run all experiments")
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training and only generate plots from existing results"
    )
    
    args = parser.parse_args()
    
    if not args.skip_training:
        run_all_experiments()
    
    plot_comparison()