#!/usr/bin/env python3
"""
Script to run only DQN improvement experiments.
This allows fixing and testing just the failed DQN improvements without re-running all experiments.
"""

import os
import sys
import yaml
import logging
from pathlib import Path

# Add src to path
sys.path.append('src')

from experiments.train_dqn import train_dqn


def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )


def run_dqn_improvements():
    """Run only the DQN improvement experiments."""
    print("=" * 80)
    print("RUNNING DQN IMPROVEMENTS ONLY")
    print("=" * 80)
    
    # Load DQN configuration
    with open('config/dqn_config.yaml', 'r') as f:
        dqn_configs = yaml.safe_load(f)
    
    # Define improvements to run
    improvements = ['improvement_1', 'improvement_2']
    
    for improvement in improvements:
        print(f"\n{'=' * 60}")
        print(f"Training DQN - {improvement.upper()}")
        print(f"{'=' * 60}")
        
        try:
            config = dqn_configs[improvement]
            train_dqn(improvement, config)
            print(f"\nTraining completed for DQN - {improvement}")
            
        except Exception as e:
            print(f"Error training DQN {improvement}: {e}")
            logging.error(f"DQN {improvement} training failed", exc_info=True)
    
    print(f"\n{'=' * 80}")
    print("DQN IMPROVEMENTS COMPLETED")
    print(f"{'=' * 80}")
    
    # Generate updated plots with new results
    print("\nGenerating updated comparison plots...")
    try:
        from src.utils.plotting import generate_comparison_plots
        generate_comparison_plots()
        print("Updated plots saved to results/plots/")
    except ImportError:
        print("Warning: Could not import plotting utilities. Please run full experiment script to generate plots.")


if __name__ == "__main__":
    setup_logging()
    run_dqn_improvements()