import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import argparse
from src.environment.crafter_wrapper import make_crafter_env
from src.preprocessing.observation_preprocessor import wrap_preprocessing
from src.agents.cem_agent import create_cem_agent
from src.utils.logger import TrainingLogger
from src.utils.evaluator import evaluate_agent, save_evaluation_results, print_metrics


def train_cem(iteration: str = "baseline"):
    """
    Train CEM agent for specified iteration.
    
    Args:
        iteration: One of 'baseline', 'improvement_1', 'improvement_2'
    """
    print(f"\n{'='*60}")
    print(f"Training CEM - {iteration.upper()}")
    print(f"{'='*60}\n")
    
    # Load configuration
    config_path = os.path.join("config", "cem_config.yaml")
    with open(config_path, 'r') as f:
        all_configs = yaml.safe_load(f)
    
    config = all_configs[iteration]
    
    # Create base environment
    env = make_crafter_env(
        use_reward_shaping=config.get('reward_shaping', False),
        achievement_bonus=config.get('achievement_bonus', 10.0),
        shaping_scale=config.get('shaping_scale', 0.1)
    )
    
    # Apply preprocessing if enabled
    if config.get('use_preprocessing', False):
        env = wrap_preprocessing(
            env,
            preprocessing_type=config.get('preprocessing_type', 'grayscale_stack'),
            frame_stack=config.get('frame_stack', 4)
        )
    
    # Create save directories
    save_dir = os.path.join("results", "models", f"cem_{iteration}")
    log_dir = os.path.join("results", "logs", f"cem_{iteration}")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # Create agent
    agent = create_cem_agent(env, config, save_dir)
    
    # Train agent (CEM doesn't use stable-baselines3 callbacks)
    print("Starting training...")
    agent.train(
        total_timesteps=config['total_timesteps'],
        callback=None
    )
    
    # Save trained model
    agent.save(f"cem_{iteration}_final")
    
    # Evaluate agent
    print("\nEvaluating trained agent...")
    eval_env = make_crafter_env(use_reward_shaping=False)  # Evaluate without reward shaping
    
    if config.get('use_preprocessing', False):
        eval_env = wrap_preprocessing(
            eval_env,
            preprocessing_type=config.get('preprocessing_type', 'grayscale_stack'),
            frame_stack=config.get('frame_stack', 4)
        )
    
    metrics = evaluate_agent(agent, eval_env, n_episodes=100)
    
    # Save and print results
    results_path = os.path.join("results", "logs", f"cem_{iteration}", "evaluation_results.json")
    save_evaluation_results(metrics, results_path)
    print_metrics(metrics, title=f"CEM {iteration.upper()} - Evaluation Results")
    
    env.close()
    eval_env.close()
    
    print(f"\nTraining completed for CEM - {iteration}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CEM agent")
    parser.add_argument(
        "--iteration",
        type=str,
        default="baseline",
        choices=["baseline", "improvement_1", "improvement_2"],
        help="Which iteration to train"
    )
    
    args = parser.parse_args()
    train_cem(args.iteration)