# Reinforcement Learning Assignment: DQN vs CEM in Crafter Environment

## Project Overview

This project implements and compares Deep Q-Network (DQN) and Cross-Entropy Method (CEM) algorithms in the Crafter survival environment, with iterative improvements to demonstrate algorithmic enhancements.

## Directory Structure

```
assignment/
├── src/                           # Source code implementation
│   ├── agents/                    # Algorithm implementations
│   │   ├── cem_agent.py          # Base CEM agent
│   │   ├── cem_agent_improved.py # Enhanced CEM with diversity mechanisms
│   │   ├── dqn_agent.py          # Base DQN agent wrapper
│   │   └── dqn_agent_improved.py # Enhanced DQN with prioritized replay
│   ├── environment/               # Environment wrappers
│   │   ├── crafter_wrapper.py    # Base Crafter environment wrapper
│   │   └── reward_shaping.py     # Achievement-based reward shaping
│   ├── preprocessing/             # Observation preprocessing
│   │   └── observation_preprocessor.py
│   └── utils/                     # Utilities and evaluation
│       ├── evaluator.py          # Performance evaluation metrics
│       └── logger.py             # Training progress logging
├── config/                        # Configuration files
│   ├── cem_config.yaml           # CEM hyperparameters for all iterations
│   └── dqn_config.yaml           # DQN hyperparameters for all iterations
├── experiments/                   # Training scripts
│   ├── train_cem.py              # CEM training implementation
│   └── train_dqn.py              # DQN training implementation
├── results/                       # Training results and outputs
│   ├── logs/                     # JSON evaluation results
│   ├── models/                   # Trained models and TensorBoard logs
│   └── plots/                    # Generated comparison plots
├── docs/                         # Documentation
│   └── report.tex               # IEEE format research report
├── run_experiments.py            # Main experiment runner
└── requirements.txt              # Python dependencies
```

## Key Features

### Algorithms Implemented
- **DQN (Deep Q-Network)**: Value-based method using Stable-Baselines3
- **CEM (Cross-Entropy Method)**: Custom population-based optimization

### Non-Trivial Improvements
- **DQN Enhancements**: Double Q-Learning, Prioritized Experience Replay, Reward Shaping
- **CEM Enhancements**: Elite Diversity Selection, Adaptive Population Sizing, Reward Shaping
- **MDP Preprocessing**: Comprehensive achievement hierarchy-based reward shaping

### Evaluation Metrics
- Achievement unlock rates (22 unique achievements)
- Geometric mean of achievement rates
- Survival time
- Cumulative episode rewards

## Installation and Setup

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify Environment:**
   ```bash
   python -c "import gymnasium; import crafter; print('Environment ready')"
   ```

## Running Experiments

### Complete Experiment Suite
```bash
python run_experiments.py
```
This runs all 6 experiments (3 CEM + 3 DQN iterations) and generates comparison plots.

### Individual Algorithm Training
```bash
# Train specific CEM iteration
python experiments/train_cem.py baseline
python experiments/train_cem.py improvement_1
python experiments/train_cem.py improvement_2

# Train specific DQN iteration  
python experiments/train_dqn.py baseline
python experiments/train_dqn.py improvement_1
python experiments/train_dqn.py improvement_2
```

### Configuration Modification
Edit `config/cem_config.yaml` or `config/dqn_config.yaml` to modify hyperparameters:
- Training timesteps
- Population sizes (CEM)
- Learning rates
- Buffer sizes (DQN)
- Improvement-specific parameters

## Results and Analysis

### Training Results Location
- **Evaluation Metrics**: `results/logs/[agent_iteration]/evaluation_results.json`
- **Trained Models**: `results/models/[agent_iteration]/`
- **TensorBoard Logs**: `results/models/[agent_iteration]/tensorboard/`
- **Comparison Plots**: `results/plots/`

### Viewing Training Progress
```bash
tensorboard --logdir results/models --port 6006
```
Then open: http://localhost:6006

### Generated Plots
- `reward_comparison.png`: Mean episode rewards across all iterations
- `achievements_comparison.png`: Achievement unlock rates
- `survival_comparison.png`: Survival time comparison
- `geometric_mean_comparison.png`: Overall performance metric
- `training_curves.png`: Learning progress over time

## Implementation Details

### CEM Algorithm Features
- Population-based optimization with Gaussian parameter sampling
- Elite fraction selection for distribution updates
- Custom CNN architecture matching DQN for fair comparison
- Diversity-preserving elite selection mechanisms
- Adaptive population sizing based on performance trends

### DQN Algorithm Features
- Convolutional neural network for visual observation processing
- Experience replay buffer for stable learning
- Target network updates for training stability
- Double Q-Learning for overestimation bias reduction
- Optional prioritized experience replay for sample efficiency

### Reward Shaping Framework
- Achievement hierarchy based on Crafter game logic
- Survival incentives for health/resource management
- Exploration bonuses for area coverage
- Efficiency rewards for timely achievement unlocking
- Configurable scaling factors for different improvement iterations

## Expected Training Times

- **CEM Baseline**: ~1 hour (100K timesteps)
- **CEM Improvements**: ~1-2 hours each (100K timesteps)
- **DQN Baseline**: ~3 hours (1M timesteps)
- **DQN Improvements**: ~3-4 hours each (1M timesteps)

Total complete experiment suite: ~12-15 hours

## Technical Requirements

- Python 3.8+
- PyTorch 1.9+
- Stable-Baselines3
- Gymnasium
- Crafter environment
- TensorBoard for monitoring
- NumPy, Matplotlib, PyYAML

## Citation

This implementation is based on:
- Hafner, D. (2021). Benchmarking the Spectrum of Agent Capabilities. ICLR.
- Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. Nature.
- Rubinstein, R. Y. (1997). Optimization of computer simulation models with rare events. European Journal of Operational Research.