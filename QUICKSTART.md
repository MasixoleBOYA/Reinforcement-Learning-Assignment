Running Experiments
Option 1: Train Individual Agents
Train PPO baseline:
bashpython experiments/train_ppo.py --iteration baseline
Train PPO with first improvement:
bashpython experiments/train_ppo.py --iteration improvement_1
Train PPO with second improvement:
bashpython experiments/train_ppo.py --iteration improvement_2
Same for DQN:
bashpython experiments/train_dqn.py --iteration baseline
python experiments/train_dqn.py --iteration improvement_1
python experiments/train_dqn.py --iteration improvement_2
Option 2: Run All Experiments at Once
bashpython run_experiments.py
This will:

Train all 6 agent configurations (PPO x 3 + DQN x 3)
Evaluate each agent
Generate comparison plots
Print summary table

Option 3: Generate Plots Only (Skip Training)
bashpython run_experiments.py --skip-training
Understanding the Improvements
Baseline

Standard algorithm with RGB observations (64x64x3)
No preprocessing
Standard rewards

Improvement 1: Observation Preprocessing

Converts RGB to grayscale (64x64x1)
Stacks 4 consecutive frames
Reduces computational cost
Helps agent learn temporal patterns

Improvement 2: Reward Shaping

All preprocessing from Improvement 1
Adds bonus rewards for unlocking achievements
Helps guide agent towards long-term goals
Note: Evaluation always uses standard rewards