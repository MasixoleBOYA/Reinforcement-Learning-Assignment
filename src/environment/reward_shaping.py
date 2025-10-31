"""
Reward Shaping Wrapper for Crafter Environment
Based on the Crafter paper insights and achievement hierarchy.
"""

import numpy as np
import gymnasium as gym
from collections import defaultdict


class CrafterRewardShaping(gym.Wrapper):
    """
    Implements intelligent reward shaping for the Crafter environment
    based on achievement hierarchy and survival metrics.
    """
    
    def __init__(self, env, shaping_scale=0.1):
        super().__init__(env)
        self.shaping_scale = shaping_scale
        
        # Achievement hierarchy based on Crafter game logic
        self.achievement_hierarchy = {
            # Early game (foundation)
            'wake_up': 1.0,
            'collect_wood': 2.0,
            'collect_stone': 2.0,
            'collect_sapling': 1.5,
            'collect_drink': 1.5,
            
            # Tool progression (critical path)
            'place_table': 3.0,
            'make_wood_pickaxe': 3.5,
            'make_wood_sword': 3.0,
            'make_stone_pickaxe': 4.0,
            'make_stone_sword': 4.0,
            
            # Resource gathering (medium-term)
            'collect_coal': 4.5,
            'collect_iron': 5.0,
            'place_furnace': 5.5,
            
            # Advanced crafting (late game)
            'make_iron_pickaxe': 6.0,
            'make_iron_sword': 6.0,
            'collect_diamond': 7.0,
            
            # Survival skills
            'eat_plant': 2.0,
            'eat_cow': 3.0,
            'defeat_zombie': 4.0,
            'defeat_skeleton': 5.0,
            
            # Building
            'place_stone': 2.5,
            'place_plant': 2.0,
        }
        
        # Track achievement progress
        self.prev_achievements = {}
        self.achievement_sequence = []
        
        # Survival and exploration rewards
        self.prev_health = 9
        self.prev_food = 9
        self.prev_drink = 9
        self.prev_energy = 9
        
        # Exploration tracking
        self.visited_positions = set()
        self.step_count = 0
        
    def reset(self, **kwargs):
        """Reset the environment and tracking variables."""
        reset_result = self.env.reset(**kwargs)
        
        # Handle both old and new Gymnasium reset API
        if isinstance(reset_result, tuple):
            obs, info = reset_result
        else:
            obs = reset_result
        self.prev_achievements = {}
        self.achievement_sequence = []
        self.prev_health = 9
        self.prev_food = 9
        self.prev_drink = 9
        self.prev_energy = 9
        self.visited_positions = set()
        self.step_count = 0
        return reset_result
        
    def step(self, action):
        """Step with reward shaping."""
        step_result = self.env.step(action)
        
        # Handle both old (4 values) and new (5 values) Gymnasium API
        if len(step_result) == 5:
            obs, reward, terminated, truncated, info = step_result
            done = terminated or truncated
        else:
            obs, reward, done, info = step_result
        
        # Original reward
        shaped_reward = reward
        
        # Achievement-based shaping
        achievement_reward = self._compute_achievement_reward(info.get('achievements', {}))
        
        # Survival-based shaping
        survival_reward = self._compute_survival_reward(info)
        
        # Exploration-based shaping
        exploration_reward = self._compute_exploration_reward(info)
        
        # Efficiency bonus (achievement sequence)
        efficiency_reward = self._compute_efficiency_reward()
        
        # Combine rewards
        shaped_reward += self.shaping_scale * (
            achievement_reward + 
            survival_reward + 
            exploration_reward + 
            efficiency_reward
        )
        
        # Update tracking
        self._update_tracking(info)
        self.step_count += 1
        
        # Add shaping info for debugging
        info['reward_shaping'] = {
            'original': reward,
            'achievement': achievement_reward,
            'survival': survival_reward,
            'exploration': exploration_reward,
            'efficiency': efficiency_reward,
            'total_shaped': shaped_reward
        }
        
        # Return in the same format as received
        if len(step_result) == 5:
            return obs, shaped_reward, terminated, truncated, info
        else:
            return obs, shaped_reward, done, info
    
    def _compute_achievement_reward(self, achievements):
        """Compute reward based on achievement progress and hierarchy."""
        reward = 0.0
        
        for achievement, count in achievements.items():
            prev_count = self.prev_achievements.get(achievement, 0)
            
            if count > prev_count:
                # New achievement unlocked
                base_reward = self.achievement_hierarchy.get(achievement, 1.0)
                
                # Bonus for achieving in sequence (tool progression)
                sequence_bonus = self._get_sequence_bonus(achievement)
                
                # Multiple achievement bonus (if applicable)
                multiple_bonus = 0.1 * (count - prev_count - 1) if count > prev_count + 1 else 0
                
                achievement_reward = base_reward + sequence_bonus + multiple_bonus
                reward += achievement_reward
                
                # Track sequence
                self.achievement_sequence.append(achievement)
        
        return reward
    
    def _get_sequence_bonus(self, achievement):
        """Bonus for achieving things in logical sequence."""
        sequence_bonuses = {
            # Tool progression bonuses
            'make_wood_pickaxe': 0.5 if 'collect_wood' in self.achievement_sequence else 0,
            'make_stone_pickaxe': 0.5 if 'make_wood_pickaxe' in self.achievement_sequence else 0,
            'make_iron_pickaxe': 0.5 if 'make_stone_pickaxe' in self.achievement_sequence else 0,
            
            # Building progression
            'place_table': 0.3 if 'collect_wood' in self.achievement_sequence else 0,
            'place_furnace': 0.3 if 'collect_stone' in self.achievement_sequence else 0,
            
            # Resource gathering efficiency
            'collect_coal': 0.2 if 'make_wood_pickaxe' in self.achievement_sequence else 0,
            'collect_iron': 0.2 if 'make_stone_pickaxe' in self.achievement_sequence else 0,
            'collect_diamond': 0.3 if 'make_iron_pickaxe' in self.achievement_sequence else 0,
        }
        
        return sequence_bonuses.get(achievement, 0)
    
    def _compute_survival_reward(self, info):
        """Reward for maintaining health and resources."""
        reward = 0.0
        
        # Health maintenance (small positive for not losing health)
        current_health = info.get('inventory', {}).get('health', 9)
        if current_health >= self.prev_health:
            reward += 0.05
        
        # Food/drink management
        current_food = info.get('inventory', {}).get('food', 9)
        current_drink = info.get('inventory', {}).get('drink', 9)
        current_energy = info.get('inventory', {}).get('energy', 9)
        
        # Bonus for maintaining resources above critical levels
        if current_food > 3:
            reward += 0.02
        if current_drink > 3:
            reward += 0.02
        if current_energy > 3:
            reward += 0.02
            
        # Penalty for letting resources get too low
        if current_food <= 2:
            reward -= 0.05
        if current_drink <= 2:
            reward -= 0.05
        if current_energy <= 2:
            reward -= 0.05
        
        return reward
    
    def _compute_exploration_reward(self, info):
        """Reward for exploring new areas."""
        reward = 0.0
        
        # Get player position
        player_pos = info.get('player_pos')
        if player_pos is not None:
            pos_tuple = tuple(player_pos)
            if pos_tuple not in self.visited_positions:
                self.visited_positions.add(pos_tuple)
                # Exploration bonus decreases over time to encourage efficiency
                exploration_bonus = max(0.01, 0.1 - self.step_count * 0.00001)
                reward += exploration_bonus
        
        return reward
    
    def _compute_efficiency_reward(self):
        """Reward for achieving milestones efficiently (time-based)."""
        reward = 0.0
        
        # Efficiency milestones
        if self.step_count < 1000:
            # Early game efficiency bonuses
            if 'make_wood_pickaxe' in self.achievement_sequence:
                reward += 0.1
            if 'place_table' in self.achievement_sequence:
                reward += 0.1
                
        if self.step_count < 2000:
            # Mid game efficiency
            if 'make_stone_pickaxe' in self.achievement_sequence:
                reward += 0.15
            if 'collect_coal' in self.achievement_sequence:
                reward += 0.1
                
        return reward
    
    def _update_tracking(self, info):
        """Update tracking variables."""
        self.prev_achievements = info.get('achievements', {}).copy()
        
        inventory = info.get('inventory', {})
        self.prev_health = inventory.get('health', self.prev_health)
        self.prev_food = inventory.get('food', self.prev_food)
        self.prev_drink = inventory.get('drink', self.prev_drink)
        self.prev_energy = inventory.get('energy', self.prev_energy)