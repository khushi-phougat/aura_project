"""
AURA Mesa Agent Simulation & Multi-Agent Swarm with Bandit Learning & Mood Contagion.
Supports Mesa 3.x Agent and Model classes.
Integrates PetAnimator, bandit action selection, and spatial mood contagion.
"""
import random
import numpy as np
import pygame
import mesa

from pet_animator import PetAnimator

class AuraPetAgent(mesa.Agent):
    """
    AURA Virtual Companion agent with bandit learning, mood dynamics,
    and modular procedural visual animation.
    """
    def __init__(self, model, agent_id: int, x: float = 0.0, y: float = 0.0, initial_mood: float = 0.7):
        # Support Mesa 3.x Agent initialization
        super().__init__(model)
        self.agent_id = agent_id
        self.x = float(x)
        self.y = float(y)
        self.target_x = float(x)
        self.target_y = float(y)

        # Emotion & Mood
        self.mood = float(initial_mood) # 0.0 (sad) to 1.0 (happy)
        self.emotion = "happy" if self.mood > 0.6 else ("neutral" if self.mood > 0.35 else "sad")
        self.action = "approach"

        # Multi-armed bandit for action learning (actions: approach, perch, follow, hide)
        self.bandit_actions = ["approach", "perch", "follow", "hide"]
        # Q-values (estimated rewards) and action counts
        self.q_values = {a: 0.5 for a in self.bandit_actions}
        self.action_counts = {a: 0 for a in self.bandit_actions}
        self.epsilon = 0.15 # exploration probability
        self.last_selected_action = "approach"

        # Animator component
        self.animator = PetAnimator()

        # Mood contagion color tint
        self.current_tint = np.array([255.0, 255.0, 255.0], dtype=np.float32)

    def select_bandit_action(self) -> str:
        """Epsilon-greedy bandit selection for autonomous pet behavior"""
        if random.random() < self.epsilon:
            return random.choice(self.bandit_actions)
        # Greedily pick action with highest estimated reward
        best_action = max(self.bandit_actions, key=lambda a: self.q_values[a])
        return best_action

    def update_bandit_reward(self, action: str, reward: float):
        """Update Q-value with reinforcement signal (kept purely unchanged)"""
        self.action_counts[action] += 1
        n = self.action_counts[action]
        self.q_values[action] += (reward - self.q_values[action]) / n

    def step(self):
        """Mesa model step for behavior & mood update"""
        # Periodic behavior selection
        if random.random() < 0.04:
            self.action = self.select_bandit_action()
            self.last_selected_action = self.action

        # Update emotion based on current mood
        if self.mood > 0.6:
            self.emotion = "happy"
        elif self.mood < 0.35:
            self.emotion = "sad"
        else:
            self.emotion = "neutral"

        # Slow natural mood drift / recovery toward neutral
        self.mood += (0.5 - self.mood) * 0.005


class AuraPetModel(mesa.Model):
    """
    Multi-agent environment managing agents, spatial distance, and mood contagion.
    """
    def __init__(self, num_agents: int = 3, width: int = 1280, height: int = 720):
        super().__init__()
        self.num_agents = num_agents
        self.width = width
        self.height = height
        self.agents_list = []

        # Create agents positioned across screen
        spread_x = [width * 0.3, width * 0.5, width * 0.7]
        for i in range(num_agents):
            px = spread_x[i % len(spread_x)]
            py = height * 0.6 + random.uniform(-40, 40)
            initial_mood = 0.25 if i == 0 else 0.75 # Agent 0 starts sad to show contagion
            agent = AuraPetAgent(self, agent_id=i, x=px, y=py, initial_mood=initial_mood)
            self.agents_list.append(agent)

    def update_mood_contagion(self, dt: float, distance_threshold: float = 100.0, mood_threshold: float = 0.4):
        """
        Mood Contagion Visualization:
        When agent.mood < threshold, nearby agents within 100px lerp color tint
        toward blue (using BLEND_RGBA_MULT).
        Smooth 500ms transitions between states.
        """
        # Target blue tint: RGB (100, 149, 237) - Cornflower / deep blue filter
        BLUE_TINT = np.array([120.0, 160.0, 255.0], dtype=np.float32)
        WHITE_TINT = np.array([255.0, 255.0, 255.0], dtype=np.float32)

        # Check proximity between all agents
        for i, a1 in enumerate(self.agents_list):
            is_affected = False
            # If the agent itself is sad
            if a1.mood < mood_threshold:
                is_affected = True
            else:
                # Check if any nearby agent is sad
                for j, a2 in enumerate(self.agents_list):
                    if i != j and a2.mood < mood_threshold:
                        dist = np.hypot(a1.x - a2.x, a1.y - a2.y)
                        if dist <= distance_threshold:
                            is_affected = True
                            # Nearby sad agent also drags down mood slightly
                            a1.mood = max(0.1, a1.mood - 0.05 * dt)
                            break

            target_tint = BLUE_TINT if is_affected else WHITE_TINT

            # Lerp smoothly over 500ms (rate ~ dt / 0.5)
            lerp_factor = min(1.0, dt / 0.5)
            a1.current_tint += (target_tint - a1.current_tint) * lerp_factor
            a1.animator.set_mood_tint((int(a1.current_tint[0]), int(a1.current_tint[1]), int(a1.current_tint[2])))

    def step(self):
        """Step all agents in Mesa simulation"""
        for agent in self.agents_list:
            agent.step()
