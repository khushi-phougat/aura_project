"""
Contextual Bandit for Autonomous Companion Pet Behavior.
Learns which actions work best conditioned on the user's facial expression context.
Uses Epsilon-Greedy / Upper Confidence Bound (UCB) with incremental sample average updates.
Supports persistent policy storage in JSON.
"""
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class ContextualBandit:
    """
    Contextual Multi-Armed Bandit where:
    - Context (State): User's facial expression ("happy", "sad", "surprised", "fearful", "neutral")
    - Actions: ["idle", "walk", "run", "jump_fall", "slide"] (autonomous cat physical behaviors)
    - Rewards: +1.0 (thumbs up / reward) or -1.0 (thumbs down / punish)
    """

    DEFAULT_ACTIONS = ["idle", "walk", "run", "jump_fall", "slide"]
    DEFAULT_CONTEXTS = ["happy", "sad", "surprised", "fearful", "neutral"]

    def __init__(
        self,
        actions: Optional[List[str]] = None,
        contexts: Optional[List[str]] = None,
        epsilon: float = 0.15,
        save_path: Optional[str] = None,
    ):
        self.actions = actions or list(self.DEFAULT_ACTIONS)
        self.contexts = contexts or list(self.DEFAULT_CONTEXTS)
        self.epsilon = epsilon

        if save_path is None:
            self.save_path = Path(__file__).parent.parent / "data" / "bandit_policy.json"
        else:
            self.save_path = Path(save_path)

        # Q-values: Q[context][action] -> float estimated expected reward
        # Action counts: N[context][action] -> int count of pulls
        self.q_values: Dict[str, Dict[str, float]] = {}
        self.action_counts: Dict[str, Dict[str, int]] = {}

        self._init_tables()
        self.load_policy()

        # Tracking state
        self.last_context: str = "neutral"
        self.last_action: str = "idle"
        self.last_exploration: bool = False
        self.total_decisions: int = 0
        self.total_rewards: int = 0

    def _init_tables(self):
        """Initializes optimistic or unbiased Q-values for all context-action pairs."""
        for ctx in self.contexts:
            if ctx not in self.q_values:
                # Default baseline slight optimism to encourage exploration (0.2)
                self.q_values[ctx] = {a: 0.2 for a in self.actions}
                self.action_counts[ctx] = {a: 0 for a in self.actions}

    def reset_policy(self):
        """Reset all learned Q-values and action counts to baseline fresh state."""
        self.q_values.clear()
        self.action_counts.clear()
        self._init_tables()
        self.total_decisions = 0
        self.total_rewards = 0
        self.save_policy()
        print("Contextual Bandit policy reset to clean baseline.")

    def select_action(self, context: str) -> Tuple[str, bool]:
        """
        Selects an autonomous action given the current facial expression context.
        Returns (action_name, is_exploring).
        """
        ctx = context.lower() if context in self.contexts else "neutral"
        self.last_context = ctx
        self.total_decisions += 1

        # Epsilon-greedy selection
        if random.random() < self.epsilon:
            action = random.choice(self.actions)
            self.last_action = action
            self.last_exploration = True
            return action, True

        # Greedily choose best action for this emotion context
        action_scores = self.q_values[ctx]
        # Break ties randomly
        max_val = max(action_scores.values())
        best_actions = [a for a, q in action_scores.items() if q == max_val]
        action = random.choice(best_actions)

        self.last_action = action
        self.last_exploration = False
        return action, False

    def update_reward(self, reward: float, context: Optional[str] = None, action: Optional[str] = None):
        """
        Updates the Q-value for the (context, action) pair using incremental reward update:
        Q(s, a) <- Q(s, a) + (reward - Q(s, a)) / N(s, a)
        """
        ctx = (context or self.last_context).lower()
        act = (action or self.last_action).lower()

        if ctx not in self.q_values:
            self._init_tables()
        if act not in self.q_values[ctx]:
            self.q_values[ctx][act] = 0.0
            self.action_counts[ctx][act] = 0

        self.action_counts[ctx][act] += 1
        n = self.action_counts[ctx][act]
        old_q = self.q_values[ctx][act]
        # Incremental average
        self.q_values[ctx][act] += (reward - old_q) / n
        self.total_rewards += 1

        # Automatically persist updated policy
        self.save_policy()

    def get_best_action_for_context(self, context: str) -> Tuple[str, float]:
        """Returns the highest-scoring action and its Q-value for a given emotion context."""
        ctx = context.lower() if context in self.contexts else "neutral"
        if ctx not in self.q_values:
            return "idle", 0.0

        scores = self.q_values[ctx]
        counts = self.action_counts.get(ctx, {})
        max_q = max(scores.values())

        # If multiple actions have the same top Q-value, break ties by:
        # 1. Total positive feedback count (action_counts)
        # 2. Or prefer non-idle actions if rewarded equally
        candidates = [a for a, q in scores.items() if abs(q - max_q) < 1e-5]
        if len(candidates) == 1:
            best_a = candidates[0]
        else:
            # Sort candidates by action count descending, then non-idle first
            best_a = max(candidates, key=lambda a: (counts.get(a, 0), 0 if a == "idle" else 1))

        return best_a, scores[best_a]

    def save_policy(self):
        """Saves bandit Q-values and counts to JSON file."""
        try:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "q_values": self.q_values,
                "action_counts": self.action_counts,
                "total_decisions": self.total_decisions,
                "total_rewards": self.total_rewards,
            }
            with open(self.save_path, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Warning: could not save bandit policy: {e}")

    def load_policy(self):
        """Loads bandit Q-values and counts from JSON file if present."""
        if not self.save_path.exists():
            return
        try:
            with open(self.save_path, "r") as f:
                data = json.load(f)
            if "q_values" in data and "action_counts" in data:
                # Merge loaded data
                for ctx, actions in data["q_values"].items():
                    if ctx not in self.q_values:
                        self.q_values[ctx] = {}
                        self.action_counts[ctx] = {}
                    for a, q in actions.items():
                        self.q_values[ctx][a] = float(q)
                        self.action_counts[ctx][a] = int(data["action_counts"].get(ctx, {}).get(a, 0))
                self.total_decisions = data.get("total_decisions", 0)
                self.total_rewards = data.get("total_rewards", 0)
                print(f"Contextual Bandit loaded policy from {self.save_path}")
        except Exception as e:
            print(f"Notice: initialized fresh bandit policy ({e})")
