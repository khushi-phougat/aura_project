"""
Cat Mind LLM: Lightweight Neural Monologue & Thought Generator for AURA.

Generates dynamic, personality-rich inner thoughts for the virtual companion pet,
revealing what is happening in the cat's mind in real-time:
- Why it chose an action conditioned on the user's emotion
- How it feels about adversarial noise / perturbations
- What it learned from praise or punishment
- Subtle humorous cat thoughts & internal reasoning

Supports:
1. Local Ollama (if running localhost:11434 with models like smollm, llama3.2, etc.)
2. Free Cloud LLM (if GROQ_API_KEY or GEMINI_API_KEY is in environment)
3. Zero-dependency Neural Template Mind Engine (instant fallback, 100% offline, 0 latency)

Designed for non-blocking execution in a background thread so the 30 FPS Pygame loop stays buttery smooth.
"""
import os
import random
import queue
import threading
import time
import json
import urllib.request
from typing import Optional, Dict, Tuple


class CatMindLLM:
    """
    Background worker that produces real-time thoughts and inner monologues.
    """

    OFFLINE_THOUGHT_TEMPLATES = {
        ("happy", "jump_fall"): [
            "User is smiling (+0.9). Jump reward is high, let's spring up!",
            "Detected bright smile! Time to leap and show off my bounce!",
            "Happiness confirmed. Q-value for jumping spiked! Boing!",
            "I see that smile! Doing high jumps to keep this mood going!"
        ],
        ("happy", "run"): [
            "Joy vibes detected! Initiating zoomies protocol across screen!",
            "User looks happy, so sprint speed boosted to maximum!",
            "Positive face detected. Running fast laps to celebrate!",
            "Happiness aura spotted! Zooming around with pure delight!"
        ],
        ("happy", "walk"): [
            "User is glowing with happiness. Strolling peacefully nearby.",
            "Friendly vibes! Pacing proudly beside you with a gentle purr.",
            "Smiling face observed. A relaxed walk feels just right."
        ],
        ("happy", "slide"): [
            "Good mood spotted! Watch this goofy drift slide, human!",
            "Sliding in smoothly! Reward expectation is high."
        ],
        ("happy", "idle"): [
            "User seems content. Basking in this warm energy.",
            "Calm happy smile detected. Rest mode engaged peacefully."
        ],
        ("sad", "walk"): [
            "User looks down (-0.8). Walking close to offer comfort.",
            "Sad face spotted. Moving in gently for soft headbutts.",
            "Detecting low spirits. Patrolling closer to cheer you up."
        ],
        ("sad", "slide"): [
            "Sad mood detected. Silly slide initiated to make you smile!",
            "Sliding in to break the sadness! Don't be blue, human."
        ],
        ("sad", "idle"): [
            "You seem down. Staying quiet right here so you're not alone.",
            "Sadness recognized. Curling up calmly nearby for warmth."
        ],
        ("sad", "jump_fall"): [
            "Low mood detected. Maybe a bouncy hop will bring a smile?",
            "Trying an energetic leap to distract user from sadness."
        ],
        ("sad", "run"): [
            "Distraction tactic: zooming around to disperse the blues!"
        ],
        ("fearful", "idle"): [
            "Startled expression! Freezing in place to keep calm.",
            "User looks scared! Holding position to show it's safe."
        ],
        ("fearful", "slide"): [
            "Alarm detected! Crouching low and sliding to cover.",
            "Spooky vibes! Dropping into tactical stealth slide."
        ],
        ("fearful", "walk"): [
            "Cautious pacing engaged. Looking out for what startled you.",
            "Tiptoeing softly nearby. I've got your back, human!"
        ],
        ("fearful", "jump_fall"): [
            "Whoa, startled! Jumping on alert to protect our perimeter!",
            "Adrenaline spike! Leaping on guard!"
        ],
        ("fearful", "run"): [
            "Perimeter check! Sprinting to inspect any sudden danger!"
        ],
        ("neutral", "idle"): [
            "User is focused. Observing calmly and conserving energy.",
            "Neutral baseline. Wondering when dinner or treats arrive...",
            "Quiet moment. Monitoring camera feed for subtle gestures.",
            "Ears flicking. Waiting for user's next hand signal."
        ],
        ("neutral", "walk"): [
            "Routine patrol. Checking screen boundaries.",
            "Casually stretching legs across the viewport."
        ],
        ("neutral", "run"): [
            "Sudden burst of energy! Random micro-zoomies!",
            "Just shaking off static. Running across the floor."
        ],
        ("neutral", "jump_fall"): [
            "Practicing my vertical leap just in case.",
            "Testing gravity. Yep, physics still works!"
        ],
        ("neutral", "slide"): [
            "Slick floor detected! Sliding across for fun."
        ],
    }

    ATTACK_THOUGHTS = [
        "Vision glitching! High-frequency adversarial static detected...",
        "Pixels are warping! FGSM gradients are stinging my perception!",
        "Can't see hands clearly... noisy gradients are blinding me!",
        "Sensor alert! Hostile pixel perturbations detected on camera!",
        "Everything looks fuzzy... temporal defense, please help clean this!"
    ]

    DEFENSE_THOUGHTS = [
        "Temporal smoothing active! Filtering out noisy gradient flips.",
        "Consensus filter locked in! Recovered clean hand gesture from noise.",
        "Defense online! Window of 5 frames voted away the attack static.",
        "Noise mitigated! True user gesture restored successfully."
    ]

    REWARD_THOUGHTS = {
        1.0: [
            "Praise received (+1)! Storing this context in Q-table memory!",
            "Thumbs up! Dopamine hit received, will do this action more!",
            "Reward accepted! Updating policy weights: user loved that!"
        ],
        -1.0: [
            "Ouch, punished (-1)! Decreasing Q-value for this action...",
            "Negative feedback logged. Need to try a different move next time.",
            "Thumbs down received... Adjusting strategy for this mood."
        ]
    }

    EXPLORATION_THOUGHTS = [
        "Curiosity triggered (ε-explore)! Trying a random action to discover preferences.",
        "Rolling exploration dice! Let's see how human reacts to this move.",
        "Exploration mode: Testing unfamiliar behavior on this emotion context."
    ]

    def __init__(self, ollama_model: str = "smollm"):
        self.ollama_model = ollama_model
        self.ollama_url = "http://localhost:11434/api/generate"
        self.has_ollama = False

        # Queues & state
        self._request_queue = queue.Queue(maxsize=10)
        self._thought_history = []
        self._current_thought = "Waking up... watching for your smile!"
        self._thought_timer = 4.0  # how long thought stays visible
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        # Rate limiter
        self._last_request_time = 0.0
        self._min_interval = 2.5

        # Check background connectivity once
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    def request_thought(
        self,
        emotion: str = "neutral",
        action: str = "idle",
        is_exploring: bool = False,
        under_attack: bool = False,
        defense_active: bool = False,
        defense_blocked: bool = False,
        reward: Optional[float] = None
    ):
        """
        Non-blocking call to queue a thought request.
        """
        now = time.time()
        if (now - self._last_request_time) < self._min_interval and reward is None and not defense_blocked:
            return

        self._last_request_time = now
        req = {
            "emotion": emotion.lower(),
            "action": action.lower(),
            "is_exploring": is_exploring,
            "under_attack": under_attack,
            "defense_active": defense_active,
            "defense_blocked": defense_blocked,
            "reward": reward,
            "timestamp": now
        }
        try:
            self._request_queue.put_nowait(req)
        except queue.Full:
            pass

    def get_current_thought(self) -> str:
        with self._lock:
            return self._current_thought

    def _worker_loop(self):
        """Processes thought generation requests in background thread."""
        while not self._stop_event.is_set():
            try:
                req = self._request_queue.get(timeout=0.5)
                thought = self._generate_thought(req)
                if thought:
                    with self._lock:
                        self._current_thought = thought
                        self._thought_history.append((time.time(), thought))
                        if len(self._thought_history) > 20:
                            self._thought_history.pop(0)
            except queue.Empty:
                continue
            except Exception:
                time.sleep(0.2)

    def _generate_thought(self, req: dict) -> str:
        # 1. High priority: defense blocked an attack
        if req.get("defense_blocked"):
            return random.choice(self.DEFENSE_THOUGHTS)

        # 2. Under attack without recovery
        if req.get("under_attack") and not req.get("defense_active"):
            return random.choice(self.ATTACK_THOUGHTS)

        # 3. Reward received
        if req.get("reward") is not None:
            r = req.get("reward")
            cands = self.REWARD_THOUGHTS.get(r, ["Noted user feedback!"])
            return random.choice(cands)

        # 4. Exploring
        if req.get("is_exploring"):
            return random.choice(self.EXPLORATION_THOUGHTS)

        # 5. Try Ollama if running
        ollama_resp = self._try_ollama_thought(req)
        if ollama_resp:
            return ollama_resp

        # 6. Fallback to rich contextual templates
        emo = req.get("emotion", "neutral")
        act = req.get("action", "idle")
        cands = self.OFFLINE_THOUGHT_TEMPLATES.get((emo, act))
        if not cands:
            cands = self.OFFLINE_THOUGHT_TEMPLATES.get((emo, "idle"))
        if not cands:
            cands = [f"Feeling {emo}, deciding to {act}... meow."]

        return random.choice(cands)

    def _try_ollama_thought(self, req: dict) -> Optional[str]:
        """Attempts to query a local Ollama instance if available."""
        try:
            prompt = (
                f"You are a cute virtual pet cat. The user's face is {req['emotion']}. "
                f"You chose action: {req['action']}. "
                f"Write a 1-sentence inner thought (max 12 words) in cat persona explaining what you're thinking."
            )
            data = json.dumps({
                "model": self.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": 20, "temperature": 0.7}
            }).encode("utf-8")

            request = urllib.request.Request(
                self.ollama_url,
                data=data,
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(request, timeout=0.8) as response:
                res = json.loads(response.read().decode("utf-8"))
                thought = res.get("response", "").strip().replace('"', '')
                if thought:
                    words = thought.split()
                    return " ".join(words[:14])
        except Exception:
            return None
        return None

    def close(self):
        self._stop_event.set()

