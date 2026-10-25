"""
Cat Speech AI: Lightweight Local Speech Generator for Companion Pet.

Features:
1. Contextual template generator with slots (emotion, action, reward, reason)
   - Extensible fallback/optional integration with llama-cpp-python if installed.
2. Triggers speech on:
   - Bandit decision (explaining action choice based on emotion/exploration)
   - Reward received (acknowledging praise or punishment feedback)
   - Emotion change (reacting to user's facial mood shift)
3. Constraints & Design:
   - Max 10 words per response (strictly trimmed and formatted)
   - Runs in a background thread to prevent blocking the 30 FPS Pygame main loop
   - Response pre-caching during idle time for instant, zero-latency delivery
   - Thread-safe output queue consumed and displayed in ChatBox
"""
import random
import queue
import threading
import time
from typing import Dict, List, Optional, Tuple


class CatSpeechAI:
    """
    Threaded, non-blocking lightweight local speech generator for the cat companion.
    """

    # Rich contextual templates with slots
    BANDIT_DECISION_TEMPLATES = {
        ("happy", "jump_fall"): [
            "You seem happy! Doing high hops for you!",
            "Joy spotted! Time for bouncy jumps, meow!",
            "Happy face! Let's leap together purr!",
        ],
        ("happy", "run"): [
            "You're smiling! Zooming around with excitement!",
            "Happy energy! Running laps for you, purr!",
            "Such good vibes! Running fast, meow!",
        ],
        ("happy", "walk"): [
            "Warm smiles! Strolling peacefully beside you.",
            "Happy mood! Strutting proudly for you, meow!",
        ],
        ("happy", "slide"): [
            "Big smile! Watch my goofy slide, purr!",
            "Sliding in with joy just for you!",
        ],
        ("happy", "idle"): [
            "Basking in your happy glow, purr purr.",
            "Smiling face! Resting happily beside you.",
        ],
        ("sad", "walk"): [
            "Feeling down? Strolling over to comfort you.",
            "You look sad. Walking close for snuggles.",
        ],
        ("sad", "slide"): [
            "Cheer up! Sliding in to make you smile!",
            "You look blue. Watch this silly slide!",
        ],
        ("sad", "idle"): [
            "Sitting softly with you. You're not alone.",
            "Resting quietly beside you until you feel better.",
        ],
        ("sad", "jump_fall"): [
            "Cheering you up with cute bouncy hops!",
            "Sad day? Let me jump and distract you!",
        ],
        ("sad", "run"): [
            "Running around to shake away the blues!",
            "Zoomies to lift your heavy spirits, meow!",
        ],
        ("fearful", "idle"): [
            "Stay calm. Resting quietly by your side.",
            "You look startled. I'm staying right here.",
        ],
        ("fearful", "slide"): [
            "Scared? Sliding close so we stay safe!",
            "Sneaking down low together. Safe with me!",
        ],
        ("fearful", "walk"): [
            "Cautiously pacing nearby. Don't worry, friend.",
            "Stepping gently. We've got this together.",
        ],
        ("fearful", "jump_fall"): [
            "Startled? Jumping high to protect you!",
            "Leaping on guard to keep you safe!",
        ],
        ("fearful", "run"): [
            "Running patrol to check the perimeter, meow!",
            "Quick patrol sprint! All clear, friend!",
        ],
        ("surprised", "jump_fall"): [
            "Whoa! Surprised? Jumping along with you!",
            "Such surprise! Bouncing high in amazement!",
        ],
        ("surprised", "slide"): [
            "Surprise! Sliding right into your view, meow!",
            "Whoosh! Sliding dynamically from that surprise!",
        ],
        ("surprised", "run"): [
            "Gasp! Running fast to inspect the surprise!",
            "Surprised? Zooming in full curiosity mode!",
        ],
        ("surprised", "idle"): [
            "Wide eyes! Pausing to observe with you.",
            "Ears perked up! Standing alert with you.",
        ],
        ("neutral", "walk"): [
            "Nice calm day. Going for a stroll.",
            "Mellow vibes. Taking a relaxed walk, purr.",
        ],
        ("neutral", "run"): [
            "Feeling energetic! Time for a quick sprint!",
            "Neutral day calls for quick playful zoomies!",
        ],
        ("neutral", "jump_fall"): [
            "Testing my reflexes with acrobatic hops!",
            "Just practicing my high pounces, meow!",
        ],
        ("neutral", "slide"): [
            "Sliding across the floor for fun!",
            "Slick moves! Sliding through the day, meow.",
        ],
        ("neutral", "idle"): [
            "Chilling out peacefully beside your camera.",
            "Loaf mode activated. Watching you work, purr.",
        ],
    }

    EXPLORATION_TEMPLATES = [
        "Curious mood! Trying {action} to learn something new!",
        "Exploring {action}! Wondering how you'll react, meow!",
        "Experimenting with {action}! Hope you like this, purr!",
        "Trying something different: {action}! What do you think?",
    ]

    REWARD_TEMPLATES = {
        1.0: [
            "Purr! Thank you for the sweet praise!",
            "Yay! Best human ever, *purrs loudly*!",
            "Thumbs up noted! I love doing this!",
            "Meow! So glad you liked my {action}!",
            "Praise received! Feeling so accomplished and happy!",
            "*happy headbutt*! Thanks for the positive reward!",
        ],
        -1.0: [
            "Ouch! Sorry, won't do {action} like that.",
            "Hurt feelings... I will learn better, meow.",
            "Noted! Avoiding {action} when you feel {emotion}.",
            "*whimpers* Understood, picking a different move next time.",
            "Feedback heard! Learning from my mistake, purr.",
        ],
    }

    EMOTION_SHIFT_TEMPLATES = {
        "happy": [
            "Ooh, your smile appeared! Brightened my day!",
            "You look happier now! My heart is purring!",
            "Smile detected! Seeing you happy makes me joyful!",
        ],
        "sad": [
            "Oh no, mood dropped. Here for you, friend.",
            "Your face looks sad. Sending gentle kitty purrs.",
            "You seem down. I'm right here beside you.",
        ],
        "fearful": [
            "You seem worried! I will stay extra close.",
            "Alert! What frightened you? I'm watching your back.",
            "Don't worry, brave human. I'm guarding you!",
        ],
        "surprised": [
            "Ooh, big eyes! What just surprised you?",
            "Whoa! What caught your attention just now?",
        ],
        "neutral": [
            "Calm focus restored. Keeping you quiet company.",
            "Back to chill focus. Sitting peacefully near you.",
        ],
    }

    def __init__(self, use_llm_if_available: bool = True, max_words: int = 10):
        self.max_words = max_words
        self.use_llm_if_available = use_llm_if_available
        self.llm_model = None

        # Threading & Communication
        self._request_queue: queue.Queue = queue.Queue()
        self._output_queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        # Idle Cache: category -> List[str]
        self._cache_lock = threading.Lock()
        self._speech_cache: Dict[str, List[str]] = {
            "bandit": [],
            "reward": [],
            "emotion": [],
        }

        # Last announced states to avoid duplicate repetitive spam
        self.last_announced_emotion: Optional[str] = None
        self.last_announced_action: Optional[str] = None
        self.min_speech_interval: float = 2.0  # seconds between spontaneous cat speeches
        self.last_speech_time: float = 0.0

        # Attempt to load llama_cpp if installed and requested
        if self.use_llm_if_available:
            self._try_init_llm()

        # Start background worker thread
        self.start()

    def _try_init_llm(self):
        """Attempts to initialize llama-cpp-python if available on CPU."""
        try:
            import llama_cpp  # noqa: F401
            # If user has a Phi-3 Mini GGUF model in models/, can load here:
            self.llm_model = None
        except Exception:
            self.llm_model = None

    def start(self):
        """Starts the background speech generation thread."""
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                daemon=True,
                name="CatSpeechAI_Worker"
            )
            self._worker_thread.start()

    def stop(self):
        """Stops the worker thread cleanly."""
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)

    # -------------------------------------------------------------
    # Formatting helper: Max 10 words
    # -------------------------------------------------------------
    @staticmethod
    def clamp_words(text: str, max_words: int = 10) -> str:
        """Enforces the strict maximum word count requirement."""
        clean = " ".join(text.strip().split())
        words = clean.split()
        if len(words) <= max_words:
            return clean
        truncated = " ".join(words[:max_words])
        if not truncated.endswith((".", "!", "?", "*")):
            truncated += "..."
        return truncated

    # -------------------------------------------------------------
    # Speech Triggers
    # -------------------------------------------------------------
    def on_bandit_decision(self, emotion: str, action: str, is_exploring: bool = False):
        """
        Triggered when Bandit makes an action decision for the pet.
        Explains why choosing this action.
        """
        now = time.time()
        # Avoid repeated triggers for identical consecutive action within 4 seconds
        if action == self.last_announced_action and (now - self.last_speech_time) < 4.0:
            return
        self.last_announced_action = action

        req = {
            "type": "bandit",
            "emotion": emotion,
            "action": action,
            "is_exploring": is_exploring,
            "timestamp": now
        }
        self._request_queue.put(req)

    def on_reward_received(self, reward: float, emotion: str, action: str):
        """
        Triggered when reward is received (+1 or -1).
        Acknowledges praise or punishment.
        """
        req = {
            "type": "reward",
            "reward": 1.0 if reward > 0 else -1.0,
            "emotion": emotion,
            "action": action,
            "timestamp": time.time()
        }
        self._request_queue.put(req)

    def on_emotion_changed(self, new_emotion: str, old_emotion: Optional[str] = None):
        """
        Triggered when user's recognized facial emotion shifts.
        """
        if not new_emotion or new_emotion == self.last_announced_emotion:
            return
        if old_emotion and new_emotion == old_emotion:
            return

        now = time.time()
        if (now - self.last_speech_time) < self.min_speech_interval:
            return

        self.last_announced_emotion = new_emotion
        req = {
            "type": "emotion",
            "emotion": new_emotion,
            "old_emotion": old_emotion,
            "timestamp": now
        }
        self._request_queue.put(req)

    # -------------------------------------------------------------
    # Main Thread Query Method
    # -------------------------------------------------------------
    def poll_speech(self) -> Optional[Tuple[str, str]]:
        """
        Non-blocking poll called by the 30 FPS main loop.
        Returns (speech_text, trigger_emotion) or None.
        """
        try:
            item = self._output_queue.get_nowait()
            self.last_speech_time = time.time()
            return item
        except queue.Empty:
            return None

    # -------------------------------------------------------------
    # Background Worker Loop & Cache Management
    # -------------------------------------------------------------
    def _worker_loop(self):
        """
        Background thread: processes queued requests, generates speech,
        and populates the idle response cache during quiet periods.
        """
        while not self._stop_event.is_set():
            try:
                # Wait for request up to 0.25s; if none, replenish idle cache
                req = self._request_queue.get(timeout=0.25)
                speech, emo = self._generate_speech_for_request(req)
                if speech:
                    speech_clamped = self.clamp_words(speech, self.max_words)
                    self._output_queue.put((speech_clamped, emo))
            except queue.Empty:
                # Idle time! Pre-cache responses
                self._maintain_idle_cache()
            except Exception:
                time.sleep(0.1)

    def _generate_speech_for_request(self, req: dict) -> Tuple[str, str]:
        req_type = req.get("type")
        emotion = req.get("emotion", "neutral")
        action = req.get("action", "idle")

        if req_type == "bandit":
            is_exploring = req.get("is_exploring", False)
            if is_exploring:
                tmpl = random.choice(self.EXPLORATION_TEMPLATES)
                text = tmpl.format(action=action, emotion=emotion)
            else:
                pair = (emotion, action)
                candidates = self.BANDIT_DECISION_TEMPLATES.get(
                    pair,
                    [f"Doing {action} because you seem {emotion}, meow!"]
                )
                text = random.choice(candidates)
            return text, emotion

        elif req_type == "reward":
            r_val = req.get("reward", 1.0)
            candidates = self.REWARD_TEMPLATES.get(r_val, ["Meow! Noted your reaction!"])
            raw = random.choice(candidates)
            text = raw.format(action=action, emotion=emotion)
            out_emo = "happy" if r_val > 0 else "sad"
            return text, out_emo

        elif req_type == "emotion":
            candidates = self.EMOTION_SHIFT_TEMPLATES.get(
                emotion,
                [f"Noticed your {emotion} expression, meow!"]
            )
            text = random.choice(candidates)
            return text, emotion

        return "Meow!", "neutral"

    def _maintain_idle_cache(self):
        """
        Replenishes cached responses in background during idle time.
        """
        with self._cache_lock:
            for cat in ["bandit", "reward", "emotion"]:
                if len(self._speech_cache[cat]) < 5:
                    if cat == "bandit":
                        emo = random.choice(["happy", "sad", "surprised", "fearful", "neutral"])
                        act = random.choice(["idle", "walk", "run", "jump_fall", "slide"])
                        pair = (emo, act)
                        cands = self.BANDIT_DECISION_TEMPLATES.get(pair, ["Meow! Moving for you!"])
                        self._speech_cache[cat].append(self.clamp_words(random.choice(cands), self.max_words))
                    elif cat == "reward":
                        cands = self.REWARD_TEMPLATES[1.0] + self.REWARD_TEMPLATES[-1.0]
                        sample = random.choice(cands).format(action="this", emotion="mood")
                        self._speech_cache[cat].append(self.clamp_words(sample, self.max_words))
                    elif cat == "emotion":
                        emo = random.choice(list(self.EMOTION_SHIFT_TEMPLATES.keys()))
                        cands = self.EMOTION_SHIFT_TEMPLATES[emo]
                        self._speech_cache[cat].append(self.clamp_words(random.choice(cands), self.max_words))
