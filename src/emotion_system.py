"""
Emotion Duration State Machine for AURA Pet System.

Specifications:
1. Timing parameters:
   - emotion_duration: 4.0 seconds (how long to show expression)
   - emotion_cooldown: 1.0 second (minimum gap between different emotions)
   - fade_in_time: 0.2 seconds (smooth transition in)
   - fade_out_time: 0.5 seconds (smooth transition back to idle)

2. Logic:
   - When emotion detected (e.g., "happy"):
     * Play corresponding animation (jump for happy, fall for sad, hurt for fearful)
     * Start 4.0 second timer
     * If same emotion detected again while active: Reset timer to 4.0s (stay happy while user keeps smiling)
     * If different emotion detected: Wait 1.0s cooldown, then switch
     * If neutral detected: Fade out over 0.5s, return to idle/base action
     * After 4.0s expires: Return to base action (approach/follow/hide) or idle if no action

3. Priority Rules & Visual Logic:
   - If bandit action is "hide": Always show slide/idle animation regardless of emotion (hide overrides)
   - If bandit action is "approach" or "follow" (moving):
     * Show walk/run animation + emotion color tint (yellow=happy, blue=sad, red=fearful)
     * Don't replace walk with jump while moving
   - If stationary (no bandit action or idle/perch):
     * Full emotion animation replaces base (jump for happy, fall for sad, hurt for fearful)
"""
from typing import Optional, Tuple, Dict
import numpy as np


class EmotionDurationSystem:
    """
    Manages active emotion timers, cooldowns, fade transitions,
    and resolves the visual animation & tint according to priority rules.
    """

    # Mappings
    ACTION_TO_ANIMATION: Dict[str, list] = {
        "approach": ["walk", "run"],      # Walk if far from target, run if close
        "perch": ["jump"],                 # Play jump sequence once
        "follow": ["walk"],               # Walk casually behind user
        "hide": ["slide", "idle"]         # Play slide once, then idle at 0.5 scale (crouched)
    }

    EMOTION_ANIMATIONS: Dict[str, str] = {
        "happy": "jump",      # Bounce/jump
        "sad": "fall",        # Droopy fall
        "fearful": "hurt",    # Pained/hurt animation
        "neutral": "idle"
    }

    # Emotion Color Tints for moving overlays (RGB)
    EMOTION_TINTS: Dict[str, Tuple[int, int, int]] = {
        "happy": (255, 235, 120),    # Warm Golden Yellow
        "sad": (120, 160, 255),      # Droopy Blue
        "fearful": (255, 120, 120),  # Alert Red
        "neutral": (255, 255, 255)   # Neutral White
    }

    def __init__(
        self,
        emotion_duration: float = 4.0,
        emotion_cooldown: float = 1.0,
        fade_in_time: float = 0.2,
        fade_out_time: float = 0.5,
    ):
        self.emotion_duration = emotion_duration
        self.emotion_cooldown = emotion_cooldown
        self.fade_in_time = fade_in_time
        self.fade_out_time = fade_out_time

        # Active state
        self.current_emotion: str = "neutral"
        self.timer: float = 0.0
        self.cooldown_timer: float = 0.0
        self.fade_state: str = "idle"  # "in", "active", "out", "idle"
        self.fade_progress: float = 0.0  # 0.0 to 1.0

        # Pending switch
        self.pending_emotion: Optional[str] = None

    def trigger_emotion(self, detected_emotion: str):
        """
        Receives detected visual or forced emotion and transitions states according to rules.
        """
        detected = (detected_emotion or "neutral").lower()

        # If neutral detected while an emotion is active, start fade-out over 0.5s
        if detected == "neutral":
            if self.current_emotion != "neutral" and self.fade_state != "out":
                self.fade_state = "out"
                self.fade_progress = max(0.01, self.fade_progress)
            return

        # If detected emotion is the SAME as currently active emotion:
        if detected == self.current_emotion:
            # Reset timer to 4.0s (stay happy while user keeps smiling)
            self.timer = self.emotion_duration
            if self.fade_state == "out" or self.fade_state == "idle":
                self.fade_state = "in"
            return

        # If detected emotion is DIFFERENT from currently active emotion:
        if self.current_emotion == "neutral" or self.fade_state == "idle":
            # From neutral or idle state, immediately trigger the new emotion
            self.current_emotion = detected
            self.timer = self.emotion_duration
            self.cooldown_timer = self.emotion_cooldown
            self.fade_state = "in"
            self.fade_progress = 0.0
            self.pending_emotion = None
        else:
            # An emotion is currently active and a different one is detected
            # Wait 1.0s cooldown, then switch
            if self.cooldown_timer <= 0.0:
                self.current_emotion = detected
                self.timer = self.emotion_duration
                self.cooldown_timer = self.emotion_cooldown
                self.fade_state = "in"
                self.fade_progress = 0.0
                self.pending_emotion = None
            else:
                self.pending_emotion = detected

    def update(self, dt: float):
        """
        Counts down timers and updates fade transitions.
        """
        # Decrement cooldown timer
        switched_now = False
        if self.cooldown_timer > 0.0:
            self.cooldown_timer = max(0.0, self.cooldown_timer - dt)
            if self.cooldown_timer <= 0.0 and self.pending_emotion:
                self.current_emotion = self.pending_emotion
                self.timer = self.emotion_duration
                self.cooldown_timer = self.emotion_cooldown
                self.fade_state = "in"
                self.fade_progress = 0.0
                self.pending_emotion = None
                switched_now = True

        # Process active emotion timer
        if self.current_emotion != "neutral":
            if not switched_now:
                self.timer -= dt
                if self.timer <= 0.0:
                    self.timer = 0.0
                    # After 4.0s expires: return to base action or idle
                    self.fade_state = "out"

            # Handle fade in / out
            if self.fade_state == "in":
                self.fade_progress += dt / max(1e-4, self.fade_in_time)
                if self.fade_progress >= 1.0:
                    self.fade_progress = 1.0
                    self.fade_state = "active"
            elif self.fade_state == "out":
                self.fade_progress -= dt / max(1e-4, self.fade_out_time)
                if self.fade_progress <= 0.0:
                    self.fade_progress = 0.0
                    self.fade_state = "idle"
                    self.current_emotion = "neutral"
            elif self.fade_state == "active":
                self.fade_progress = 1.0
        else:
            self.timer = 0.0
            self.fade_state = "idle"
            self.fade_progress = 0.0

    def resolve_visual_state(
        self,
        bandit_action: str,
        is_moving: bool,
        dist_to_target: float = 100.0,
        is_slide_finished: bool = False,
    ) -> Tuple[str, str, Tuple[int, int, int], float]:
        """
        Applies priority rules and returns:
          (final_anim, base_anim, tint_rgb, scale_factor)

        Priority Rules:
        1. If bandit action is "hide": Always show slide/idle regardless of emotion (hide overrides)
           - Play slide once, then idle at 0.5 scale (crouched)
        2. If bandit action is "approach" or "follow" (moving):
           - Show walk/run animation + emotion color tint (yellow=happy, blue=sad, red=fearful)
           - Don't replace walk with jump while moving
        3. If stationary (no moving bandit action, or perch):
           - Replace base with full emotion animation (jump/fall/hurt)
        """
        action = (bandit_action or "approach").lower()

        # 1. Determine Base Animation from ACTION_TO_ANIMATION
        if action == "approach":
            base_anim = "run" if dist_to_target < 160.0 else "walk"
        elif action == "follow":
            base_anim = "walk"
        elif action == "perch":
            base_anim = "jump"
        elif action == "hide":
            base_anim = "idle" if is_slide_finished else "slide"
        else:
            base_anim = "idle"

        # 2. PRIORITY RULE 1: Hiding overrides all emotions
        if action == "hide":
            final_anim = "idle" if is_slide_finished else "slide"
            scale_factor = 0.6 if is_slide_finished else 1.0
            tint = (255, 255, 255)
            return final_anim, base_anim, tint, scale_factor

        scale_factor = 1.0

        # 3. PRIORITY RULE 2: Moving (approach/follow)
        if is_moving and action in ("approach", "follow"):
            final_anim = base_anim
            # Apply smooth color tint for emotion lerped by fade_progress
            target_tint = self.EMOTION_TINTS.get(self.current_emotion, (255, 255, 255))
            if self.current_emotion != "neutral" and self.fade_progress > 0.0:
                t = float(np.clip(self.fade_progress, 0.0, 1.0))
                white = np.array([255.0, 255.0, 255.0], dtype=np.float32)
                tgt = np.array(target_tint, dtype=np.float32)
                blended = white * (1.0 - t) + tgt * t
                tint = (int(blended[0]), int(blended[1]), int(blended[2]))
            else:
                tint = (255, 255, 255)
            return final_anim, base_anim, tint, scale_factor

        # 4. PRIORITY RULE 3: Stationary (or perch)
        if self.current_emotion != "neutral" and self.fade_progress > 0.0:
            # Full emotion animation replaces base
            emotion_anim = self.EMOTION_ANIMATIONS.get(self.current_emotion, base_anim)
            final_anim = emotion_anim
            tint = (255, 255, 255)
            return final_anim, base_anim, tint, scale_factor

        # Fallback default
        return base_anim, base_anim, (255, 255, 255), scale_factor
