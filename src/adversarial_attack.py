"""
FGSM Adversarial Attack Module for AURA.

Implements a toggleable Fast Gradient Sign Method (FGSM) perturbation that injects
adversarial noise into the camera feed before it reaches MediaPipe gesture recognition.

The attack works by:
1. Computing a pseudo-gradient direction from the current frame (approximated via
   Sobel edge magnitudes oriented toward high-frequency features that confuse
   hand landmark detection).
2. Applying sign(gradient) * epsilon perturbation to the RGB pixel values.
3. Tracking whether the attack "succeeds" (gesture recognition returns NONE or
   flips to an unexpected gesture when a hand is visible).

Controls:
- [F] key toggles FGSM attack on/off
- [+]/[-] keys adjust epsilon noise level (0.01 to 0.25)

Display:
- Red pulsing border on camera feed when attack is active
- Noise level (epsilon) shown in HUD overlay
- "CONFUSED" indicator when gesture recognition fails under attack
- Cat plays hurt animation when attack successfully breaks recognition
"""
import cv2
import numpy as np
from typing import Tuple, Optional


class FGSMAttack:
    """
    Fast Gradient Sign Method adversarial noise generator for camera feed.

    Perturbs the input frame to fool MediaPipe's gesture recognizer by injecting
    structured noise along high-gradient image directions.
    """

    def __init__(self, epsilon: float = 0.06, min_epsilon: float = 0.01, max_epsilon: float = 0.25):
        self.epsilon = epsilon
        self.min_epsilon = min_epsilon
        self.max_epsilon = max_epsilon
        self.epsilon_step = 0.01
        self.attack_name = "FGSM"

        # State
        self.active: bool = False
        self.attack_succeeded: bool = False
        self.confused_frames: int = 0
        self.total_attack_frames: int = 0
        self.total_confused_frames: int = 0

        # Track gesture before attack was enabled for comparison
        self.pre_attack_gesture: str = "NONE"
        self.confusion_threshold: int = 3   # consecutive confused frames to trigger hurt

        # Visual feedback pulse timer
        self._pulse_phase: float = 0.0

        # Cached noise for performance (regenerate every N frames)
        self._cached_noise: Optional[np.ndarray] = None
        self._cached_shape: Optional[Tuple[int, int, int]] = None
        self._noise_refresh_counter: int = 0
        self._noise_refresh_interval: int = 4  # regenerate noise every 4 frames

        self.slider_dragging: bool = False
        self.slider_rect = None

        # Telemetry for comparison
        self.last_clean_gesture: str = "NONE"
        self.last_attacked_gesture: str = "NONE"
        self.last_clean_score: float = 0.0
        self.last_attacked_score: float = 0.0

    def toggle(self) -> bool:
        """Toggle attack on/off. Returns the new active state."""
        self.active = not self.active
        if not self.active:
            # Reset state on deactivate
            self.attack_succeeded = False
            self.confused_frames = 0
            self._cached_noise = None
            self._cached_shape = None
            self.slider_dragging = False
        else:
            self.total_attack_frames = 0
            self.total_confused_frames = 0
        return self.active

    def adjust_epsilon(self, delta: float):
        """Adjust epsilon by delta, clamped to [min_epsilon, max_epsilon]."""
        self.set_epsilon(self.epsilon + delta)

    def set_epsilon(self, val: float):
        """Set epsilon directly, clamped to [min_epsilon, max_epsilon]."""
        self.epsilon = round(max(self.min_epsilon, min(self.max_epsilon, val)), 3)

    def handle_mouse_event(self, event, cam_x: int, cam_y: int, cam_w: int) -> bool:
        """
        Handle mouse clicks and drags on the epsilon slider bar.
        Returns True if the event was consumed by the slider.
        """
        import pygame
        if not self.active:
            self.slider_dragging = False
            return False

        # Slider track position matches draw_attack_overlay
        panel_w = 230
        badge_x = cam_x + cam_w - (panel_w + 8)
        badge_y = cam_y + 8
        bar_x = badge_x + 95
        bar_y = badge_y + 24
        bar_w = 125
        bar_h = 14

        # Hitbox with padding for easy clicking
        hit_rect = pygame.Rect(bar_x - 6, bar_y - 6, bar_w + 12, bar_h + 12)

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if hit_rect.collidepoint(event.pos):
                self.slider_dragging = True
                rel_x = max(0, min(bar_w, event.pos[0] - bar_x))
                ratio = rel_x / float(bar_w)
                self.set_epsilon(self.min_epsilon + ratio * (self.max_epsilon - self.min_epsilon))
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.slider_dragging:
                self.slider_dragging = False
                return True
        elif event.type == pygame.MOUSEMOTION:
            if self.slider_dragging:
                rel_x = max(0, min(bar_w, event.pos[0] - bar_x))
                ratio = rel_x / float(bar_w)
                self.set_epsilon(self.min_epsilon + ratio * (self.max_epsilon - self.min_epsilon))
                return True

        return False

    def _compute_fgsm_noise(self, frame: np.ndarray) -> np.ndarray:
        """
        Compute FGSM-style adversarial perturbation.

        Uses Sobel gradients as a proxy for the loss gradient w.r.t. input pixels.
        The sign of the gradient is used to create structured noise that disrupts
        the high-frequency edge features MediaPipe relies on for hand landmark detection.
        """
        # Convert to grayscale for gradient computation
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            gray = frame.astype(np.float32)

        # Sobel gradients in x and y
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

        # Combined gradient magnitude and sign
        gradient = grad_x + grad_y

        # FGSM: sign of gradient
        sign_grad = np.sign(gradient)

        # Expand to 3 channels and apply epsilon
        if frame.ndim == 3:
            sign_grad_3ch = np.stack([sign_grad] * 3, axis=-1)
        else:
            sign_grad_3ch = sign_grad

        # Add high-frequency random perturbation to increase attack effectiveness
        # This mimics the adversarial patch approach - targeted noise in hand-region
        # frequency bands that confuse landmark detection
        rng_noise = np.random.uniform(-1.0, 1.0, sign_grad_3ch.shape).astype(np.float32)

        # Blend structured gradient noise with random noise (70/30 split)
        combined_noise = 0.7 * sign_grad_3ch + 0.3 * rng_noise

        # Normalize to [-1, 1] range
        max_val = np.abs(combined_noise).max()
        if max_val > 0:
            combined_noise = combined_noise / max_val

        return combined_noise

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply FGSM adversarial perturbation to the camera frame.

        Returns the perturbed frame (same dtype as input).
        Does nothing if attack is not active.
        """
        if not self.active:
            return frame

        self.total_attack_frames += 1
        self._pulse_phase += 0.15

        # Refresh noise periodically for variation (not every frame for perf)
        self._noise_refresh_counter += 1
        if (self._cached_noise is None
                or self._cached_shape != frame.shape
                or self._noise_refresh_counter >= self._noise_refresh_interval):
            self._cached_noise = self._compute_fgsm_noise(frame)
            self._cached_shape = frame.shape
            self._noise_refresh_counter = 0

        # Apply perturbation: x_adv = x + epsilon * sign(grad)
        perturbation = self._cached_noise * (self.epsilon * 255.0)

        # Convert to float, apply, clip, convert back
        frame_f = frame.astype(np.float32)
        adversarial = frame_f + perturbation
        adversarial = np.clip(adversarial, 0, 255).astype(np.uint8)

        return adversarial

    def evaluate_attack(self, gesture_before: str, gesture_after: str,
                        hand_detected: bool) -> bool:
        """
        Evaluate whether the FGSM attack succeeded in confusing gesture recognition.

        Args:
            gesture_before: The gesture recognized in the clean frame (or last known)
            gesture_after: The gesture recognized in the adversarial frame
            hand_detected: Whether any hand landmarks were detected at all

        Returns:
            True if the attack caused confusion (recognition failure or misclassification)
        """
        if not self.active:
            self.attack_succeeded = False
            self.confused_frames = 0
            return False

        # Attack succeeds if:
        # 1. Hand was visible but gesture became NONE (recognition failure)
        # 2. Gesture flipped to a different recognized gesture (misclassification)
        is_confused = False

        if hand_detected and gesture_after == "NONE":
            # Complete recognition failure - hand visible but no gesture detected
            is_confused = True
        elif (gesture_before != "NONE" and gesture_after != "NONE"
              and gesture_before != gesture_after):
            # Misclassification - gesture flipped
            is_confused = True

        if is_confused:
            self.confused_frames += 1
            self.total_confused_frames += 1
        else:
            self.confused_frames = max(0, self.confused_frames - 1)

        # Attack "succeeds" when confusion persists beyond threshold
        self.attack_succeeded = self.confused_frames >= self.confusion_threshold
        return self.attack_succeeded

    def draw_attack_overlay(self, screen, camera_rect, hud_font, cam_x: int, cam_y: int,
                            defense_active: bool = False, defense_blocked: bool = False):
        """
        Draw FGSM attack visual indicators on the main screen.

        - Red pulsing border around camera feed
        - Interactive draggable epsilon slider bar
        - Real-time comparison (Clean input vs Adversarially perturbed prediction)
        - Confusion and attack success rate telemetry
        - Defense status and block indicators
        """
        import pygame

        if not self.active:
            return

        # Pulsing red border (alpha oscillates with sine wave)
        import math
        pulse_alpha = int(120 + 80 * math.sin(self._pulse_phase))
        border_color = (255, 40, 40)

        # Draw 3px red border around camera rect
        border_rect = pygame.Rect(
            camera_rect.x - 3, camera_rect.y - 3,
            camera_rect.width + 6, camera_rect.height + 6
        )
        pygame.draw.rect(screen, border_color, border_rect, width=3)

        # Inner scanline effect (subtle horizontal lines for "glitch" feel)
        scanline_surf = pygame.Surface((camera_rect.width, camera_rect.height), pygame.SRCALPHA)
        for sy in range(0, camera_rect.height, 4):
            scanline_alpha = int(15 + 10 * math.sin(self._pulse_phase + sy * 0.1))
            pygame.draw.line(
                scanline_surf, (255, 0, 0, scanline_alpha),
                (0, sy), (camera_rect.width, sy), 1
            )
        screen.blit(scanline_surf, (camera_rect.x, camera_rect.y))

        # FGSM interactive control panel (top-right of camera)
        panel_w = 230
        panel_h = 92
        badge_x = cam_x + camera_rect.width - (panel_w + 8)
        badge_y = cam_y + 8

        # Background container pill with border
        panel_surf = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        pygame.draw.rect(panel_surf, (24, 10, 15, 225), pygame.Rect(0, 0, panel_w, panel_h), border_radius=8)
        pygame.draw.rect(panel_surf, (244, 63, 94), pygame.Rect(0, 0, panel_w, panel_h), width=1, border_radius=8)
        screen.blit(panel_surf, (badge_x, badge_y))

        # Title & Active Indicator
        atk_label = hud_font.render(f"⚡ {self.attack_name} ADVERSARIAL ATTACK", True, (255, 180, 180))
        screen.blit(atk_label, (badge_x + 8, badge_y + 5))

        # Interactive Epsilon Slider
        eps_pct = (self.epsilon - self.min_epsilon) / (self.max_epsilon - self.min_epsilon)
        eps_label = hud_font.render(f"ε = {self.epsilon:.3f}", True, (255, 255, 255))
        screen.blit(eps_label, (badge_x + 8, badge_y + 24))

        # Progress bar / Track for epsilon
        bar_x = badge_x + 95
        bar_y = badge_y + 24
        bar_w = 125
        bar_h = 14

        # Track background
        pygame.draw.rect(screen, (50, 20, 28), pygame.Rect(bar_x, bar_y, bar_w, bar_h), border_radius=7)
        fill_w = int(bar_w * eps_pct)
        bar_color = (244, 63, 94) if eps_pct < 0.6 else (239, 68, 68)
        if fill_w > 0:
            pygame.draw.rect(screen, bar_color, pygame.Rect(bar_x, bar_y, fill_w, bar_h), border_radius=7)

        # Slider Handle / Thumb (draggable circle)
        thumb_x = bar_x + fill_w
        thumb_y = bar_y + bar_h // 2
        pygame.draw.circle(screen, (255, 255, 255), (thumb_x, thumb_y), 8)
        pygame.draw.circle(screen, (244, 63, 94), (thumb_x, thumb_y), 5)

        # Live Comparison Row: Clean vs Attacked gesture
        c_name = self.last_clean_gesture[:9]
        a_name = self.last_attacked_gesture[:9]
        clean_text = hud_font.render(f"Clean: {c_name}", True, (134, 239, 172))  # light green
        atk_text = hud_font.render(f"Adv: {a_name}", True, (252, 165, 165) if a_name != c_name else (203, 213, 225))
        screen.blit(clean_text, (badge_x + 8, badge_y + 44))
        screen.blit(atk_text, (badge_x + 115, badge_y + 44))

        # Status / Result Indicator
        if defense_active and defense_blocked:
            res_str = "🛡️ ATTACK BLOCKED BY DEFENSE!"
            res_col = (52, 211, 153)  # emerald green
        elif self.attack_succeeded:
            res_str = "💥 PERCEPTION BROKEN! (Success)"
            res_col = (250, 204, 21)  # bright yellow
        elif self.confused_frames > 0:
            res_str = f"Disrupting... ({self.confused_frames}/{self.confusion_threshold})"
            res_col = (251, 146, 60)  # orange
        elif self.last_clean_gesture != "NONE" and self.last_attacked_gesture == self.last_clean_gesture:
            res_str = "Defended: Gesture Intact (↑ ε)"
            res_col = (148, 163, 184)  # slate
        else:
            res_str = "Waiting for hand gesture..."
            res_col = (156, 163, 175)
        res_label = hud_font.render(res_str, True, res_col)
        screen.blit(res_label, (badge_x + 8, badge_y + 62))

        # Bottom hint / helper text
        stat_rate = (self.total_confused_frames / max(1, self.total_attack_frames)) * 100.0
        def_tag = "Def: ON" if defense_active else "Def: OFF"
        stats_str = f"Disrupt: {stat_rate:.0f}% | [{def_tag}] | Drag ε or [+/-]"
        stat_label = hud_font.render(stats_str, True, (180, 150, 160))
        screen.blit(stat_label, (badge_x + 8, badge_y + 76))

        # Key hints at bottom-right of camera
        hint_y = cam_y + camera_rect.height - 18
        hint_surf = hud_font.render("[F] Attack Off  |  [D] Toggle Defense", True, (255, 160, 160))
        screen.blit(hint_surf, (cam_x + camera_rect.width - 250, hint_y))

    def get_stats(self) -> dict:
        """Return current attack statistics for telemetry/logging."""
        return {
            "active": self.active,
            "epsilon": self.epsilon,
            "confused_frames": self.confused_frames,
            "attack_succeeded": self.attack_succeeded,
            "total_attack_frames": self.total_attack_frames,
            "total_confused_frames": self.total_confused_frames,
            "confusion_rate": (
                self.total_confused_frames / max(1, self.total_attack_frames)
            ) if self.active else 0.0,
        }


class PGDAttack(FGSMAttack):
    """
    Projected Gradient Descent (PGD) iterative adversarial attack.

    Applies multiple small gradient-sign steps (alpha) starting from a random
    perturbation within [-epsilon, +epsilon], projecting back onto the L-inf
    epsilon-ball around the original frame after each step.
    """

    def __init__(
        self,
        epsilon: float = 0.06,
        steps: int = 5,
        alpha: Optional[float] = None,
        min_epsilon: float = 0.01,
        max_epsilon: float = 0.25,
    ):
        super().__init__(epsilon=epsilon, min_epsilon=min_epsilon, max_epsilon=max_epsilon)
        self.attack_name = "PGD"
        self.steps = steps
        self.alpha = alpha  # defaults to epsilon / 3 if None

    def apply(self, frame: np.ndarray) -> np.ndarray:
        if not self.active:
            return frame

        eps_px = self.epsilon * 255.0
        self._noise_refresh_counter += 1
        need_refresh = (
            self._cached_noise is None
            or self._cached_shape != frame.shape
            or self._noise_refresh_counter >= self._noise_refresh_interval
        )

        if need_refresh:
            self._noise_refresh_counter = 0
            step_px = (self.alpha * 255.0) if self.alpha is not None else (eps_px / 3.0)
            orig = frame.astype(np.float32)
            adv = orig + np.random.uniform(-eps_px, eps_px, size=orig.shape).astype(np.float32)
            adv = np.clip(adv, 0, 255)

            for _ in range(self.steps):
                noise_unit = self._compute_fgsm_noise(adv.astype(np.uint8)).astype(np.float32)
                adv = adv + step_px * np.sign(noise_unit)
                delta = np.clip(adv - orig, -eps_px, eps_px)
                adv = np.clip(orig + delta, 0, 255)

            self._cached_noise = (adv - orig) / max(eps_px, 1e-6)
            self._cached_shape = frame.shape

        perturbed = np.clip(frame.astype(np.float32) + self._cached_noise * eps_px, 0, 255)
        self.total_attack_frames += 1
        return perturbed.astype(np.uint8)
