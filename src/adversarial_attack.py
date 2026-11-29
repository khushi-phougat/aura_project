"""
Real Adversarial Attacks (FGSM & PGD) for AURA PyTorch Gesture CNN.

Implements:
1. FGSM (Goodfellow et al., 2015, "Explaining and Harnessing Adversarial Examples"):
   Computes exact input-pixel gradients of the cross-entropy loss via
   backpropagation and perturbs the image by epsilon * sign(grad_x).
2. PGD (Madry et al., 2018, "Towards Deep Learning Models Resistant to Adversarial Attacks"):
   Starts from a random perturbation within [-epsilon, +epsilon], takes
   multiple smaller steps of size alpha, and projects back onto the L-inf
   epsilon-ball around the original image after each step.

Runs on CPU (no CUDA assumptions) and preserves the existing FGSMAttack /
PGDAttack API for the AURA HUD.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FGSMAttack:
    """
    Fast Gradient Sign Method adversarial noise generator for camera feed.

    Perturbs the input frame to fool Pytorch CNN gesture recognizer by injecting
    structured noise along high-gradient image directions.
    """

    def __init__(
        self,
        epsilon: float = 0.06,
        min_epsilon: float = 0.01,
        max_epsilon: float = 0.25,
        model: Optional[nn.Module] = None,
        model_path: Optional[Union[str, Path]] = None,
        img_size: int = 64,
    ):
        self.epsilon = epsilon
        self.min_epsilon = min_epsilon
        self.max_epsilon = max_epsilon
        self.epsilon_step = 0.01
        self.attack_name = "FGSM"
        self.img_size = img_size
        self.device = torch.device("cpu")

        self.model: Optional[nn.Module] = None
        if model is not None:
            self.model = model.to(self.device).eval()
        elif model_path is not None:
            self.load_model(model_path)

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

    def load_model(self, model_path: Union[str, Path]) -> bool:
        """Load a PyTorch CNN checkpoint on CPU. Returns True if loaded."""
        p = Path(model_path)
        if not p.exists():
            print(f"Warning: Adversarial target model not found at {p}")
            return False
        try:
            loaded = torch.load(str(p), map_location=self.device, weights_only=False)
            if isinstance(loaded, nn.Module):
                self.model = loaded.to(self.device).eval()
                return True
            print(f"Warning: {p} is a state_dict; pass `model` instance to FGSMAttack.")
            return False
        except Exception as e:
            print(f"Warning: Failed to load model from {p}: {e}")
            return False

    def _frame_to_tensor(self, frame: np.ndarray) -> torch.Tensor:
        """Convert uint8 HxWx3 numpy frame to (1, 3, img_size, img_size) float32 tensor in [0, 1]."""
        resized = cv2.resize(frame, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _fgsm_tensor(
        self,
        x: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        epsilon: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Real FGSM attack (Goodfellow et al., 2015).
        Computes cross-entropy loss w.r.t. input pixels and returns x_adv in [0, 1].
        """
        eps = self.epsilon if epsilon is None else epsilon
        self.model.eval()
        with torch.enable_grad():
            x_in = x.detach().clone().to(self.device).requires_grad_(True)
            logits = self.model(x_in)
            target = logits.argmax(dim=1) if y is None else y.to(self.device)
            loss = F.cross_entropy(logits, target)
            self.model.zero_grad(set_to_none=True)
            loss.backward()
            grad_sign = x_in.grad.detach().sign()
            x_adv = torch.clamp(x_in.detach() + eps * grad_sign, 0.0, 1.0)
        return x_adv

    def apply(self, frame: np.ndarray, label: Optional[int] = None) -> np.ndarray:
        """
        Apply real FGSM perturbation to a uint8 numpy frame.
        Falls back to returning `frame` unchanged if no PyTorch CNN is loaded.
        """
        if not self.active or self.model is None:
            return frame

        self.total_attack_frames += 1
        self._pulse_phase += 0.15

        x = self._frame_to_tensor(frame)
        y = None if label is None else torch.tensor([label], dtype=torch.long, device=self.device)
        x_adv = self._fgsm_tensor(x, y=y, epsilon=self.epsilon)

        adv_small = (x_adv.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        if frame.shape[:2] != (self.img_size, self.img_size):
            orig_small = cv2.resize(frame, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA).astype(np.float32)
            delta_small = adv_small.astype(np.float32) - orig_small
            delta_full = cv2.resize(delta_small, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
            return np.clip(frame.astype(np.float32) + delta_full, 0, 255).astype(np.uint8)
        return adv_small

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
    Real Projected Gradient Descent (PGD) adversarial attack (Madry et al., 2018).

    Starts from a random perturbation within [-epsilon, +epsilon], takes `steps`
    gradient-sign steps of size `alpha` (default epsilon / 3), and projects back
    onto the L-inf epsilon-ball around the original image after each step.
    """

    def __init__(
        self,
        epsilon: float = 0.06,
        steps: int = 7,
        alpha: Optional[float] = None,
        min_epsilon: float = 0.01,
        max_epsilon: float = 0.25,
        model: Optional[nn.Module] = None,
        model_path: Optional[Union[str, Path]] = None,
        img_size: int = 64,
    ):
        super().__init__(
            epsilon=epsilon,
            min_epsilon=min_epsilon,
            max_epsilon=max_epsilon,
            model=model,
            model_path=model_path,
            img_size=img_size,
        )
        self.attack_name = "PGD"
        self.steps = steps
        self.alpha = alpha  # defaults to epsilon / 3 if None

    def _pgd_tensor(
        self,
        x: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        epsilon: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Real PGD attack (Madry et al., 2018) on a [0, 1] tensor.
        """
        eps = self.epsilon if epsilon is None else epsilon
        step_size = (eps / 3.0) if self.alpha is None else self.alpha
        self.model.eval()

        x_orig = x.detach().to(self.device)
        # Random start within L-inf epsilon-ball
        x_adv = x_orig + torch.empty_like(x_orig).uniform_(-eps, eps)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)

        with torch.enable_grad():
            for _ in range(self.steps):
                x_in = x_adv.detach().requires_grad_(True)
                logits = self.model(x_in)
                target = logits.argmax(dim=1) if y is None else y.to(self.device)
                loss = F.cross_entropy(logits, target)
                self.model.zero_grad(set_to_none=True)
                loss.backward()

                x_adv = x_in.detach() + step_size * x_in.grad.detach().sign()
                # Project back onto L-inf epsilon-ball around x_orig
                delta = torch.clamp(x_adv - x_orig, -eps, eps)
                x_adv = torch.clamp(x_orig + delta, 0.0, 1.0)

        return x_adv

    def apply(self, frame: np.ndarray, label: Optional[int] = None) -> np.ndarray:
        """
        Apply real PGD perturbation to a uint8 numpy frame.
        Falls back to returning `frame` unchanged if no PyTorch CNN is loaded.
        """
        if not self.active or self.model is None:
            return frame

        x = self._frame_to_tensor(frame)
        y = None if label is None else torch.tensor([label], dtype=torch.long, device=self.device)
        x_adv = self._pgd_tensor(x, y=y, epsilon=self.epsilon)

        adv_small = (x_adv.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        if frame.shape[:2] != (self.img_size, self.img_size):
            orig_small = cv2.resize(frame, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA).astype(np.float32)
            delta_small = adv_small.astype(np.float32) - orig_small
            delta_full = cv2.resize(delta_small, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
            out = np.clip(frame.astype(np.float32) + delta_full, 0, 255).astype(np.uint8)
        else:
            out = adv_small

        self.total_attack_frames += 1
        return out


def evaluate_rq1(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilons: Optional[List[float]] = None,
    pgd_steps: int = 7,
) -> Dict[str, Union[float, Dict[float, float]]]:
    """
    RQ1 Evaluation Helper (CPU-friendly):
    Computes clean accuracy, FGSM accuracy, and PGD accuracy across epsilons.

    Args:
        model: Trained PyTorch CNN.
        images: Float32 tensor (N, 3, H, W) in [0, 1].
        labels: Int64 tensor (N,).
        epsilons: List of epsilon values to evaluate.
        pgd_steps: Number of PGD steps.

    Returns:
        {
            "clean": float,
            "fgsm": {eps: accuracy, ...},
            "pgd": {eps: accuracy, ...},
        }
    """
    if epsilons is None:
        epsilons = [0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.25]

    device = torch.device("cpu")
    model = model.to(device).eval()
    images = images.to(device)
    labels = labels.to(device)

    with torch.no_grad():
        clean_acc = float((model(images).argmax(dim=1) == labels).float().mean().item())

    fgsm_attacker = FGSMAttack(model=model)
    pgd_attacker = PGDAttack(model=model, steps=pgd_steps)

    fgsm_results: Dict[float, float] = {}
    pgd_results: Dict[float, float] = {}

    for eps in epsilons:
        x_fgsm = fgsm_attacker._fgsm_tensor(images, y=labels, epsilon=eps)
        with torch.no_grad():
            fgsm_results[eps] = float((model(x_fgsm).argmax(dim=1) == labels).float().mean().item())

        x_pgd = pgd_attacker._pgd_tensor(images, y=labels, epsilon=eps)
        with torch.no_grad():
            pgd_results[eps] = float((model(x_pgd).argmax(dim=1) == labels).float().mean().item())

    return {
        "clean": clean_acc,
        "fgsm": fgsm_results,
        "pgd": pgd_results,
    }
