"""
Modular Pet Animator for AURA.
Features:
- Loads full-body cat sprite PNGs from assets/cat_sprite/ (Idle, Box3, drculacat)
- Scales sprites cleanly to ~100x100 px with transparency (.convert_alpha())
- Gentle bobbing motion (2-3px sine wave) for walk/approach
- Switches to cat_in_box (Box3.png) when "hide" action is triggered
- Perch action tilts cat slightly and lifts it up (jumping/perching)
- Emotion state machine:
  * Happy: bouncy gait + blush warmth + soft pink/amber tint
  * Sad: droop scale + desaturate/blue tint
  * Neutral: subtle breathing sine wave
- Pre-rotated sprite cache with 15° quantization
- Dirty bounding-box tracking and render profiling (avg render time per pet)
- Supports standalone drawing via draw(surface, x, y) or draw(surface) with (x, y) attributes
"""
import math
import time
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Any

import pygame
import numpy as np

# Compatible import of IK solver for debug/extensions
try:
    from src.ik_solver import TwoBoneIK, DEBUG_IK
except ImportError:
    from ik_solver import TwoBoneIK, DEBUG_IK

class PetAnimator:
    """
    Modular procedural and sprite-based animator for AURA virtual pets.
    Now uses full-body cat sprites (100x100px) with bobbing, box hiding, and emotion tints.
    """
    def __init__(self, assets_dir: Optional[Path] = None, target_size: int = 100):
        if not pygame.get_init():
            pygame.init()
        if pygame.display.get_surface() is None:
            # Initialize hidden dummy video mode so .convert_alpha() succeeds in headless/GUI modes
            try:
                pygame.display.set_mode((1, 1), pygame.HIDDEN)
            except Exception:
                pass

        self.target_size = target_size

        # Default position properties for test_animator and standalone usage
        self.x = 0.0
        self.y = 0.0

        # Locate cat sprites directory
        if assets_dir is None:
            # Check candidate directories
            base_dir = Path(__file__).resolve().parent.parent
            candidates = [
                base_dir / "assets" / "cat_sprite" / "CatPackFree",
                base_dir / "assets" / "cat_sprite",
            ]
            self.sprites_dir = candidates[0]
            for c in candidates:
                if c.exists() and (c / "Idle.png").exists():
                    self.sprites_dir = c
                    break
        else:
            self.sprites_dir = Path(assets_dir)
            if (self.sprites_dir / "CatPackFree").exists():
                self.sprites_dir = self.sprites_dir / "CatPackFree"

        # Load and slice full-body cat sprites
        self.cat_sprites: Dict[str, List[pygame.Surface]] = {}
        self._load_cat_sprites()

        # Cache for rotated parts quantized to 15 degrees: {(key, frame_idx, quantized_angle): surface}
        self.rotation_cache: Dict[Tuple[str, int, int], pygame.Surface] = {}

        # IK solver kept for gesture extensions
        self.ik_solver = TwoBoneIK(l1=25.0, l2=20.0)

        # State Machine: Emotions & Actions
        self.current_emotion = "neutral"
        self.target_emotion = "neutral"
        self.emotion_transition_t = 1.0  # 0.0 -> 1.0 (500ms smooth transition)
        self.transition_duration = 0.5

        self.current_action = "approach"

        # Parameters for emotions & movement
        self.params = {
            "scale_x": 1.0,
            "scale_y": 1.0,
            "tilt_angle": 0.0,
            "bob_offset": 0.0,
            "color_tint": (255, 255, 255, 255),  # for mood contagion / emotion tint
        }

        # Timers and counters
        self.time_alive = 0.0
        self.dt = 0.016
        self.frame_timer = 0.0
        self.current_frame_idx = 0

        # Hand landmark tracking
        self.hand_pos: Optional[Tuple[float, float]] = None
        self.is_waving = False
        self.wave_time = 0.0

        # Profiling & dirty rects
        self.last_bbox: Optional[pygame.Rect] = None
        self.render_times: List[float] = []
        self.avg_render_time_ms = 0.0

    def _load_cat_sprites(self):
        """
        Loads sprite sheets (Idle.png, Box3.png, drculacat.png),
        slices 32x32 frames, and scales each up to 100x100 with .convert_alpha().
        """
        sheet_files = {
            "idle": "Idle.png",
            "box": "Box3.png",
            "drcula": "drculacat.png"
        }

        for key, filename in sheet_files.items():
            filepath = self.sprites_dir / filename
            self.cat_sprites[key] = []
            if filepath.exists():
                try:
                    sheet = pygame.image.load(str(filepath)).convert_alpha()
                    sheet_w, sheet_h = sheet.get_size()
                    # Frame size is typically height x height (32x32)
                    frame_w = sheet_h
                    frame_h = sheet_h
                    num_frames = max(1, sheet_w // frame_w)

                    for i in range(num_frames):
                        frame_rect = pygame.Rect(i * frame_w, 0, frame_w, frame_h)
                        sub_surf = pygame.Surface((frame_w, frame_h), pygame.SRCALPHA)
                        sub_surf.blit(sheet, (0, 0), frame_rect)
                        # Scale to requested size (~100x100) using nearest-neighbor for clean pixel art
                        scaled = pygame.transform.scale(sub_surf, (self.target_size, self.target_size))
                        self.cat_sprites[key].append(scaled.convert_alpha())
                except Exception as e:
                    print(f"Warning: Failed loading {filepath}: {e}")

            # Fallback if no frames were loaded
            if not self.cat_sprites[key]:
                fallback = pygame.Surface((self.target_size, self.target_size), pygame.SRCALPHA)
                color = (179, 157, 219, 255) if key != "box" else (160, 110, 60, 255)
                pygame.draw.rect(fallback, color, (10, 10, self.target_size - 20, self.target_size - 20), border_radius=12)
                self.cat_sprites[key] = [fallback.convert_alpha()]

    def set_emotion(self, emotion: str):
        if emotion in ["happy", "neutral", "sad"]:
            if emotion != self.target_emotion:
                self.target_emotion = emotion
                self.emotion_transition_t = 0.0

    def set_action(self, action: str):
        if action in ["approach", "perch", "follow", "hide"]:
            self.current_action = action

    def trigger_wave(self):
        """Playful wave or hop for OPEN_PALM gesture"""
        self.is_waving = True
        self.wave_time = 0.0

    def set_mood_tint(self, tint_rgb: Tuple[int, int, int]):
        """Sets target color tint for mood contagion (lerped smoothly)"""
        self.params["color_tint"] = (int(tint_rgb[0]), int(tint_rgb[1]), int(tint_rgb[2]), 255)

    def _quantize_angle(self, angle_deg: float) -> int:
        """Quantize angle to nearest 15 degrees for CPU sprite caching"""
        normalized = round(angle_deg / 15.0) * 15
        return int(normalized % 360)

    def update(
        self,
        dt: float = 0.016,
        emotion: Optional[str] = None,
        action: Optional[str] = None,
        hand_pos: Optional[Tuple[float, float]] = None
    ):
        """
        Updates state machines, animation frame cycling, and gentle bobbing motion.
        """
        self.dt = dt
        self.time_alive += dt

        if emotion:
            self.set_emotion(emotion)
        if action:
            self.set_action(action)
        if hand_pos:
            self.hand_pos = hand_pos

        # Update smooth emotion transition (500ms)
        if self.emotion_transition_t < 1.0:
            self.emotion_transition_t = min(1.0, self.emotion_transition_t + dt / self.transition_duration)
            if self.emotion_transition_t >= 1.0:
                self.current_emotion = self.target_emotion

        # Update sprite frame animation (approx 8 FPS for cat breathing/idle cycle)
        self.frame_timer += dt
        if self.frame_timer >= 0.125:
            self.frame_timer = 0.0
            self.current_frame_idx += 1

        t_now = self.time_alive

        # Base motion targets by emotion
        # Happy: bouncy cadence, warm blush tint
        # Sad: slight droop scale, blueish/desaturated tint
        # Neutral: subtle breathing sine wave
        if self.target_emotion == "happy":
            t_scale_x = 1.0
            t_scale_y = 1.04 + 0.03 * math.sin(t_now * 8.0)
            t_tilt = 4.0 * math.sin(t_now * 3.5)
            t_bob = -abs(math.sin(t_now * 7.0)) * 4.0
            base_emotion_tint = (255, 235, 240) # Warm rosy blush tint
        elif self.target_emotion == "sad":
            t_scale_x = 0.96
            t_scale_y = 0.88 # slight hunch
            t_tilt = -6.0
            t_bob = 2.0
            base_emotion_tint = (180, 200, 240) # Melancholic blue tint
        else: # neutral
            # Breathing scale 1.0 -> 1.02
            breath = 1.0 + 0.02 * (0.5 + 0.5 * math.sin(t_now * 2.5))
            t_scale_x = breath
            t_scale_y = breath
            t_tilt = 1.5 * math.sin(t_now * 1.5)
            t_bob = 0.0
            base_emotion_tint = (255, 255, 255)

        # Action-specific adjustments:
        # Requirement 3: Gentle bobbing motion (move whole cat up/down 2-3px in sine wave when walking/approach)
        if self.current_action == "approach":
            # 2.5px sine wave walking bob
            t_bob += 2.5 * math.sin(t_now * 10.0)
            t_tilt += 3.0 * math.sin(t_now * 10.0)
        # Requirement 4: For "hide" action, switch to cat_in_box
        elif self.current_action == "hide":
            t_scale_x *= 0.90
            t_scale_y *= 0.90
            t_bob += 1.0 * math.sin(t_now * 35.0) # faint tremble
            t_tilt = 0.0
        # Requirement 5: For "perch" action, rotate idle slightly or move up to look like it's jumping
        elif self.current_action == "perch":
            t_tilt = -15.0 # rotate slightly
            t_bob = -16.0 + 3.0 * math.sin(t_now * 5.0) # move up 16px to look like it's perched/jumping
        elif self.current_action == "follow":
            t_tilt += 8.0 # lean forward
            t_bob += 2.0 * math.sin(t_now * 8.0)

        # Wave action override (OPEN_PALM gesture)
        if self.is_waving:
            self.wave_time += dt
            t_tilt += 12.0 * math.sin(self.wave_time * 12.0)
            t_bob += -8.0 * abs(math.sin(self.wave_time * 10.0))
            if self.wave_time > 1.8:
                self.is_waving = False

        # Lerp parameters smoothly
        lerp_rate = 1.0 - math.exp(-8.0 * dt)
        self.params["scale_x"] += (t_scale_x - self.params["scale_x"]) * lerp_rate
        self.params["scale_y"] += (t_scale_y - self.params["scale_y"]) * lerp_rate
        self.params["tilt_angle"] += (t_tilt - self.params["tilt_angle"]) * lerp_rate
        self.params["bob_offset"] += (t_bob - self.params["bob_offset"]) * lerp_rate

        # If not manually overridden by mood contagion, blend emotion tint
        if self.params["color_tint"] == (255, 255, 255, 255) or self.params["color_tint"][:3] in [(255, 235, 240), (180, 200, 240)]:
            self.params["color_tint"] = (base_emotion_tint[0], base_emotion_tint[1], base_emotion_tint[2], 255)

    def draw(
        self,
        surface: pygame.Surface,
        x: Optional[float] = None,
        y: Optional[float] = None,
        debug_ik: Optional[bool] = None
    ) -> pygame.Rect:
        """
        Draws the cat sprite scaled to ~100x100px.
        Supports both draw(surface) using internal self.x/self.y and draw(surface, x, y).
        """
        t_start = time.perf_counter()

        # Coordinate resolution
        draw_x = float(x if x is not None else self.x)
        draw_y = float(y if y is not None else self.y)

        # Apply bobbing motion offset (Requirement 3 & 5)
        pos_y = draw_y + self.params["bob_offset"]
        pos_x = draw_x

        # Select sprite set:
        # Requirement 4: For "hide" action, switch to cat_in_box image
        if self.current_action == "hide":
            sprite_set = self.cat_sprites.get("box", self.cat_sprites["idle"])
            set_key = "box"
        else:
            sprite_set = self.cat_sprites.get("idle", [])
            set_key = "idle"

        if not sprite_set:
            return pygame.Rect(int(pos_x), int(pos_y), self.target_size, self.target_size)

        frame_idx = self.current_frame_idx % len(sprite_set)
        base_frame = sprite_set[frame_idx]

        # Apply breathing / emotion scaling
        cur_w = max(10, int(self.target_size * self.params["scale_x"]))
        cur_h = max(10, int(self.target_size * self.params["scale_y"]))
        if (cur_w, cur_h) != (self.target_size, self.target_size):
            rendered_surf = pygame.transform.scale(base_frame, (cur_w, cur_h))
        else:
            rendered_surf = base_frame

        # Apply quantized rotation (Requirement 5 for perch tilt, walk tilt, etc.)
        angle = self._quantize_angle(self.params["tilt_angle"])
        cache_key = (set_key, frame_idx, angle)
        if angle != 0:
            if cache_key in self.rotation_cache:
                final_surf = self.rotation_cache[cache_key]
            else:
                final_surf = pygame.transform.rotate(rendered_surf, angle).convert_alpha()
                self.rotation_cache[cache_key] = final_surf
        else:
            final_surf = rendered_surf

        # Position sprite centered at (pos_x, pos_y)
        w, h = final_surf.get_size()
        top_left_x = int(pos_x - w * 0.5)
        top_left_y = int(pos_y - h * 0.5)

        # Blit main cat sprite
        surface.blit(final_surf, (top_left_x, top_left_y))

        # Emotion & Mood contagion tint overlay (Requirement 7)
        tint = self.params["color_tint"]
        if tint[:3] != (255, 255, 255):
            tint_surf = pygame.Surface((w, h), pygame.SRCALPHA)
            tint_surf.fill((tint[0], tint[1], tint[2], 255))
            # Multiply blend preserves alpha transparency
            surface.blit(tint_surf, (top_left_x, top_left_y), special_flags=pygame.BLEND_RGBA_MULT)

        # Dirty bounding-box tracking
        pad = 4
        bbox = pygame.Rect(top_left_x - pad, top_left_y - pad, w + pad * 2, h + pad * 2)
        self.last_bbox = bbox

        # Performance profiling (RQ4)
        render_ms = (time.perf_counter() - t_start) * 1000.0
        self.render_times.append(render_ms)
        if len(self.render_times) > 60:
            self.render_times.pop(0)
        self.avg_render_time_ms = sum(self.render_times) / len(self.render_times)

        return bbox
