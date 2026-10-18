"""
Sprite-based Frame-by-Frame Pet Animation System for AURA.

Features:
1. Automatically scans directory (assets/png or assets/png/cat) and loads numbered frame sequences
   by prefix (idle, walk, run, jump, fall, hurt, slide, dead).
2. Cycles frames at appropriate configurable speeds (idle=2fps, walk=8fps, run=12fps, jump=play once, etc.).
3. Maps emotions to animations:
     happy -> jump
     neutral -> idle
     sad -> fall
     fearful -> hurt
4. Maps actions to animations:
     approach -> run (or walk if slow)
     perch -> jump
     hide -> slide
     follow -> walk
5. Facing direction handling (horizontal flip when moving left).
6. Scales all frames to 100x100px with transparency preserved.
7. Seamless integration with Mesa agents (AuraPetAgent) and OpenCV overlay in starter_pet.py.
"""

import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pygame


class PetAnimator:
    """
    Frame-by-frame sprite animator for AURA virtual pets.
    Replaces procedural skeleton/rect rendering with smooth cat sprite sequences.
    """

    # Default animation playback rates (FPS)
    DEFAULT_FPS: Dict[str, float] = {
        "idle": 2.0,
        "walk": 8.0,
        "run": 12.0,
        "jump": 10.0,
        "fall": 8.0,
        "hurt": 8.0,
        "slide": 10.0,
        "dead": 6.0,
    }

    # One-shot animations (play once and hold last frame)
    # Loop animations: idle, walk, run, hurt, slide, jump_fall (combined arc loop)
    # Play-once-and-hold: jump, fall, dead (standalone)
    ONE_SHOT_ANIMS = {"jump", "fall", "dead"}

    # Emotion to animation mapping
    EMOTION_MAP: Dict[str, str] = {
        "happy": "jump",
        "neutral": "idle",
        "sad": "fall",
        "fearful": "hurt",
    }

    # Action to animation mapping
    ACTION_MAP: Dict[str, str] = {
        "approach": "run",
        "perch": "jump",
        "hide": "slide",
        "follow": "walk",
    }

    def __init__(
        self,
        assets_dir: Optional[Union[str, Path]] = None,
        target_size: Tuple[int, int] = (180, 180),
    ):
        if not pygame.get_init():
            pygame.init()
        if pygame.display.get_surface() is None:
            try:
                pygame.display.set_mode((1, 1), pygame.HIDDEN)
            except Exception:
                pass

        self.target_size = target_size
        self.x: float = 0.0
        self.y: float = 0.0
        self.facing_right: bool = True

        # State tracking
        self.current_animation: str = "idle"
        self.current_emotion: str = "neutral"
        self.current_action: str = "approach"
        self.mood_tint: Tuple[int, int, int] = (255, 255, 255)

        # Frame timing
        self.current_frame_idx: int = 0
        self.time_in_frame: float = 0.0
        self.anim_speed_multiplier: float = 1.0
        self.is_finished: bool = False

        # Profiling
        self.avg_render_time_ms: float = 0.0
        self._render_times: List[float] = []

        # Find assets folder
        self.assets_dir = self._find_assets_dir(assets_dir)

        # Sequences storage: { anim_name: [pygame.Surface, ...] }
        self.animations: Dict[str, List[pygame.Surface]] = {}
        self.flipped_animations: Dict[str, List[pygame.Surface]] = {}

        self.load_animations()

    def _find_assets_dir(self, user_dir: Optional[Union[str, Path]]) -> Path:
        """Locates the directory containing cat sprite frame sequences."""
        if user_dir is not None:
            p = Path(user_dir)
            if p.exists():
                # If pointing to assets/png, check if subfolder cat has frames
                if (p / "cat").exists() and list((p / "cat").glob("*.png")):
                    return p / "cat"
                return p

        # Check default paths relative to this file and current working directory
        cwd = Path.cwd()
        here = Path(__file__).resolve().parent
        project_root = here.parent

        candidates = [
            cwd / "assets" / "png" / "cat",
            cwd / "assets" / "png",
            project_root / "assets" / "png" / "cat",
            project_root / "assets" / "png",
        ]

        for cand in candidates:
            if cand.exists() and len(list(cand.glob("*.png"))) > 0:
                return cand

        # Fallback to default
        return project_root / "assets" / "png" / "cat"

    def load_animations(self):
        """
        Scans the assets directory and loads all numbered frame sequences
        grouped by animation prefix (idle, walk, run, jump, fall, hurt, slide, dead, etc.).
        Scales each frame to target_size (default 100x100px) and precomputes horizontal flips.
        """
        self.animations.clear()
        self.flipped_animations.clear()

        if not self.assets_dir.exists():
            print(f"[PetAnimator] Warning: Sprite path {self.assets_dir} does not exist.")
            self._create_fallback_frames()
            return

        png_files = list(self.assets_dir.glob("*.png"))
        if not png_files:
            # Check subdirectories
            for sub in self.assets_dir.iterdir():
                if sub.is_dir():
                    sub_pngs = list(sub.glob("*.png"))
                    if sub_pngs:
                        self.assets_dir = sub
                        png_files = sub_pngs
                        break

        # Regex pattern matching sequences like:
        # idle_0.png, idle-1.png, Idle (1).png, walk_00.png, hurt1.png
        pattern = re.compile(r"^([a-zA-Z]+)[\s_-]*\(?(\d+)\)?.*\.png$", re.IGNORECASE)

        raw_sequences: Dict[str, List[Tuple[int, Path]]] = {}

        for file_path in png_files:
            m = pattern.match(file_path.name)
            if m:
                prefix = m.group(1).lower()
                frame_num = int(m.group(2))
                if prefix not in raw_sequences:
                    raw_sequences[prefix] = []
                raw_sequences[prefix].append((frame_num, file_path))
            else:
                # Direct prefix match without digits
                stem = file_path.stem.lower()
                prefix = "".join(filter(str.isalpha, stem))
                digits = "".join(filter(str.isdigit, stem))
                frame_num = int(digits) if digits else 0
                if prefix:
                    if prefix not in raw_sequences:
                        raw_sequences[prefix] = []
                    raw_sequences[prefix].append((frame_num, file_path))

        # Sort files by frame number and load Pygame surfaces
        for prefix, items in raw_sequences.items():
            items.sort(key=lambda x: x[0])
            frames = []
            flipped_frames = []
            for _, fpath in items:
                try:
                    surf = pygame.image.load(str(fpath))
                    surf = surf.convert_alpha()
                    surf = pygame.transform.smoothscale(surf, self.target_size)
                    flipped_surf = pygame.transform.flip(surf, True, False)

                    frames.append(surf)
                    flipped_frames.append(flipped_surf)
                except Exception as e:
                    print(f"[PetAnimator] Error loading {fpath}: {e}")

            if frames:
                self.animations[prefix] = frames
                self.flipped_animations[prefix] = flipped_frames

        # Create combined "jump_fall" loop animation if jump and fall exist
        if "jump" in self.animations and "fall" in self.animations:
            self.animations["jump_fall"] = self.animations["jump"] + self.animations["fall"]
            self.flipped_animations["jump_fall"] = self.flipped_animations["jump"] + self.flipped_animations["fall"]
            self.DEFAULT_FPS["jump_fall"] = 9.0

        if not self.animations:
            print("[PetAnimator] No sequences found, creating fallback frames.")
            self._create_fallback_frames()
        else:
            loaded_names = ", ".join(f"{k}({len(v)})" for k, v in self.animations.items())
            print(f"[PetAnimator] Successfully loaded animations: {loaded_names}")

    def _create_fallback_frames(self):
        """Creates dummy color-coded frames if sprites are missing."""
        dummy = pygame.Surface(self.target_size, pygame.SRCALPHA)
        dummy.fill((255, 150, 50, 220))
        pygame.draw.circle(dummy, (50, 50, 50), (35, 40), 6)
        pygame.draw.circle(dummy, (50, 50, 50), (65, 40), 6)
        self.animations["idle"] = [dummy]
        self.flipped_animations["idle"] = [dummy]

    def set_animation(self, anim_name: str, restart: bool = False):
        """Sets the active animation."""
        anim_name = anim_name.lower()
        if anim_name not in self.animations:
            # Fallback mappings
            if anim_name == "run" and "walk" in self.animations:
                anim_name = "walk"
            elif "idle" in self.animations:
                anim_name = "idle"
            else:
                anim_name = list(self.animations.keys())[0]

        if self.current_animation != anim_name or restart:
            self.current_animation = anim_name
            self.current_frame_idx = 0
            self.time_in_frame = 0.0
            self.is_finished = False

    def set_emotion(self, emotion: str):
        """
        Maps emotion to animation:
        happy -> jump, neutral -> idle, sad -> fall, fearful -> hurt
        """
        self.current_emotion = emotion.lower()
        anim = self.EMOTION_MAP.get(self.current_emotion, "idle")
        self.set_animation(anim)

    def set_action(self, action: str):
        """
        Maps action to animation:
        approach -> run/walk, perch -> jump, hide -> slide, follow -> walk
        """
        self.current_action = action.lower()
        anim = self.ACTION_MAP.get(self.current_action, "idle")
        self.set_animation(anim)

    def update_state(self, emotion: Optional[str] = None, action: Optional[str] = None):
        """
        Resolves active animation based on action and emotion priority.
        Actions generally determine movement unless emotion indicates high distress or joy.
        """
        if emotion:
            self.current_emotion = emotion.lower()
        if action:
            self.current_action = action.lower()

        # Emotion priority when fearful or sad
        if self.current_emotion in ("fearful", "sad"):
            anim = self.EMOTION_MAP[self.current_emotion]
        elif self.current_action in self.ACTION_MAP:
            anim = self.ACTION_MAP[self.current_action]
        elif self.current_emotion in self.EMOTION_MAP:
            anim = self.EMOTION_MAP[self.current_emotion]
        else:
            anim = "idle"

        self.set_animation(anim)

    def update(
        self,
        dt: float = 0.016,
        emotion: Optional[str] = None,
        action: Optional[str] = None,
        dx: Optional[float] = None,
        **kwargs,
    ):
        """
        Updates animation frame based on elapsed time dt and animation fps.
        Handles facing direction if horizontal velocity dx is provided.
        """
        # Update facing direction if movement is indicated
        if dx is not None and abs(dx) > 0.05:
            self.facing_right = dx > 0

        # Update emotion/action if provided
        if emotion is not None or action is not None:
            self.update_state(emotion=emotion, action=action)

        frames = self.animations.get(self.current_animation, [])
        if not frames:
            return

        fps = self.DEFAULT_FPS.get(self.current_animation, 8.0) * self.anim_speed_multiplier
        frame_duration = 1.0 / max(0.1, fps)

        self.time_in_frame += dt

        if self.time_in_frame >= frame_duration:
            advance = int(self.time_in_frame // frame_duration)
            self.time_in_frame %= frame_duration

            if self.current_animation in self.ONE_SHOT_ANIMS:
                if self.current_frame_idx + advance < len(frames):
                    self.current_frame_idx += advance
                else:
                    self.current_frame_idx = len(frames) - 1
                    self.is_finished = True
            else:
                self.current_frame_idx = (self.current_frame_idx + advance) % len(frames)

    def set_mood_tint(self, rgb: Tuple[int, int, int]):
        """Sets RGB tint for mood contagion visualization."""
        self.mood_tint = rgb

    def get_current_frame(self) -> pygame.Surface:
        """Returns the current surface frame with appropriate facing direction."""
        anim_dict = self.animations if self.facing_right else self.flipped_animations
        frames = anim_dict.get(self.current_animation, [])
        if not frames:
            frames = list(anim_dict.values())[0] if anim_dict else []
        if not frames:
            return pygame.Surface(self.target_size, pygame.SRCALPHA)

        idx = min(self.current_frame_idx, len(frames) - 1)
        frame = frames[idx]

        # Apply tint if not pure white
        if self.mood_tint != (255, 255, 255):
            tinted = frame.copy()
            tint_surface = pygame.Surface(self.target_size, pygame.SRCALPHA)
            tint_surface.fill((*self.mood_tint, 255))
            tinted.blit(tint_surface, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            return tinted

        return frame

    def draw(
        self,
        surface: pygame.Surface,
        x: Optional[float] = None,
        y: Optional[float] = None,
        scale_factor: float = 1.0,
        **kwargs,
    ) -> pygame.Rect:
        """
        Renders the active pet sprite onto the target surface.
        x, y: Top-left or center position. If not supplied, uses self.x, self.y.
        Returns the bounding Rect of the drawn sprite.
        """
        t0 = time.perf_counter()

        pos_x = x if x is not None else self.x
        pos_y = y if y is not None else self.y

        frame = self.get_current_frame()
        w, h = self.target_size
        if abs(scale_factor - 1.0) > 0.05:
            new_w = max(10, int(w * scale_factor))
            new_h = max(10, int(h * scale_factor))
            frame = pygame.transform.smoothscale(frame, (new_w, new_h))
            w, h = new_w, new_h

        # Render centered at pos_x, pos_y
        render_x = int(pos_x - w / 2)
        render_y = int(pos_y - h / 2)

        rect = pygame.Rect(render_x, render_y, w, h)
        surface.blit(frame, (render_x, render_y))

        render_duration_ms = (time.perf_counter() - t0) * 1000.0
        self._render_times.append(render_duration_ms)
        if len(self._render_times) > 30:
            self._render_times.pop(0)
        self.avg_render_time_ms = sum(self._render_times) / len(self._render_times)

        return rect
