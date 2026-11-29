"""
Witch Sprite Animator for AURA
------------------------------
Loads all directional sprite sheets from assets/witch/ (idle, walk, run across
down, up, right, northeast, southeast, and side) and automatically mirrors
right/northeast/southeast for left/northwest/southwest.
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pygame


class WitchAnimator:
    """Directional 8-way sprite animator for the Witch character."""

    DIRECTIONS = ("down", "up", "right", "northeast", "southeast")
    MOTIONS = ("idle", "walk", "run")

    def __init__(self, assets_dir: Optional[Path] = None, target_size: Tuple[int, int] = (230, 230), fps: float = 14.0):
        if assets_dir is None:
            assets_dir = Path(__file__).resolve().parent.parent / "assets" / "witch"
        self.assets_dir = Path(assets_dir)
        self.target_size = target_size
        self.fps = fps
        self.animations: Dict[str, List[pygame.Surface]] = {}
        self.current_anim = "idle-down"
        self.frame_idx = 0
        self.timer = 0.0
        self.facing_right = True
        self.mood_tint: Optional[Tuple[int, int, int]] = None
        self._load_all()

    def _load_sheet(self, name: str) -> List[pygame.Surface]:
        json_path = self.assets_dir / f"witch-{name}.json"
        png_path = self.assets_dir / f"witch-{name}.png"
        if not json_path.exists() or not png_path.exists():
            return []

        sheet = pygame.image.load(str(png_path)).convert_alpha()
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        frames_dict = meta.get("frames", {})
        frames: List[pygame.Surface] = []

        for key in sorted(frames_dict.keys(), key=lambda k: int(k) if k.isdigit() else k):
            f = frames_dict[key]
            rect = pygame.Rect(int(f["x"]), int(f["y"]), int(f["w"]), int(f["h"]))
            sub = sheet.subsurface(rect)
            scaled = pygame.transform.smoothscale(sub, self.target_size)
            frames.append(scaled)
        return frames

    def _load_all(self):
        for motion in self.MOTIONS:
            for direction in self.DIRECTIONS:
                key = f"{motion}-{direction}"
                frames = self._load_sheet(key)
                if frames:
                    self.animations[key] = frames
                    # Auto-mirror right-facing directions for left-facing equivalents
                    if "right" in direction:
                        left_dir = direction.replace("right", "left")
                        self.animations[f"{motion}-{left_dir}"] = [
                            pygame.transform.flip(fr, True, False) for fr in frames
                        ]
                    elif "east" in direction:
                        west_dir = direction.replace("east", "west")
                        self.animations[f"{motion}-{west_dir}"] = [
                            pygame.transform.flip(fr, True, False) for fr in frames
                        ]

        side_frames = self._load_sheet("walk-side")
        if side_frames:
            self.animations["walk-side"] = side_frames

        # Aliases so existing PetAnimator-style calls still work
        if "idle-down" in self.animations:
            self.animations.setdefault("idle", self.animations["idle-down"])
        if "walk-right" in self.animations:
            self.animations.setdefault("walk", self.animations["walk-right"])
        if "run-right" in self.animations:
            self.animations.setdefault("run", self.animations["run-right"])
        if "run-up" in self.animations:
            self.animations.setdefault("jump", self.animations["run-up"])
        if "idle-down" in self.animations:
            self.animations.setdefault("hurt", self.animations["idle-down"])
            self.animations.setdefault("itch", self.animations["idle-down"])
            self.animations.setdefault("dead", self.animations["idle-down"])

    @property
    def current_animation(self) -> str:
        return self.current_anim

    @property
    def current_frame_idx(self) -> int:
        return self.frame_idx

    @property
    def is_finished(self) -> bool:
        frames = self.animations.get(self.current_anim, [])
        return len(frames) > 0 and self.frame_idx >= len(frames) - 1

    def get_current_frame(self) -> Optional[pygame.Surface]:
        frames = self.animations.get(self.current_anim)
        if not frames:
            return None
        return frames[self.frame_idx % len(frames)]

    def set_animation(self, name: str, restart: bool = False):
        if name not in self.animations:
            name = "idle-down" if "idle-down" in self.animations else next(iter(self.animations), name)
        if name != self.current_anim or restart:
            self.current_anim = name
            self.frame_idx = 0
            self.timer = 0.0

    def set_mood_tint(self, tint: Optional[Tuple[int, int, int]]):
        self.mood_tint = tint

    def update(self, dt: float, dx: float = 0.0):
        frames = self.animations.get(self.current_anim)
        if not frames:
            return
        self.timer += dt
        frame_dur = 1.0 / self.fps
        while self.timer >= frame_dur:
            self.timer -= frame_dur
            self.frame_idx = (self.frame_idx + 1) % len(frames)

    def draw(self, surface: pygame.Surface, x: float, y: float, scale_factor: float = 1.0, flip_x: bool = False):
        frames = self.animations.get(self.current_anim)
        if not frames:
            return
        surf = frames[self.frame_idx % len(frames)]
        if flip_x:
            surf = pygame.transform.flip(surf, True, False)
        if scale_factor != 1.0:
            w, h = surf.get_size()
            surf = pygame.transform.smoothscale(surf, (max(1, int(w * scale_factor)), max(1, int(h * scale_factor))))
        if self.mood_tint and self.mood_tint != (255, 255, 255):
            tinted = surf.copy()
            tinted.fill((*self.mood_tint, 255), special_flags=pygame.BLEND_RGBA_MULT)
            surf = tinted
        rect = surf.get_rect(center=(int(x), int(y)))
        surface.blit(surf, rect)
