"""
Brain Box - Real-time Direct Animation & Emotion Overlay Sidebar for AURA.
Specifications:
- Right sidebar (250px wide), black background
- Raw Animation State Display:
    * Current Animation: WALK (looping)
    * Frame: 3/6
    * Emotion Overlay: NONE / HAPPY / HURT (from reward/punish)
    * Last Input: Space (+1) / Backspace (-1) / Key [1-8]
- History Log with timestamps
- Monospace font Consolas 13pt
- Updated at 5Hz (every 6 frames at 30fps) to save CPU
"""
import time
from collections import deque
from typing import Optional, Dict, List, Any
import pygame


class BrainBox:
    """
    Direct Animation State Sidebar for AURA.
    Width: 250px, Full height. Black background.
    """
    WIDTH = 250

    def __init__(self, screen_height: int = 720, screen_width: int = 1280, x_offset: Optional[int] = None):
        self.screen_height = screen_height
        self.screen_width = screen_width
        self.x = screen_width - self.WIDTH if x_offset is None else x_offset
        self.y = 0

        self.surface = pygame.Surface((self.WIDTH, screen_height), pygame.SRCALPHA)
        self.visible = True

        # 5Hz update interval (every 6 frames at 30fps)
        self.update_interval_frames = 6
        self.frame_counter = 0
        self.needs_redraw = True

        # Typography
        pygame.font.init()
        self.font = pygame.font.SysFont("consolas", 13)
        self.font_bold = pygame.font.SysFont("consolas", 13, bold=True)
        self.font_title = pygame.font.SysFont("consolas", 14, bold=True)
        self.font_small = pygame.font.SysFont("consolas", 11)

        # Event History Queue (last 5 events formatted as "[MM:SS] Event description")
        self.event_queue = deque(maxlen=5)
        self.start_time = time.time()

        # Input & state tracking
        self.last_input: str = "None"
        self.attack_flag: bool = False
        self.conflict_flag: bool = False
        self.semantic_poisoning_alert: bool = False

        # Palette
        self.BG_COLOR = (0, 0, 0, 240)
        self.BORDER_COLOR = (45, 55, 72, 230)
        self.HEADER_COLOR = (125, 211, 252)
        self.SECTION_HEADER = (226, 232, 240)
        self.TEXT_COLOR = (203, 213, 225)
        self.MUTED_TEXT = (100, 116, 139)
        self.GREEN_TEXT = (34, 197, 94)
        self.YELLOW_TEXT = (250, 204, 21)
        self.RED_TEXT = (239, 68, 68)

        self.log_event("Animation Controller Initialized")

    def log_event(self, description: str):
        """Append a timestamped event formatted as [MM:SS] Event description."""
        elapsed = int(time.time() - self.start_time)
        mm = elapsed // 60
        ss = elapsed % 60
        timestamp = f"[{mm:02d}:{ss:02d}]"
        self.event_queue.append(f"{timestamp} {description}")
        self.needs_redraw = True

    def toggle_visibility(self):
        """Toggle visibility with Key H."""
        self.visible = not self.visible
        self.log_event(f"Sidebar {'shown' if self.visible else 'hidden'}")

    def render_panel(
        self,
        current_animation: str = "idle",
        frame_idx: int = 1,
        total_frames: int = 8,
        emotion_overlay: str = "NONE",
        overlay_timer: float = 0.0,
        is_looping: bool = True,
        is_holding: bool = False,
        detected_gesture: str = "NONE",
        cat_status: str = "ALIVE",
    ):
        """Draws the Animation State Sidebar."""
        surf = self.surface
        surf.fill((0, 0, 0, 0))

        # Background
        bg_rect = pygame.Rect(0, 0, self.WIDTH, self.screen_height)
        pygame.draw.rect(surf, self.BG_COLOR, bg_rect)
        # Left boundary line
        pygame.draw.line(surf, self.BORDER_COLOR[:3], (0, 0), (0, self.screen_height), 2)

        x_pad = 14
        y = 14

        # Header Title
        title_surf = self.font_title.render("┌─ ANIMATION STATE ──────────┐", True, self.HEADER_COLOR)
        surf.blit(title_surf, (x_pad - 6, y))
        y += 26

        # ==========================================
        # SECTION 1: RAW ANIMATION STATE
        # ==========================================
        sec1 = self.font_bold.render("ACTIVE SPRITE", True, self.SECTION_HEADER)
        surf.blit(sec1, (x_pad, y))
        y += 20

        # Current Animation: WALK (looping) / JUMP (hold)
        mode_str = "(looping)" if is_looping else ("(held)" if is_holding else "(play once)")
        anim_title = f"{current_animation.upper()} {mode_str}"
        anim_color = self.GREEN_TEXT if is_looping else self.YELLOW_TEXT
        
        lbl_anim = self.font.render("Current Animation:", True, self.MUTED_TEXT)
        surf.blit(lbl_anim, (x_pad, y))
        y += 18

        val_anim = self.font_bold.render(anim_title, True, anim_color)
        surf.blit(val_anim, (x_pad + 4, y))
        y += 22

        # Cat Status & Spawn State
        lbl_status = self.font.render("Cat Status:", True, self.MUTED_TEXT)
        surf.blit(lbl_status, (x_pad, y))
        y += 18

        status_color = self.GREEN_TEXT if cat_status.upper() in ("ACTIVE", "ALIVE", "SPAWNED", "HAPPY") else (self.RED_TEXT if "DEAD" in cat_status.upper() or "DESPAWN" in cat_status.upper() or "HIDDEN" in cat_status.upper() else self.YELLOW_TEXT)
        val_status = self.font_bold.render(cat_status, True, status_color)
        surf.blit(val_status, (x_pad + 4, y))
        y += 22

        # Detected Hand Gesture
        lbl_gest = self.font.render("Detected Gesture:", True, self.MUTED_TEXT)
        surf.blit(lbl_gest, (x_pad, y))
        y += 18

        gest_color = self.HEADER_COLOR if detected_gesture != "NONE" else self.MUTED_TEXT
        val_gest = self.font_bold.render(detected_gesture, True, gest_color)
        surf.blit(val_gest, (x_pad + 4, y))
        y += 22

        # Frame: 3/6
        frame_str = f"Frame: {frame_idx}/{total_frames}"
        frame_surf = self.font.render(frame_str, True, self.TEXT_COLOR)
        surf.blit(frame_surf, (x_pad, y))
        y += 20

        # Emotion Overlay: NONE / HAPPY / HURT (from reward/punish)
        lbl_emot = self.font.render("Emotion Overlay:", True, self.MUTED_TEXT)
        surf.blit(lbl_emot, (x_pad, y))
        y += 18

        if emotion_overlay != "NONE" and overlay_timer > 0.0:
            emot_color = self.GREEN_TEXT if emotion_overlay == "HAPPY" else self.RED_TEXT
            overlay_str = f"{emotion_overlay} ({overlay_timer:3.1f}s)"
        else:
            emot_color = self.MUTED_TEXT
            overlay_str = "NONE"

        val_emot = self.font_bold.render(overlay_str, True, emot_color)
        surf.blit(val_emot, (x_pad + 4, y))
        y += 22

        # Last Input: Space (+1) / Backspace (-1)
        lbl_input = self.font.render("Last Input:", True, self.MUTED_TEXT)
        surf.blit(lbl_input, (x_pad, y))
        y += 18

        val_input = self.font.render(self.last_input, True, self.TEXT_COLOR)
        surf.blit(val_input, (x_pad + 4, y))
        y += 26

        # Alert banners if applicable
        if self.semantic_poisoning_alert:
            alert_box = pygame.Rect(x_pad, y, self.WIDTH - 2 * x_pad, 22)
            pygame.draw.rect(surf, (220, 38, 38, 230), alert_box, border_radius=3)
            alert_txt = self.font_bold.render("! PERCEPTION ATTACK !", True, (255, 255, 255))
            surf.blit(alert_txt, (x_pad + 6, y + 4))
            y += 28
        elif self.conflict_flag:
            conf_box = pygame.Rect(x_pad, y, self.WIDTH - 2 * x_pad, 22)
            pygame.draw.rect(surf, (180, 83, 9, 230), conf_box, border_radius=3)
            conf_txt = self.font_bold.render("! MODALITY CONFLICT !", True, (254, 243, 199))
            surf.blit(conf_txt, (x_pad + 6, y + 4))
            y += 28
        else:
            pygame.draw.line(surf, (51, 65, 85), (x_pad, y), (self.WIDTH - x_pad, y), 1)
            y += 12

        # ==========================================
        # SECTION 2: HISTORY LOG (Last 5 events)
        # ==========================================
        sec2 = self.font_bold.render("HISTORY", True, self.SECTION_HEADER)
        surf.blit(sec2, (x_pad, y))
        y += 20

        events = list(self.event_queue)
        if not events:
            none_s = self.font.render("(no events yet)", True, self.MUTED_TEXT)
            surf.blit(none_s, (x_pad, y))
        else:
            for ev in events:
                ev_render = self.font_small.render(ev[:31], True, self.TEXT_COLOR)
                surf.blit(ev_render, (x_pad, y))
                y += 15

        # Footer guide & closing frame
        y_footer = self.screen_height - 90
        pygame.draw.line(surf, (51, 65, 85), (x_pad, y_footer), (self.WIDTH - x_pad, y_footer), 1)
        y_footer += 8

        lbl_f1 = self.font_small.render("Palm: Spawn cat (bottom/side)", True, self.MUTED_TEXT)
        lbl_f2 = self.font_small.render("Fist: Play dead & disappear", True, self.MUTED_TEXT)
        lbl_f3 = self.font_small.render("Thumbs Up: Reward (+1)", True, self.MUTED_TEXT)
        lbl_f4 = self.font_small.render("Thumbs Down: Punish (-1)", True, self.MUTED_TEXT)

        surf.blit(lbl_f1, (x_pad, y_footer))
        surf.blit(lbl_f2, (x_pad, y_footer + 14))
        surf.blit(lbl_f3, (x_pad, y_footer + 28))
        surf.blit(lbl_f4, (x_pad, y_footer + 42))

        close_surf = self.font_title.render("└────────────────────────────┘", True, self.HEADER_COLOR)
        surf.blit(close_surf, (x_pad - 6, self.screen_height - 24))

    def update_and_draw(
        self,
        surface: pygame.Surface,
        current_animation: str = "idle",
        frame_idx: int = 1,
        total_frames: int = 8,
        emotion_overlay: str = "NONE",
        overlay_timer: float = 0.0,
        is_looping: bool = True,
        is_holding: bool = False,
        detected_gesture: str = "NONE",
        cat_status: str = "ALIVE",
        force_draw: bool = False
    ):
        """Updates Brain Box cache at 5Hz or when dirty and blits to target surface."""
        if not self.visible:
            return

        self.frame_counter += 1
        if self.frame_counter >= self.update_interval_frames or self.needs_redraw or force_draw:
            self.frame_counter = 0
            self.needs_redraw = False
            self.render_panel(
                current_animation=current_animation,
                frame_idx=frame_idx,
                total_frames=total_frames,
                emotion_overlay=emotion_overlay,
                overlay_timer=overlay_timer,
                is_looping=is_looping,
                is_holding=is_holding,
                detected_gesture=detected_gesture,
                cat_status=cat_status,
            )

        surface.blit(self.surface, (self.x, self.y))
