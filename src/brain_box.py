"""
Brain Box - Real-time Autonomous Decision & Contextual Bandit Sidebar for AURA.
Specifications:
- Right sidebar (250px wide), dark sleek background
- Live Facial Expression: HAPPY, SAD, SURPRISED, FEARFUL, NEUTRAL
- Autonomous Bandit Decision: Context -> Action with Q-value & Exploit/Explore tag
- Learned Context Q-Table / Action Preferences preview
- Frame counter & Emotion reaction overlay
- Event History Log with timestamps
"""
import time
from collections import deque
from typing import Dict, List, Optional, Tuple
import pygame


class BrainBox:
    """
    Autonomous State & Contextual Bandit Sidebar for AURA.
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
        self.font = pygame.font.SysFont("consolas", 12)
        self.font_bold = pygame.font.SysFont("consolas", 12, bold=True)
        self.font_title = pygame.font.SysFont("consolas", 13, bold=True)
        self.font_small = pygame.font.SysFont("consolas", 11)

        # Event History Queue (last 5 events formatted as "[MM:SS] Event description")
        self.event_queue = deque(maxlen=5)
        self.start_time = time.time()

        # Input & state tracking
        self.last_input: str = "None"
        self.attack_flag: bool = False
        self.conflict_flag: bool = False
        self.semantic_poisoning_alert: bool = False

        # Defense Button Hitbox (stored for mouse click hit testing)
        self.defense_btn_rect: Optional[pygame.Rect] = None
        self.report_btn_rect: Optional[pygame.Rect] = None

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
        self.CYAN_TEXT = (56, 189, 248)

        self.log_event("Autonomous Pet Brain Initialized")

    def handle_click(self, pos: Tuple[int, int]) -> Optional[str]:
        """
        Handle mouse click on Brain Box.
        Returns 'TOGGLE_DEFENSE' if the defense button was clicked.
        """
        if not self.visible:
            return None
        # Convert screen pos to local brain box surface pos
        local_x = pos[0] - self.x
        local_y = pos[1] - self.y
        if self.defense_btn_rect and self.defense_btn_rect.collidepoint(local_x, local_y):
            self.needs_redraw = True
            return "TOGGLE_DEFENSE"
        if self.report_btn_rect and self.report_btn_rect.collidepoint(local_x, local_y):
            self.needs_redraw = True
            return "REPORT_ISSUE"
        return None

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
        cat_status: str = "ACTIVE",
        observed_emotion: str = "neutral",
        emotion_confidence: float = 0.0,
        bandit_info: Optional[Dict[str, any]] = None,
        fgsm_active: bool = False,
        defense_stats: Optional[Dict[str, any]] = None,
        witch_bandit_info: Optional[Dict[str, any]] = None,
    ):
        """Draws the Autonomous Brain Sidebar."""
        surf = self.surface
        surf.fill((0, 0, 0, 0))

        # Background
        bg_rect = pygame.Rect(0, 0, self.WIDTH, self.screen_height)
        pygame.draw.rect(surf, self.BG_COLOR, bg_rect)
        # Left boundary line
        pygame.draw.line(surf, self.BORDER_COLOR[:3], (0, 0), (0, self.screen_height), 2)

        x_pad = 12
        y = 12

        # Header Title
        title_surf = self.font_title.render("┌─ AUTONOMOUS BRAIN ────────┐", True, self.HEADER_COLOR)
        surf.blit(title_surf, (x_pad - 4, y))
        y += 22

        # ==========================================
        # SECTION 1: PERCEPTION (FACIAL EXPRESSION)
        # ==========================================
        sec1 = self.font_bold.render("USER FACIAL EMOTION", True, self.SECTION_HEADER)
        surf.blit(sec1, (x_pad, y))
        y += 18

        emot_colors = {
            "happy": self.GREEN_TEXT,
            "sad": self.CYAN_TEXT,
            "surprised": self.YELLOW_TEXT,
            "fearful": self.RED_TEXT,
            "neutral": self.TEXT_COLOR,
        }
        e_color = emot_colors.get(observed_emotion.lower(), self.TEXT_COLOR)
        conf_pct = int(emotion_confidence * 100)
        emot_text = f"{observed_emotion.upper()} ({conf_pct}%)"
        val_emot = self.font_bold.render(emot_text, True, e_color)
        surf.blit(val_emot, (x_pad + 4, y))
        y += 22

        # Hand Gesture & Cat Status
        lbl_status = self.font.render(f"Cat Status: {cat_status}", True, self.MUTED_TEXT)
        surf.blit(lbl_status, (x_pad, y))
        y += 16
        lbl_gest = self.font.render(f"Hand Gesture: {detected_gesture}", True, self.HEADER_COLOR if detected_gesture != "NONE" else self.MUTED_TEXT)
        surf.blit(lbl_gest, (x_pad, y))
        y += 22

        pygame.draw.line(surf, (51, 65, 85), (x_pad, y), (self.WIDTH - x_pad, y), 1)
        y += 8

        # ==========================================
        # SECTION 2: CONTEXTUAL BANDIT DECISION
        # ==========================================
        sec2 = self.font_bold.render("CONTEXTUAL BANDIT", True, self.SECTION_HEADER)
        surf.blit(sec2, (x_pad, y))
        y += 18

        if bandit_info:
            action = bandit_info.get("action", current_animation).upper()
            is_exploring = bandit_info.get("is_exploring", False)
            q_val = bandit_info.get("q_val", 0.0)
            tag = "EXPLORE" if is_exploring else "EXPLOIT"
            tag_color = self.YELLOW_TEXT if is_exploring else self.GREEN_TEXT

            surf.blit(self.font.render(f"Decided: {action}", True, self.TEXT_COLOR), (x_pad, y))
            surf.blit(self.font_bold.render(f"[{tag}]", True, tag_color), (x_pad + 155, y))
            y += 16

            surf.blit(self.font.render(f"Q({observed_emotion}, {action.lower()}): {q_val:+.2f}", True, self.MUTED_TEXT), (x_pad, y))
            y += 18

            # Best learned action for current observed emotion
            best_act = bandit_info.get("best_action", "idle").upper()
            best_q = bandit_info.get("best_q", 0.0)
            surf.blit(self.font_small.render(f"Best: {best_act} (Q={best_q:+.2f})", True, self.CYAN_TEXT), (x_pad, y))
            y += 18

            total_dec = bandit_info.get("total_decisions", 0)
            total_rew = bandit_info.get("total_rewards", 0)
            surf.blit(self.font_small.render(f"Decisions: {total_dec} | Feedback: {total_rew}", True, self.MUTED_TEXT), (x_pad, y))
            y += 20
        else:
            surf.blit(self.font.render(f"Active Action: {current_animation.upper()}", True, self.TEXT_COLOR), (x_pad, y))
            y += 20

        # Emotion reaction overlay (thumbs up/down reaction)
        if emotion_overlay != "NONE" and overlay_timer > 0.0:
            emot_color = self.GREEN_TEXT if emotion_overlay == "HAPPY" else self.RED_TEXT
            overlay_str = f"Reaction: {emotion_overlay} ({overlay_timer:3.1f}s)"
            surf.blit(self.font_bold.render(overlay_str, True, emot_color), (x_pad, y))
            y += 18

        pygame.draw.line(surf, (51, 65, 85), (x_pad, y), (self.WIDTH - x_pad, y), 1)
        y += 8

        # ==========================================
        # SECTION 3: TOP LEARNED PREFERENCES
        # ==========================================
        sec3 = self.font_bold.render("LEARNED PREFERENCES", True, self.SECTION_HEADER)
        surf.blit(sec3, (x_pad, y))
        y += 18

        if bandit_info and "all_best" in bandit_info:
            all_b = bandit_info["all_best"]
            cur_ctx = observed_emotion.lower()

            # Always display the currently observed emotion at the top, then other emotions
            sorted_contexts = [cur_ctx] + [c for c in all_b.keys() if c != cur_ctx]
            for ctx_name in sorted_contexts[:3]:
                if ctx_name in all_b:
                    top_a, top_q = all_b[ctx_name]
                    ctx_label = ctx_name.capitalize()[:7]
                    is_current = (ctx_name == cur_ctx)
                    q_col = self.GREEN_TEXT if top_q > 0.25 else (self.RED_TEXT if top_q < -0.1 else self.TEXT_COLOR)
                    bullet = "▶" if is_current else " "
                    line = f"{bullet}{ctx_label:6s} -> {top_a[:5]:5s} ({top_q:+.2f})"
                    surf.blit(self.font_small.render(line, True, q_col), (x_pad, y))
                    y += 14
            y += 2

        # ==========================================
        # SECTION 3B: WITCH BANDIT PREFERENCES
        # ==========================================
        if witch_bandit_info is not None:
            pygame.draw.line(surf, (51, 65, 85), (x_pad, y), (self.WIDTH - x_pad, y), 1)
            y += 6
            sec3w = self.font_bold.render("WITCH BANDIT", True, (167, 139, 250))
            surf.blit(sec3w, (x_pad, y))
            y += 18

            w_action = witch_bandit_info.get("action", "idle").upper()
            w_exploring = witch_bandit_info.get("is_exploring", False)
            w_q = witch_bandit_info.get("q_val", 0.0)
            w_tag = "EXPLORE" if w_exploring else "EXPLOIT"
            w_tag_col = self.YELLOW_TEXT if w_exploring else self.GREEN_TEXT
            surf.blit(self.font.render(f"Action: {w_action}", True, self.TEXT_COLOR), (x_pad, y))
            surf.blit(self.font_bold.render(f"[{w_tag}]", True, w_tag_col), (x_pad + 155, y))
            y += 16

            surf.blit(self.font_small.render(f"Q({observed_emotion}, {w_action.lower()}): {w_q:+.2f}", True, self.MUTED_TEXT), (x_pad, y))
            y += 16

            if "all_best" in witch_bandit_info:
                w_all_b = witch_bandit_info["all_best"]
                cur_ctx = observed_emotion.lower()
                sorted_w = [cur_ctx] + [c for c in w_all_b.keys() if c != cur_ctx]
                for ctx_name in sorted_w[:3]:
                    if ctx_name in w_all_b:
                        top_a, top_q = w_all_b[ctx_name]
                        ctx_label = ctx_name.capitalize()[:7]
                        is_current = (ctx_name == cur_ctx)
                        q_col = self.GREEN_TEXT if top_q > 0.25 else (self.RED_TEXT if top_q < -0.1 else self.TEXT_COLOR)
                        bullet = "▶" if is_current else " "
                        line = f"{bullet}{ctx_label:6s} -> {top_a[:5]:5s} ({top_q:+.2f})"
                        surf.blit(self.font_small.render(line, True, q_col), (x_pad, y))
                        y += 14
                y += 2

        # ==========================================
        # SECTION 4: ADVERSARIAL DEFENSE (When FGSM Active)
        # ==========================================
        if fgsm_active or (defense_stats and defense_stats.get("active", False)):
            pygame.draw.line(surf, (79, 70, 229), (x_pad, y), (self.WIDTH - x_pad, y), 1)
            y += 6
            sec_def = self.font_bold.render("TEMPORAL DEFENSE (5-FR)", True, (167, 139, 250))
            surf.blit(sec_def, (x_pad, y))
            y += 16

            is_def_on = defense_stats.get("active", False) if defense_stats else False
            btn_w = self.WIDTH - (2 * x_pad)
            btn_h = 24
            self.defense_btn_rect = pygame.Rect(x_pad, y, btn_w, btn_h)

            # Draw toggle button with status-dependent theme
            btn_bg = (16, 185, 129, 220) if is_def_on else (55, 65, 81, 200)
            btn_border = (52, 211, 153) if is_def_on else (156, 163, 175)
            pygame.draw.rect(surf, btn_bg, self.defense_btn_rect, border_radius=5)
            pygame.draw.rect(surf, btn_border, self.defense_btn_rect, width=1, border_radius=5)

            status_str = "🛡️ DEFENSE: ON (Active)" if is_def_on else "🛡️ DEFENSE: OFF (Click)"
            lbl_btn = self.font_bold.render(status_str, True, (255, 255, 255) if is_def_on else (209, 213, 219))
            surf.blit(lbl_btn, (x_pad + 12, y + 5))
            y += 28

            # FPS Cost & Defense Latency
            fps_cost = defense_stats.get("fps_cost", 0.0) if defense_stats else 0.0
            lat_ms = defense_stats.get("latency_ms", 0.0) if defense_stats else 0.0
            cost_str = f"Overhead: {lat_ms:.2f}ms (~{fps_cost:.2f} FPS)"
            surf.blit(self.font_small.render(cost_str, True, self.CYAN_TEXT), (x_pad, y))
            y += 15

            # Accuracy Benchmark: Attack Only vs Defended
            atk_acc = defense_stats.get("attack_only_acc", 0.0) if defense_stats else 0.0
            def_acc = defense_stats.get("defended_acc", 0.0) if defense_stats else 0.0
            blocked = defense_stats.get("attacks_blocked", 0) if defense_stats else 0

            acc_line1 = f"Attack-Only Acc:   {atk_acc:5.1f}%"
            acc_line2 = f"Attack+Defense Acc: {def_acc:5.1f}%"
            surf.blit(self.font_small.render(acc_line1, True, self.RED_TEXT), (x_pad, y))
            y += 14
            surf.blit(self.font_small.render(acc_line2, True, self.GREEN_TEXT), (x_pad, y))
            y += 14
            surf.blit(self.font_small.render(f"Attacks Blocked:   {blocked}", True, self.YELLOW_TEXT), (x_pad, y))
            y += 16
        else:
            self.defense_btn_rect = None

        # ==========================================
        # SECTION 5: HISTORY LOG (Last 4 events)
        # ==========================================
        pygame.draw.line(surf, (51, 65, 85), (x_pad, y), (self.WIDTH - x_pad, y), 1)
        y += 6
        sec5 = self.font_bold.render("HISTORY", True, self.SECTION_HEADER)
        surf.blit(sec5, (x_pad, y))
        y += 16

        events = list(self.event_queue)[-4:]
        if not events:
            surf.blit(self.font.render("(no events yet)", True, self.MUTED_TEXT), (x_pad, y))
            y += 14
        else:
            for ev in events:
                surf.blit(self.font_small.render(ev[:31], True, self.TEXT_COLOR), (x_pad, y))
                y += 13

        # Footer guide & closing frame
        y_footer = self.screen_height - 95
        pygame.draw.line(surf, (51, 65, 85), (x_pad, y_footer), (self.WIDTH - x_pad, y_footer), 1)
        y_footer += 8

        lbl_f1 = self.font_small.render("✋ Palm: Summon / Spawn", True, self.MUTED_TEXT)
        lbl_f2 = self.font_small.render("✊ Fist: Dismiss (Play dead)", True, self.MUTED_TEXT)
        lbl_f3 = self.font_small.render("👍 Thumbs Up: Reward (+1)", True, self.GREEN_TEXT)
        lbl_f4 = self.font_small.render("👎 Thumbs Down: Punish (-1)", True, self.RED_TEXT)

        surf.blit(lbl_f1, (x_pad, y_footer))
        surf.blit(lbl_f2, (x_pad, y_footer + 14))
        surf.blit(lbl_f3, (x_pad, y_footer + 28))
        surf.blit(lbl_f4, (x_pad, y_footer + 42))

        # Report Issue Button (always visible above closing border)
        rep_w = self.WIDTH - (2 * x_pad)
        rep_h = 22
        rep_y = self.screen_height - 46
        self.report_btn_rect = pygame.Rect(x_pad, rep_y, rep_w, rep_h)
        pygame.draw.rect(surf, (185, 28, 28, 220), self.report_btn_rect, border_radius=5)
        pygame.draw.rect(surf, (248, 113, 113), self.report_btn_rect, width=1, border_radius=5)
        rep_lbl = self.font_bold.render("REPORT ISSUE [B]", True, (255, 255, 255))
        surf.blit(rep_lbl, (x_pad + (rep_w - rep_lbl.get_width()) // 2, rep_y + 4))

        close_surf = self.font_title.render("└───────────────────────────┘", True, self.HEADER_COLOR)
        surf.blit(close_surf, (x_pad - 4, self.screen_height - 22))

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
        observed_emotion: str = "neutral",
        emotion_confidence: float = 0.0,
        bandit_info: Optional[Dict[str, any]] = None,
        fgsm_active: bool = False,
        defense_stats: Optional[Dict[str, any]] = None,
        witch_bandit_info: Optional[Dict[str, any]] = None,
        speech_online: bool = False,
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
                observed_emotion=observed_emotion,
                emotion_confidence=emotion_confidence,
                bandit_info=bandit_info,
                fgsm_active=fgsm_active,
                defense_stats=defense_stats,
                witch_bandit_info=witch_bandit_info,
            )

        surface.blit(self.surface, (self.x, self.y))
        dot_color = (34, 197, 94) if speech_online else (234, 179, 8)
        pygame.draw.circle(surface, dot_color, (self.x + self.surface.get_width() - 14, self.y + 16), 5)
