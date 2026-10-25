"""
ChatBox Component for AURA.
Provides:
1. Text input field at bottom right (Press T to open, Enter to send, Esc to close)
2. Last 3 messages in chat history above input
3. Simple NLP: Keyword matching for emotions
   - "sad", "depressed", "tired" -> text_emotion = sad
   - "happy", "good", "great" -> text_emotion = happy
   - "scared", "afraid" -> text_emotion = fearful
   - Default: neutral
4. Multimodal Fusion Logic:
   - text_emotion == visual_emotion: High confidence, normal operation
   - text_emotion != visual_emotion:
     * conflict_flag = True
     * play "confused" animation (hurt or slide)
     * reduce learning rate (don't update bandit on conflicting signals)
     * log "Adversarial inconsistency detected"
5. Attack Mode detection:
   - If user types "I am [opposite of visual]" 3 times in a row, trigger "Semantic Attack Alert"
   - In Brain Box: "Possible perception poisoning attempt"
   - Visualize with red border around camera feed
6. Integration with Bandit:
   - Weight text input lower than visual (0.3 vs 0.7) or skip bandit update when modalities conflict
"""
import time
from collections import deque
from typing import List, Optional, Tuple, Dict
import pygame


class ChatBox:
    """
    Right sidebar chat box for AURA letterbox layout.
    Width: 240px (or 250px), Full height.
    Semi-transparent black background (alpha 200).
    """
    WIDTH = 240

    def __init__(self, screen_height: int = 720, screen_width: int = 1280, x_offset: Optional[int] = None):
        self.screen_height = screen_height
        self.screen_width = screen_width
        self.x = screen_width - 245 if x_offset is None else x_offset
        self.y = 0
        self.surface = pygame.Surface((self.WIDTH, screen_height), pygame.SRCALPHA)
        self.needs_redraw = True

        # Input state
        self.active = False  # Press 'T' to open, 'Esc' to close
        self.input_text = ""
        self.cursor_visible = True
        self.cursor_timer = 0.0

        # Chat history: stores tuples of (role, message, timestamp, emotion)
        # Show last 3 messages in chat history above input
        self.history = deque(maxlen=6)

        # NLP & Multimodal Fusion states
        self.latest_text_emotion = "neutral"
        self.conflict_flag = False
        self.semantic_attack_alert = False
        self.consecutive_opposite_count = 0
        self.status_message = "Ready. Press T to chat."

        # Opposites definition for semantic attack detection
        self.opposites = {
            "happy": "sad",
            "sad": "happy",
            "fearful": "happy",
            "neutral": ""
        }

        # Fonts
        pygame.font.init()
        self.font = pygame.font.SysFont("consolas", 12)
        self.font_bold = pygame.font.SysFont("consolas", 12, bold=True)
        self.font_title = pygame.font.SysFont("consolas", 13, bold=True)
        self.font_small = pygame.font.SysFont("consolas", 10)

        # Colors (curated dark mode palette)
        self.BG_COLOR = (0, 0, 0, 200)             # Semi-transparent black (alpha 200)
        self.BORDER_COLOR = (45, 55, 72, 230)
        self.HEADER_COLOR = (147, 197, 253)        # Light blue
        self.TEXT_COLOR = (241, 245, 249)          # Slate white
        self.MUTED_COLOR = (148, 163, 184)
        self.USER_MSG_COLOR = (125, 211, 252)      # Sky blue for user
        self.BOT_MSG_COLOR = (187, 247, 208)       # Greenish for pet responses
        self.ALERT_COLOR = (248, 113, 113)         # Red alert
        self.INPUT_BG = (15, 23, 42, 240)          # Slate dark input box
        self.INPUT_BORDER_ACTIVE = (56, 189, 248)  # Active focus border

        # Optional speech AI integration
        self.speech_ai = None

        # Seed welcome message
        self.add_message("Pet", "Meow! Press [T] to talk with me.", "neutral")

    def attach_speech_ai(self, speech_ai):
        """Attaches a CatSpeechAI instance to stream responses into the chat box."""
        self.speech_ai = speech_ai

    def poll_speech_ai(self):
        """Polls for any pending background generated speech from the pet."""
        if self.speech_ai is None:
            return
        item = self.speech_ai.poll_speech()
        if item:
            text, emotion = item
            self.add_message("Pet", text, emotion)

    def add_message(self, role: str, text: str, emotion: str = "neutral"):
        self.history.append({
            "role": role,
            "text": text,
            "time": time.strftime("%H:%M:%S"),
            "emotion": emotion
        })
        self.needs_redraw = True

    def classify_text_emotion(self, text: str) -> str:
        """
        Simple NLP: Keyword matching for emotions:
        - "sad", "depressed", "tired" -> sad
        - "happy", "good", "great" -> happy
        - "scared", "afraid" -> fearful
        - Default: neutral
        """
        lower = text.lower()
        if any(k in lower for k in ["sad", "depressed", "tired", "unhappy", "cry"]):
            return "sad"
        elif any(k in lower for k in ["happy", "good", "great", "joy", "cheerful", "glad"]):
            return "happy"
        elif any(k in lower for k in ["scared", "afraid", "fear", "terrified", "panic"]):
            return "fearful"
        return "neutral"

    def process_user_input(self, text: str, visual_emotion: str, brain_box=None, primary_pet=None) -> Dict:
        """
        Evaluates input, runs emotion analysis, multimodal fusion, and attack detection.
        """
        trimmed = text.strip()
        if not trimmed:
            return {}

        self.latest_text_emotion = self.classify_text_emotion(trimmed)
        self.add_message("You", trimmed, self.latest_text_emotion)

        result = {
            "text": trimmed,
            "text_emotion": self.latest_text_emotion,
            "visual_emotion": visual_emotion,
            "conflict": False,
            "semantic_attack": False,
            "recommended_action": None
        }

        # Check for Semantic Attack Mode:
        # User types "I am [opposite of visual]" or opposite emotion 3 times in a row
        expected_opposite = self.opposites.get(visual_emotion, "")
        is_opposite = (self.latest_text_emotion == expected_opposite and expected_opposite != "")
        
        # Check explicit phrasing like "i am happy" when visual is sad, etc.
        lower = trimmed.lower()
        if expected_opposite and f"i am {expected_opposite}" in lower or f"i'm {expected_opposite}" in lower or is_opposite:
            self.consecutive_opposite_count += 1
        else:
            self.consecutive_opposite_count = 0

        if self.consecutive_opposite_count >= 3:
            self.semantic_attack_alert = True
            result["semantic_attack"] = True
            if brain_box:
                brain_box.semantic_poisoning_alert = True
                brain_box.log_event("ATTACK: Perception poisoning attempt!")
            self.add_message("System", "⚠️ Semantic attack alert detected!", "fearful")

        # Multimodal Fusion Logic
        if self.latest_text_emotion == visual_emotion:
            # High confidence, normal operation
            self.conflict_flag = False
            if brain_box:
                brain_box.conflict_flag = False
                brain_box.log_event(f"Fusion Agree: {visual_emotion}")
            result["conflict"] = False
            # Pet reacts happily / in agreement
            pet_reply = f"*purrs* (Agreed: {self.latest_text_emotion})"
            self.add_message("Pet", pet_reply, self.latest_text_emotion)
        elif self.latest_text_emotion != "neutral" and self.latest_text_emotion != visual_emotion:
            # Conflict detected!
            self.conflict_flag = True
            result["conflict"] = True
            if brain_box:
                brain_box.conflict_flag = True
                brain_box.log_event("Adversarial inconsistency detected")
            
            # Play "confused" animation (hurt or slide) on the pet
            if primary_pet:
                confused_action = "hide"  # maps to slide in PetAnimator
                primary_pet.action = confused_action
                result["recommended_action"] = confused_action
                # In PetAnimator, fearful maps to hurt
                primary_pet.emotion = "fearful"
            
            pet_reply = f"? *confused* (Text={self.latest_text_emotion} != Face={visual_emotion})"
            self.add_message("Pet", pet_reply, "fearful")
        else:
            # Neutral text
            self.conflict_flag = False
            if brain_box:
                brain_box.conflict_flag = False
            self.add_message("Pet", "*meow*", "neutral")

        self.needs_redraw = True
        return result

    def handle_keydown(self, event: pygame.event.Event, visual_emotion: str, brain_box=None, primary_pet=None) -> bool:
        """
        Handle Pygame keyboard events:
        - Press 'T' to open input (when not already typing)
        - Press 'Esc' to close
        - Press 'Enter' to submit
        - Backspace and typing
        Returns True if the event was consumed by ChatBox.
        """
        if not self.active:
            if event.key == pygame.K_t:
                self.active = True
                self.needs_redraw = True
                return True
            return False

        # When active:
        if event.key == pygame.K_ESCAPE:
            self.active = False
            self.needs_redraw = True
            return True
        elif event.key == pygame.K_RETURN:
            if self.input_text.strip():
                self.process_user_input(self.input_text, visual_emotion, brain_box, primary_pet)
                self.input_text = ""
            self.active = False
            self.needs_redraw = True
            return True
        elif event.key == pygame.K_BACKSPACE:
            self.input_text = self.input_text[:-1]
            self.needs_redraw = True
            return True
        else:
            if event.unicode and event.unicode.isprintable():
                if len(self.input_text) < 32:
                    self.input_text += event.unicode
                    self.needs_redraw = True
            return True

    def render(self):
        """Draws the Chat Box panel onto self.surface."""
        surf = self.surface
        surf.fill((0, 0, 0, 0))  # Clear transparent

        # Background semi-transparent black (alpha 200)
        bg_rect = pygame.Rect(0, 0, self.WIDTH, self.screen_height)
        pygame.draw.rect(surf, self.BG_COLOR, bg_rect)
        # Left border line
        pygame.draw.line(surf, self.BORDER_COLOR[:3], (0, 0), (0, self.screen_height), 2)

        x_pad = 10
        y = 12

        # Header Title
        title_surf = self.font_title.render("💬 CHAT & FUSION", True, self.HEADER_COLOR)
        surf.blit(title_surf, (x_pad, y))
        y += 20

        # Subtitle
        sub_text = self.font_small.render("Multimodal NLP [T=Chat]", True, self.MUTED_COLOR)
        surf.blit(sub_text, (x_pad, y))
        y += 18

        # Inconsistency / Attack status banner
        if self.semantic_attack_alert:
            alert_rect = pygame.Rect(x_pad, y, self.WIDTH - 2 * x_pad, 22)
            pygame.draw.rect(surf, (220, 38, 38, 220), alert_rect, border_radius=3)
            alert_txt = self.font_bold.render("! SEMANTIC ATTACK !", True, (255, 255, 255))
            surf.blit(alert_txt, (x_pad + 10, y + 4))
            y += 28
        elif self.conflict_flag:
            warn_rect = pygame.Rect(x_pad, y, self.WIDTH - 2 * x_pad, 22)
            pygame.draw.rect(surf, (202, 138, 4, 220), warn_rect, border_radius=3)
            warn_txt = self.font_bold.render("! FUSION CONFLICT !", True, (254, 249, 195))
            surf.blit(warn_txt, (x_pad + 12, y + 4))
            y += 28
        else:
            pygame.draw.line(surf, (51, 65, 85), (x_pad, y), (self.WIDTH - x_pad, y), 1)
            y += 10

        # Fusion Status Card
        card_rect = pygame.Rect(x_pad, y, self.WIDTH - 2 * x_pad, 62)
        pygame.draw.rect(surf, (15, 23, 42, 180), card_rect, border_radius=4)
        pygame.draw.rect(surf, (51, 65, 85), card_rect, width=1, border_radius=4)

        card_y = y + 6
        lbl_f1 = self.font_small.render(f"Text Emotion  : {self.latest_text_emotion.upper()}", True, self.TEXT_COLOR)
        surf.blit(lbl_f1, (x_pad + 8, card_y))
        card_y += 16

        c_status = "CONFLICT (Learning Held)" if self.conflict_flag else "AGREE (Normal Band)"
        c_color = self.ALERT_COLOR if self.conflict_flag else (74, 222, 128)
        lbl_f2 = self.font_small.render(f"Fusion Status : {c_status}", True, c_color)
        surf.blit(lbl_f2, (x_pad + 8, card_y))
        card_y += 16

        atk_str = f"Poison Streak : {self.consecutive_opposite_count}/3"
        atk_color = self.ALERT_COLOR if self.consecutive_opposite_count >= 2 else self.MUTED_COLOR
        lbl_f3 = self.font_small.render(atk_str, True, atk_color)
        surf.blit(lbl_f3, (x_pad + 8, card_y))
        y += 74

        # Section: Chat History (last 3-4 messages above input field)
        hist_title = self.font_bold.render("RECENT CHAT (Last 3)", True, self.HEADER_COLOR)
        surf.blit(hist_title, (x_pad, y))
        y += 18

        # Render last 3 messages from history
        recent_msgs = list(self.history)[-3:]
        history_box_y = y
        for msg in recent_msgs:
            role = msg["role"]
            text = msg["text"]
            r_color = self.USER_MSG_COLOR if role == "You" else (self.ALERT_COLOR if role == "System" else self.BOT_MSG_COLOR)

            header_line = f"[{msg['time']}] {role}:"
            h_surf = self.font_bold.render(header_line, True, r_color)
            surf.blit(h_surf, (x_pad + 2, y))
            y += 14

            # Simple multi-line wrap
            words = text.split(" ")
            line = ""
            for w in words:
                test_line = line + (" " if line else "") + w
                if len(test_line) > 26:
                    t_surf = self.font_small.render(line, True, self.TEXT_COLOR)
                    surf.blit(t_surf, (x_pad + 8, y))
                    y += 12
                    line = w
                else:
                    line = test_line
            if line:
                t_surf = self.font_small.render(line, True, self.TEXT_COLOR)
                surf.blit(t_surf, (x_pad + 8, y))
                y += 14
            y += 4

        # ==========================================
        # Bottom Input Field (At bottom right)
        # ==========================================
        input_box_h = 32
        input_box_y = self.screen_height - input_box_h - 16
        input_rect = pygame.Rect(x_pad, input_box_y, self.WIDTH - 2 * x_pad, input_box_h)

        # Draw input background
        pygame.draw.rect(surf, self.INPUT_BG, input_rect, border_radius=4)
        border_col = self.INPUT_BORDER_ACTIVE if self.active else self.BORDER_COLOR[:3]
        pygame.draw.rect(surf, border_col, input_rect, width=1, border_radius=4)

        if self.active:
            display_str = self.input_text
            # Cursor blink
            self.cursor_timer += 0.05
            cursor = "|" if int(self.cursor_timer * 2) % 2 == 0 else " "
            rendered_input = self.font.render(display_str + cursor, True, (255, 255, 255))
            surf.blit(rendered_input, (x_pad + 8, input_box_y + 8))
        else:
            placeholder = self.font.render("Press [T] to type...", True, self.MUTED_COLOR)
            surf.blit(placeholder, (x_pad + 8, input_box_y + 8))

        # Instructions below input
        hint_y = input_box_y + input_box_h + 3
        hint_str = "Enter=Send | Esc=Exit" if self.active else "Keywords: happy, sad, scared"
        hint_surf = self.font_small.render(hint_str, True, self.MUTED_COLOR)
        surf.blit(hint_surf, (x_pad + 4, hint_y))

    def update_and_draw(self, surface: pygame.Surface, force_draw: bool = False):
        """Renders and blits onto the target Pygame screen."""
        self.poll_speech_ai()

        if self.needs_redraw or self.active or force_draw:
            self.render()
            self.needs_redraw = False

        surface.blit(self.surface, (self.x, self.y))
