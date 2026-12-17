"""
AURA - Autonomous Companion Pet System.

Features:
1. AUTONOMOUS BEHAVIOR VIA CONTEXTUAL BANDIT:
   - Continuously monitors user's facial expression using MediaPipe FaceLandmarker with Blendshapes.
   - Decides autonomously which action to take (idle, walk, run, jump_fall, slide) based on facial emotion context.
   - Epsilon-greedy exploration allows discovering new preferred reactions.
   - Learns from user feedback:
       * 👍 Thumbs Up (+1): Reinforces the cat's recent action in the current emotional context.
       * 👎 Thumbs Down (-1): Penalizes the cat's action in that emotional context.
   - Persists learned policy in data/bandit_policy.json.

2. GESTURE-ONLY CONTROLS:
   - ✋ Open Palm: Summon / Spawn cat into the scene.
   - ✊ Closed Fist: Dismiss cat (plays dead, then disappears).
   - 👍 Thumbs Up: Reward (+1) & Happy bounce reaction.
   - 👎 Thumbs Down: Punish (-1) & Hurt reaction.
   - Keyboard manual action buttons (1-7) REMOVED.
   - Keyboard space/backspace kept as backup reward/punish controllers.

3. UI LAYOUT:
   - Bottom Bar (60px): Autonomous status & feedback instructions (No manual action keys).
   - Right Sidebar (250px): Brain Box displaying facial expression, bandit choice, and learned Q-values.
   - Left Sidebar (250px): Multimodal Chat Box.
   - Center Viewport: Camera feed with face bounding bracket, emotion tag, and pet sprite.
"""
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pygame

# Import AURA components & configs
import config
from adversarial_attack import FGSMAttack, PGDAttack
from brain_box import BrainBox
from cat_speech_ai import CatSpeechAI
from chat_box import ChatBox
from contextual_bandit import ContextualBandit
from face_expression import FaceExpressionRecognizer
from pet_animator import PetAnimator
from temporal_defense import TemporalSmoothingDefense
from cat_mind_llm import CatMindLLM

# ---------- MediaPipe hand tracker wrapper ----------
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (5, 9), (9, 10), (10, 11), (11, 12),   # middle
    (9, 13), (13, 14), (14, 15), (15, 16), # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) # pinky / palm
]


def draw_custom_landmarks(image, landmarks):
    h, w = image.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx < len(pts) and end_idx < len(pts):
            cv2.line(image, pts[start_idx], pts[end_idx], (0, 255, 0), 2)
    for pt in pts:
        cv2.circle(image, pt, 4, (0, 0, 255), -1)


class HandTracker:
    def __init__(self, model_path=None, gesture_model_path=None):
        self.use_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        self.recognizer = None
        self.detector = None
        self.cnn_params = None
        self.cnn_classes = None
        self.cnn_img_size = 64

        # Load self-trained Gesture CNN if available
        cnn_weights = Path(__file__).parent.parent / "models" / "gesture_cnn.npz"
        cnn_meta = Path(__file__).parent.parent / "models" / "gesture_cnn_meta.json"
        if cnn_weights.exists() and cnn_meta.exists():
            try:
                import json
                meta = json.loads(cnn_meta.read_text())
                self.cnn_classes = meta["classes"]
                self.cnn_img_size = int(meta.get("img_size", 64))
                data = np.load(cnn_weights)
                self.cnn_params = {k: data[k] for k in data.files}
                print(f"Custom Gesture CNN loaded ({len(self.cnn_classes)} classes).")
            except Exception as e:
                print(f"Warning: could not load custom Gesture CNN: {e}")
        
        # Check gesture recognizer model first
        if gesture_model_path is None:
            gesture_model_path = Path(__file__).parent.parent / "models" / "gesture_recognizer.task"
        else:
            gesture_model_path = Path(gesture_model_path)

        if not gesture_model_path.exists():
            print(f"Downloading gesture recognizer model to {gesture_model_path}...")
            gesture_model_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                url = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
                urllib.request.urlretrieve(url, str(gesture_model_path))
            except Exception as e:
                print(f"Warning: could not download gesture recognizer: {e}")

        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        if gesture_model_path.exists():
            try:
                base_options = python.BaseOptions(model_asset_path=str(gesture_model_path))
                options = vision.GestureRecognizerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.IMAGE,
                    num_hands=1,
                    min_hand_detection_confidence=0.5,
                    min_hand_presence_confidence=0.5,
                )
                self.recognizer = vision.GestureRecognizer.create_from_options(options)
                print("GestureRecognizer initialized successfully.")
            except Exception as e:
                print(f"Failed to load GestureRecognizer: {e}")

        # Fallback to HandLandmarker if GestureRecognizer is unavailable
        if self.recognizer is None:
            if model_path is None:
                model_file = Path(__file__).parent.parent / "models" / "hand_landmarker.task"
            else:
                model_file = Path(model_path)
            if not model_file.exists():
                print(f"Downloading hand landmarker model to {model_file}...")
                model_file.parent.mkdir(parents=True, exist_ok=True)
                url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
                urllib.request.urlretrieve(url, str(model_file))

            base_options = python.BaseOptions(model_asset_path=str(model_file))
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.5,
            )
            self.detector = vision.HandLandmarker.create_from_options(options)

    def _heuristic_gesture(self, landmarks):
        """Rule-based gesture classifier for landmarks as fallback or reinforcement."""
        def dist(p1, p2):
            return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2)

        wrist = landmarks[0]
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]

        extended = []
        for tip, pip in zip(finger_tips, finger_pips):
            d_tip_wrist = dist(landmarks[tip], wrist)
            d_pip_wrist = dist(landmarks[pip], wrist)
            extended.append(d_tip_wrist > d_pip_wrist)

        thumb_tip = landmarks[4]
        thumb_mcp = landmarks[2]
        d_thumb_wrist = dist(thumb_tip, wrist)
        d_thumb_mcp = dist(thumb_mcp, wrist)
        thumb_extended = d_thumb_wrist > d_thumb_mcp

        num_ext = sum(extended)

        if num_ext >= 4:
            return "OPEN_PALM"

        # Check thumbs up / down
        if num_ext <= 1:
            # Upwards thumb: thumb tip is significantly higher (lower y) than index MCP
            if thumb_tip.y < landmarks[5].y - 0.04 and thumb_tip.y < landmarks[8].y and thumb_extended:
                return "THUMBS_UP"
            # Downwards thumb: thumb tip is significantly lower (higher y) than index MCP / wrist
            elif thumb_tip.y > landmarks[5].y + 0.04 and thumb_tip.y > landmarks[8].y and thumb_extended:
                return "THUMBS_DOWN"
            elif num_ext == 0:
                return "FIST"

        return "NONE"

    def _predict_cnn(self, rgb_image, landmarks):
        """Run custom NumPy CNN on the cropped hand region."""
        h, w, _ = rgb_image.shape
        xs = [lm.x * w for lm in landmarks]
        ys = [lm.y * h for lm in landmarks]
        pad = max(10, int(30 * w / 640))
        x1 = max(0, int(min(xs)) - pad)
        y1 = max(0, int(min(ys)) - pad)
        x2 = min(w, int(max(xs)) + pad)
        y2 = min(h, int(max(ys)) + pad)
        if x2 <= x1 or y2 <= y1:
            return "NONE", 0.0

        crop = rgb_image[y1:y2, x1:x2]
        sz = self.cnn_img_size
        resized = cv2.resize(crop, (sz, sz), interpolation=cv2.INTER_AREA)
        x = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        p = self.cnn_params
        # Conv1 + ReLU + MaxPool2x2
        x_pad = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
        col1 = np.lib.stride_tricks.sliding_window_view(x_pad, (3, 3), axis=(2, 3)).transpose(0, 2, 3, 1, 4, 5).reshape(sz * sz, 27)
        a1 = np.maximum(0, (col1 @ p["W1"].T + p["b1"]).reshape(1, sz, sz, 8).transpose(0, 3, 1, 2))
        p1 = a1.reshape(1, 8, sz // 2, 2, sz // 2, 2).max(axis=(3, 5))

        # Conv2 + ReLU + MaxPool2x2
        s2 = sz // 2
        p1_pad = np.pad(p1, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
        col2 = np.lib.stride_tricks.sliding_window_view(p1_pad, (3, 3), axis=(2, 3)).transpose(0, 2, 3, 1, 4, 5).reshape(s2 * s2, 72)
        a2 = np.maximum(0, (col2 @ p["W2"].T + p["b2"]).reshape(1, s2, s2, 16).transpose(0, 3, 1, 2))
        p2 = a2.reshape(1, 16, s2 // 2, 2, s2 // 2, 2).max(axis=(3, 5))

        # Dense1 + ReLU + Dense2
        a3 = np.maximum(0, p2.reshape(1, -1) @ p["W3"] + p["b3"])
        logits = a3 @ p["W4"] + p["b4"]
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        idx = int(probs.argmax(axis=1)[0])
        conf = float(probs[0, idx])
        label = self.cnn_classes[idx]

        label_map = {
            "open_palm": "OPEN_PALM",
            "closed_fist": "FIST",
            "thumbs_up": "THUMBS_UP",
            "thumbs_down": "THUMBS_DOWN",
            "point_left": "POINT_LEFT",
            "point_right": "POINT_RIGHT",
            "point_up": "POINT_UP",
            "point_down": "POINT_DOWN",
            "point_front": "POINT_FRONT",
            "point_back": "POINT_BACK",
        }
        return label_map.get(label, label.upper()), conf

    def process(self, rgb_image, full_rgb=None):
        """Processes RGB image and returns (landmarks, gesture_name, score)."""
        rgb_cont = np.ascontiguousarray(rgb_image)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_cont)
        cnn_src = np.ascontiguousarray(full_rgb) if full_rgb is not None else rgb_cont

        if self.recognizer is not None:
            res = self.recognizer.recognize(mp_image)
            landmarks = res.hand_landmarks[0] if res.hand_landmarks else None
            gesture_name = "NONE"
            score = 0.0

            if res.gestures and res.gestures[0]:
                top_g = res.gestures[0][0]
                category = top_g.category_name
                score = top_g.score
                if category == "Open_Palm":
                    gesture_name = "OPEN_PALM"
                elif category == "Closed_Fist":
                    gesture_name = "FIST"
                elif category == "Thumb_Up":
                    gesture_name = "THUMBS_UP"
                elif category == "Thumb_Down":
                    gesture_name = "THUMBS_DOWN"
                elif category not in ("None", "Unrecognized"):
                    gesture_name = category.upper()

            # Prefer self-trained CNN if loaded and landmarks are present
            if self.cnn_params is not None and landmarks is not None:
                cnn_name, cnn_score = self._predict_cnn(cnn_src, landmarks)
                if cnn_name != "WHATAREYOUDOING" and cnn_score >= 0.55:
                    return landmarks, cnn_name, cnn_score

            # If gesture recognizer is unsure (e.g. None or low score), try heuristic on landmarks
            if gesture_name in ("NONE", "None") and landmarks is not None:
                h_name = self._heuristic_gesture(landmarks)
                if h_name != "NONE":
                    gesture_name = h_name
                    score = 0.85

            return landmarks, gesture_name, score

        elif self.detector is not None:
            res = self.detector.detect(mp_image)
            if res.hand_landmarks:
                landmarks = res.hand_landmarks[0]
                gesture_name = self._heuristic_gesture(landmarks)
                return landmarks, gesture_name, 0.85
            return None, "NONE", 0.0

        return None, "NONE", 0.0

    def draw_landmarks(self, frame, landmarks):
        draw_custom_landmarks(frame, landmarks)

    def close(self):
        """Close MediaPipe detectors safely without blocking process exit on telemetry timeouts."""
        import threading
        def _do_close():
            try:
                if self.recognizer and hasattr(self.recognizer, "close"):
                    self.recognizer.close()
            except Exception:
                pass
            try:
                if self.detector and hasattr(self.detector, "close"):
                    self.detector.close()
            except Exception:
                pass

        t = threading.Thread(target=_do_close, daemon=True)
        t.start()
        t.join(timeout=0.3)


def draw_thought_bubble(
    surface: pygame.Surface,
    font: pygame.font.Font,
    text: str,
    anchor_x: float,
    anchor_y: float,
    cam_x: int,
    cam_w: int,
    bg_color: tuple = (255, 255, 255, 235),
    border_color: tuple = (148, 163, 184, 255),
    tail_dir: int = -1,
    max_chars: int = 28,
    y_offset: int = 85,
):
    """Draw a circular/oval thought bubble with trailing dots above a companion."""
    if not text:
        return
    words = text.split()
    lines, curr_line, curr_len = [], [], 0
    for w in words:
        if curr_len + len(w) + 1 <= max_chars:
            curr_line.append(w)
            curr_len += len(w) + 1
        else:
            if curr_line:
                lines.append(" ".join(curr_line))
            curr_line = [w]
            curr_len = len(w)
    if curr_line:
        lines.append(" ".join(curr_line))
    lines = lines[:2]

    rendered = [font.render(ln, True, (15, 23, 42)) for ln in lines]
    line_h = 16
    bubble_w = max(130, max(s.get_width() for s in rendered) + 42)
    bubble_h = len(rendered) * line_h + 26

    bubble_cx = max(cam_x + bubble_w // 2 + 10, min(cam_x + cam_w - bubble_w // 2 - 10, int(anchor_x)))
    bubble_y = int(anchor_y - y_offset - bubble_h)
    bubble_x = bubble_cx - bubble_w // 2

    bubble_surf = pygame.Surface((bubble_w, bubble_h), pygame.SRCALPHA)
    pygame.draw.ellipse(bubble_surf, bg_color, (0, 0, bubble_w, bubble_h))
    pygame.draw.ellipse(bubble_surf, border_color, (0, 0, bubble_w, bubble_h), width=2)
    surface.blit(bubble_surf, (bubble_x, bubble_y))

    c1 = (bubble_cx + 6 * tail_dir, bubble_y + bubble_h + 4)
    c2 = (bubble_cx + 12 * tail_dir, bubble_y + bubble_h + 10)
    pygame.draw.circle(surface, bg_color, c1, 5)
    pygame.draw.circle(surface, border_color, c1, 5, width=1)
    pygame.draw.circle(surface, bg_color, c2, 3)
    pygame.draw.circle(surface, border_color, c2, 3, width=1)

    total_h = len(rendered) * line_h
    for i, r_line in enumerate(rendered):
        tx = bubble_x + (bubble_w - r_line.get_width()) // 2
        ty = bubble_y + (bubble_h - total_h) // 2 + i * line_h
        surface.blit(r_line, (tx, ty))


def init_camera(preferred_idx=0, width=640, height=480):
    """Attempt to open camera capped at 640x480 max for performance, prioritizing MSMF on Windows."""
    backends = [cv2.CAP_MSMF, cv2.CAP_ANY, cv2.CAP_DSHOW] if sys.platform == "win32" else [cv2.CAP_ANY]
    indices_to_try = [preferred_idx] + [i for i in range(4) if i != preferred_idx]

    for idx in indices_to_try:
        for backend in backends:
            try:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                    cap.set(cv2.CAP_PROP_FPS, 30)

                    for _ in range(5):
                        ok, frame = cap.read()
                        if ok and frame is not None and isinstance(frame, np.ndarray) and frame.size > 0 and frame.ndim == 3:
                            backend_name = "MSMF" if backend == cv2.CAP_MSMF else ("DSHOW" if backend == cv2.CAP_DSHOW else "ANY")
                            print(f"Successfully opened camera on index {idx} ({backend_name}) at {width}x{height} (Target: 30 FPS)")
                            return cap
                        time.sleep(0.04)
                    cap.release()
            except Exception:
                pass
    return None


def draw_autonomous_bottom_bar(
    screen: pygame.Surface,
    font: pygame.font.Font,
    active_anim: str,
    emotion_overlay: str,
    observed_emotion: str,
    width: int,
    height: int,
):
    """
    Renders the 60px bottom black control panel.
    MANUAL ACTION BUTTONS (1-7) ARE FULLY REMOVED.
    Displays Autonomous status, observed expression, and reward/summoning controls.
    """
    bar_h = 60
    bar_y = height - bar_h
    bar_rect = pygame.Rect(0, bar_y, width, bar_h)

    # Dark background & top separator
    pygame.draw.rect(screen, (8, 10, 15), bar_rect)
    pygame.draw.line(screen, (45, 55, 72), (0, bar_y), (width, bar_y), 2)

    # Autonomous Mode Indicator
    auto_tag = font.render("● AUTONOMOUS MODE ACTIVE", True, (34, 197, 94))
    desc_tag = font.render(f"Observing Face: {observed_emotion.upper()}  |  Active Behavior: {active_anim.upper()}", True, (203, 213, 225))
    screen.blit(auto_tag, (270, bar_y + 12))
    screen.blit(desc_tag, (270, bar_y + 32))

    # Vertical Separator
    sep_x = 650
    pygame.draw.line(screen, (51, 65, 85), (sep_x, bar_y + 8), (sep_x, bar_y + bar_h - 8), 1)

    # Gestures / Feedback Info
    g1 = font.render("✋ Palm: Summon | ✊ Fist: Dismiss", True, (148, 163, 184))
    rew_col = (34, 197, 94) if emotion_overlay == "HAPPY" else (147, 197, 253)
    pun_col = (239, 68, 68) if emotion_overlay == "HURT" else (248, 113, 113)

    g2 = font.render("👍 Thumbs Up [Space]: Reward (+1)", True, rew_col)
    g3 = font.render("👎 Thumbs Down [Bksp]: Punish (-1)", True, pun_col)

    screen.blit(g1, (sep_x + 18, bar_y + 10))
    screen.blit(g2, (sep_x + 18, bar_y + 26))
    screen.blit(g3, (sep_x + 18, bar_y + 42))


def main():
    # Initialize Pygame Display
    pygame.init()
    pygame.font.init()
    screen_w = config.SCREEN_WIDTH
    screen_h = config.SCREEN_HEIGHT
    fps_limit = config.FPS_LIMIT

    screen = pygame.display.set_mode((screen_w, screen_h))
    pygame.display.set_caption("AURA - Autonomous Companion Pet (Contextual Bandit & Face Perception)")
    clock = pygame.time.Clock()

    # Layout Rectangles
    cam_x, cam_y, cam_w, cam_h = config.CAMERA_BOX
    camera_rect = pygame.Rect(cam_x, cam_y, cam_w, cam_h)

    # Sidebars:
    # Left Sidebar (250px): Chat Box
    # Right Sidebar (250px): Autonomous Brain Box
    chat_box = ChatBox(screen_height=screen_h, screen_width=screen_w, x_offset=0)
    speech_ai = CatSpeechAI(use_llm_if_available=True, max_words=10)
    chat_box.attach_speech_ai(speech_ai)
    brain_box = BrainBox(screen_height=screen_h, screen_width=screen_w, x_offset=screen_w - 250)

    # Font setup
    hud_font = pygame.font.SysFont("consolas", 12, bold=True)
    bottom_font = pygame.font.SysFont("consolas", 11, bold=True)

    # Pet Animator instance: Cat (autonomous bandit)
    pet = PetAnimator(target_size=(180, 180))
    witch = None
    witch_bandit = None
    witch_mind = None
    witch_action_label = "idle"
    witch_x, witch_y, witch_vx, witch_vy = 0.0, 0.0, 0.0, 0.0
    witch_jumping, witch_jump_vy, witch_jump_offset = False, 0.0, 0.0

    # Initialize Autonomous Contextual Bandit (Cat)
    bandit = ContextualBandit(
        actions=["idle", "walk", "run", "jump_fall", "slide"],
        contexts=["happy", "sad", "surprised", "fearful", "neutral"],
        epsilon=0.15,
    )

    # Initialize Face Expression Recognizer with MediaPipe blendshapes
    face_recognizer = FaceExpressionRecognizer()

    # Autonomous decision intervals
    DECISION_INTERVAL = 3.2  # Cat re-evaluates facial expression and chooses next action every 3.2s
    decision_timer = 1.0     # first decision fires shortly after spawn
    observed_emotion = "neutral"
    emotion_confidence = 0.0

    current_animation = "idle"
    previous_animation = "idle"
    pet.set_animation(current_animation, restart=True)

    # Emotion overlay state (shows once on reward/punish, then returns to current animation)
    emotion_overlay = "NONE"   # "NONE", "HAPPY", "HURT"
    overlay_timer = 0.0
    overlay_duration = 1.6     # duration for reward/punish reaction

    # Pet spawn & lifecycle state: Start hidden until palm gesture is shown
    cat_status = "HIDDEN"
    pet_spawned = False
    pet_x = float(cam_x + cam_w // 2)
    pet_y = float(cam_y + int(cam_h * 0.72))
    patrol_direction = 1.0

    # Ground Y: resting vertical position of the cat (bottom 28% of camera rect)
    ground_y = float(cam_y + int(cam_h * 0.72))
    target_x = pet_x
    target_y = ground_y
    spawn_start_x = pet_x
    spawn_start_y = ground_y
    spawn_anim_progress = 0.0
    spawn_anim_duration = 0.8  # seconds for slide-in
    dead_hold_timer = 0.0
    dead_hold_duration = 1.2   # seconds to hold dead pose before fade/disappear
    cat_alpha = 0.0            # starts at 0 since cat is hidden at start

    # Gesture stability tracking & edge trigger
    last_raw_gesture = "NONE"
    gesture_streak = 0
    detected_gesture = "NONE"
    active_gesture_handled = False
    gesture_cooldown = 0.0

    # Camera capture
    cap = init_camera(config.CAMERA_INDEX, config.CAP_WIDTH, config.CAP_HEIGHT)
    use_synthetic = False
    if cap is None:
        print("Notice: No physical webcam detected. Operating in synthetic simulation mode.")
        use_synthetic = True

    model_task_path = Path(__file__).parent.parent / "models" / "hand_landmarker.task"
    gesture_task_path = Path(__file__).parent.parent / "models" / "gesture_recognizer.task"
    tracker = HandTracker(model_task_path, gesture_task_path)

    # Face landmark cache for rendering
    face_landmarks = None

    # FGSM / PGD Adversarial Attack & Temporal Defense modules
    pt_model_path = Path(__file__).parent.parent / "models" / "gesture_cnn.pt"
    atk_model_arg = str(pt_model_path) if pt_model_path.exists() else None
    fgsm_attack = FGSMAttack(epsilon=0.06, model_path=atk_model_arg)
    pgd_attack = PGDAttack(epsilon=0.06, steps=5, model_path=atk_model_arg)
    pgd_mode = False
    fgsm_hurt_cooldown = 0.0  # cooldown to avoid spamming hurt animation
    temporal_defense = TemporalSmoothingDefense(window_size=5)
    env_modes = ["NONE", "LOW_LIGHT", "BLUR", "GAUSSIAN_NOISE"]
    env_mode_idx = 0
    nat_modes = ["OFF", "GAUSSIAN_NOISE", "GAUSSIAN_BLUR", "LOW_BRIGHTNESS"]
    nat_idx = 0

    # Cat Mind LLM Module (Inner Monologue & Thoughts)
    cat_mind = CatMindLLM(persona="cat")
    thought_font = pygame.font.SysFont("consolas", 12, bold=True)
    from datetime import datetime as _dt_init
    session_start_str = _dt_init.now().strftime("%Y-%m-%d %H:%M:%S")
    incident_step = 0  # 0=off, 1=category, 2=sub_reason, 3=expected, 4=note
    incident_cat = ""
    incident_sub = ""
    incident_expected = ""
    incident_note = ""
    INCIDENT_MENU = {
        "1": ("Gesture Recognition", ["Misclassified", "Not Detected", "Delayed / Flickering"]),
        "2": ("Wrong Pet Action", ["Wrong Cat Action", "Wrong Witch Action", "Ignored Feedback"]),
        "3": ("Expression Detection", ["Wrong Emotion", "Stuck / Not Updating"]),
        "4": ("Spatial / Movement", ["Wrong Direction", "Didn't Stop at Edge"]),
    }

    print("=" * 65)
    print("AURA AUTONOMOUS PET RUNTIME INITIALIZED:")
    print("  The cat observes your face and decides actions autonomously.")
    print("  ✋ Open Palm:   Summon cat into scene")
    print("  ✊ Fist:        Dismiss cat (cat plays dead then disappears)")
    print("  👍 Thumbs Up:   Reward cat (+1) for current action in this emotion")
    print("  👎 Thumbs Down: Punish cat (-1) for current action in this emotion")
    print("  [Space/Bksp]:   Manual keyboard reward/punish backup")
    print("  [H] Toggle Sidebar | [T] Toggle Chat Box")
    print("  [F] Toggle Attack (FGSM/PGD) | [P] Switch FGSM/PGD | [D] Toggle Temporal Defense")
    print("  [+/-] Adjust Noise Level | Mouse: Drag Slider / Click Defense")
    print("  [R] Reset Bandit Policy | [E] Export Academic Robustness Report")
    print("=" * 65)

    running = True
    while running:
        dt = clock.tick(fps_limit) / 1000.0

        # Decrement cooldowns & timers
        if gesture_cooldown > 0.0:
            gesture_cooldown -= dt
            if gesture_cooldown < 0.0:
                gesture_cooldown = 0.0

        # Decrement emotion overlay timer: when expired or animation finishes once, restore state
        if overlay_timer > 0.0:
            overlay_timer -= dt
            if overlay_timer <= 0.0 or pet.is_finished:
                overlay_timer = 0.0
                emotion_overlay = "NONE"
                # Return to previous active autonomous animation
                if cat_status in ("ACTIVE", "SPAWNING"):
                    current_animation = previous_animation if previous_animation else "idle"
                    pet.set_animation(current_animation, restart=True)
                    pet.set_mood_tint((255, 255, 255))
                    if witch is not None:
                        witch.set_mood_tint((255, 255, 255))
                brain_box.log_event("Feedback complete -> resumed " + current_animation)

        # Handle Pygame Events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
                # Check FGSM slider mouse interaction
                if fgsm_attack.active and fgsm_attack.handle_mouse_event(event, cam_x, cam_y, cam_w):
                    continue
                # Check Brain Box defense toggle click
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    action = brain_box.handle_click(event.pos)
                    if action == "TOGGLE_DEFENSE":
                        def_state = temporal_defense.toggle()
                        status_str = "ENABLED" if def_state else "DISABLED"
                        brain_box.log_event(f"Temporal Defense {status_str} (5-frame)")
                        chat_box.add_message("System", f"🛡️ Temporal Defense {status_str}", "happy" if def_state else "neutral")
                        continue
                    elif action == "REPORT_ISSUE":
                        incident_step = 1
                        incident_cat = ""
                        incident_sub = ""
                        incident_expected = ""
                        incident_note = ""
                        continue
            elif event.type == pygame.KEYDOWN:
                if incident_step > 0:
                    if event.key == pygame.K_ESCAPE:
                        incident_step = 0
                        incident_expected = ""
                        incident_note = ""
                    elif incident_step == 1 and event.unicode in INCIDENT_MENU:
                        incident_cat = event.unicode
                        incident_step = 2
                    elif incident_step == 2 and event.unicode.isdigit():
                        subs = INCIDENT_MENU[incident_cat][1]
                        idx_s = int(event.unicode) - 1
                        if 0 <= idx_s < len(subs):
                            incident_sub = subs[idx_s]
                            incident_step = 3
                    elif incident_step == 3:
                        if event.key == pygame.K_RETURN:
                            incident_step = 4
                        elif event.key == pygame.K_BACKSPACE:
                            incident_expected = incident_expected[:-1]
                        elif event.unicode and event.unicode.isprintable() and len(incident_expected) < 40:
                            incident_expected += event.unicode
                    elif incident_step == 4:
                        if event.key == pygame.K_RETURN:
                            import json as _json
                            from datetime import datetime as _dt
                            mode_str = (
                                "Attack + Defense" if (fgsm_attack.active and temporal_defense.active)
                                else ("Attack Only" if fgsm_attack.active else "Normal")
                            )
                            cat_name = INCIDENT_MENU[incident_cat][0]
                            actual_val = (
                                detected_gesture if incident_cat == "1"
                                else (f"Cat:{current_animation}/Witch:{witch.current_animation if witch else 'N/A'}" if incident_cat == "2"
                                else (observed_emotion if incident_cat == "3"
                                else (witch.current_animation if witch else current_animation)))
                            )
                            entry = {
                                "timestamp": _dt.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "mode": mode_str,
                                "category": cat_name,
                                "sub_reason": incident_sub,
                                "expected": incident_expected.strip() or "(unspecified)",
                                "actual": actual_val,
                                "attack": fgsm_attack.attack_name if fgsm_attack.active else "None",
                                "epsilon": round(fgsm_attack.epsilon, 3) if fgsm_attack.active else 0.0,
                                "emotion": observed_emotion,
                                "gesture": detected_gesture,
                                "cat_action": current_animation,
                                "witch_action": witch.current_animation if witch is not None else "N/A",
                                "note": incident_note.strip() or "(no note)",
                            }
                            inc_path = Path(__file__).resolve().parent.parent / "data" / "incident_log.json"
                            inc_path.parent.mkdir(parents=True, exist_ok=True)
                            try:
                                existing = _json.loads(inc_path.read_text(encoding="utf-8")) if inc_path.exists() else []
                            except Exception:
                                existing = []
                            existing.append(entry)
                            inc_path.write_text(_json.dumps(existing, indent=2), encoding="utf-8")
                            brain_box.log_event(f"Issue: {cat_name[:12]} ({mode_str})")
                            chat_box.add_message("System", f"📝 Logged [{mode_str}] {cat_name}: exp={entry['expected']} vs got={actual_val}", "neutral")
                            incident_step = 0
                            incident_expected = ""
                            incident_note = ""
                        elif event.key == pygame.K_BACKSPACE:
                            incident_note = incident_note[:-1]
                        elif event.unicode and event.unicode.isprintable() and len(incident_note) < 80:
                            incident_note += event.unicode
                    continue
                # Chat Box priority if typing
                if chat_box.active or (event.key == pygame.K_t and not chat_box.active):
                    if chat_box.handle_keydown(
                        event=event,
                        visual_emotion=observed_emotion,
                        brain_box=brain_box,
                        primary_pet=None
                    ):
                        continue

                # Standard global key controls
                if event.key == pygame.K_q and (pygame.key.get_mods() & pygame.KMOD_CTRL):
                    running = False
                elif event.key == pygame.K_h:
                    brain_box.toggle_visibility()
                elif event.key == pygame.K_b:
                    incident_step = 1
                    incident_cat = ""
                    incident_sub = ""
                    incident_note = ""

                # Reward & Punish Controls (Keyboard backup for thumbs up / thumbs down)
                elif event.key == pygame.K_SPACE:
                    if cat_status == "ACTIVE" and emotion_overlay == "NONE":
                        # Reward current action for currently observed emotion
                        bandit.update_reward(1.0, context=observed_emotion, action=current_animation)
                        if witch is not None:
                            witch_bandit.update_reward(1.0, context=observed_emotion, action=witch_action_label)
                            witch.set_mood_tint((255, 235, 120))
                            if not witch_jumping:
                                witch_jumping = True
                                witch_jump_vy = -260.0
                                witch.set_animation("run-up", restart=True)
                        speech_ai.on_reward_received(1.0, observed_emotion, current_animation)
                        cat_mind.request_thought(
                            emotion=observed_emotion,
                            action=current_animation,
                            reward=1.0
                        )
                        if witch_mind is not None:
                            witch_mind.request_thought(
                                emotion=observed_emotion,
                                action=witch_action_label,
                                reward=1.0
                            )
                        previous_animation = current_animation
                        emotion_overlay = "HAPPY"
                        overlay_timer = overlay_duration
                        pet.set_animation("jump", restart=True)
                        pet.set_mood_tint((255, 235, 120))
                        brain_box.last_input = "Space: Reward (+1)"
                        brain_box.log_event(f"Reward (+1) for {current_animation} on {observed_emotion}")
                elif event.key == pygame.K_BACKSPACE:
                    if cat_status == "ACTIVE" and emotion_overlay == "NONE":
                        # Punish current action for currently observed emotion
                        bandit.update_reward(-1.0, context=observed_emotion, action=current_animation)
                        if witch is not None:
                            witch_bandit.update_reward(-1.0, context=observed_emotion, action=witch_action_label)
                            witch.set_mood_tint((255, 120, 120))
                        speech_ai.on_reward_received(-1.0, observed_emotion, current_animation)
                        cat_mind.request_thought(
                            emotion=observed_emotion,
                            action=current_animation,
                            reward=-1.0
                        )
                        if witch_mind is not None:
                            witch_mind.request_thought(
                                emotion=observed_emotion,
                                action=witch_action_label,
                                reward=-1.0
                            )
                        previous_animation = current_animation
                        emotion_overlay = "HURT"
                        overlay_timer = overlay_duration
                        pet.set_animation("hurt", restart=True)
                        pet.set_mood_tint((255, 120, 120))
                        brain_box.last_input = "Bksp: Punish (-1)"
                        brain_box.log_event(f"Punish (-1) for {current_animation} on {observed_emotion}")
                elif event.key == pygame.K_s:
                    # Toggle spawn manually
                    if cat_status == "HIDDEN":
                        cat_status = "SPAWNING"
                        pet_spawned = True
                        cat_alpha = 255.0
                        spawn_anim_progress = 0.0
                        spawn_start_x = float(cam_x + int(cam_w * 0.35))
                        spawn_start_y = float(cam_y + cam_h + 100)
                        target_x = spawn_start_x
                        target_y = ground_y
                        pet_x, pet_y = spawn_start_x, spawn_start_y
                        witch_x = float(cam_x + int(cam_w * 0.65))
                        witch_y = ground_y
                        witch_vx, witch_vy = 0.0, 0.0
                        witch_jumping = False
                        witch_jump_offset = 0.0
                        if witch is not None:
                            witch.set_animation("idle-down", restart=True)
                        current_animation = "jump"
                        pet.set_animation("jump", restart=True)
                        brain_box.log_event("Cat & Witch Spawned (Key S)")
                    else:
                        cat_status = "HIDDEN"
                        pet_spawned = False
                        brain_box.log_event("Cat Despawned (Key S)")

                # FGSM / PGD Adversarial Attack Controls
                elif event.key == pygame.K_f:
                    eps = fgsm_attack.epsilon
                    if pgd_mode:
                        if fgsm_attack.active:
                            fgsm_attack.toggle()
                        pgd_mode = False
                        fgsm_attack = FGSMAttack(epsilon=eps, model_path=atk_model_arg)
                        new_state = fgsm_attack.toggle()
                    else:
                        new_state = fgsm_attack.toggle()
                    state_str = "ENABLED" if new_state else "DISABLED"
                    brain_box.log_event(f"FGSM Attack {state_str} (ε={fgsm_attack.epsilon:.3f})")
                    chat_box.add_message("System", f"⚡ FGSM Attack {state_str}", "fearful" if new_state else "neutral")
                    if not new_state and cat_status == "ACTIVE":
                        pet.set_mood_tint((255, 255, 255))
                elif event.key == pygame.K_p:
                    eps = fgsm_attack.epsilon
                    if not pgd_mode:
                        if fgsm_attack.active:
                            fgsm_attack.toggle()
                        pgd_mode = True
                        fgsm_attack = pgd_attack
                        fgsm_attack.set_epsilon(eps)
                        new_state = fgsm_attack.toggle()
                    else:
                        new_state = fgsm_attack.toggle()
                    state_str = "ENABLED" if new_state else "DISABLED"
                    brain_box.log_event(f"PGD Attack {state_str} (ε={fgsm_attack.epsilon:.3f})")
                    chat_box.add_message("System", f"⚡ PGD Attack {state_str}", "fearful" if new_state else "neutral")
                    if not new_state and cat_status == "ACTIVE":
                        pet.set_mood_tint((255, 255, 255))
                elif event.key == pygame.K_d:
                    def_state = temporal_defense.toggle()
                    status_str = "ENABLED" if def_state else "DISABLED"
                    brain_box.log_event(f"Temporal Defense {status_str} (5-frame)")
                    chat_box.add_message("System", f"🛡️ Temporal Defense {status_str}", "happy" if def_state else "neutral")
                elif event.key == pygame.K_n:
                    env_mode_idx = (env_mode_idx + 1) % len(env_modes)
                    cur_env = env_modes[env_mode_idx]
                    brain_box.log_event(f"Env Perturbation: {cur_env}")
                    chat_box.add_message("System", f"🌫️ Real-World Condition: {cur_env}", "neutral")
                elif event.key == pygame.K_n:
                    nat_idx = (nat_idx + 1) % len(nat_modes)
                    n_mode = nat_modes[nat_idx]
                    brain_box.log_event(f"Natural Perturbation: {n_mode}")
                    chat_box.add_message("System", f"📷 Natural Perturbation: {n_mode}", "neutral")
                elif event.key == pygame.K_r:
                    bandit.reset_policy()
                    witch_bandit.reset_policy()
                    brain_box.log_event("Bandit Policies Reset (Cat & Witch)")
                    chat_box.add_message("System", "🔄 Learned preferences reset to baseline blank slate.", "neutral")
                elif event.key == pygame.K_e:
                    import json as _json
                    from datetime import datetime as _dt
                    live_stats = {
                        "session_start": session_start_str,
                        "timestamp": _dt.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "fps": round(clock.get_fps(), 1),
                        "attack_active": fgsm_attack.active,
                        "attack_name": fgsm_attack.attack_name if fgsm_attack.active else "None",
                        "epsilon": round(fgsm_attack.epsilon, 3),
                        "env_perturbation": env_modes[env_mode_idx],
                        "defense_active": temporal_defense.active,
                        "defense_stats": temporal_defense.get_comparison_stats(),
                        "cat_decisions": bandit.total_decisions,
                        "cat_rewards": bandit.total_rewards,
                        "witch_decisions": witch_bandit.total_decisions if witch is not None else 0,
                        "witch_rewards": witch_bandit.total_rewards if witch is not None else 0,
                        "speech_mode": cat_mind.speech_mode,
                    }
                    live_path = Path(__file__).resolve().parent.parent / "data" / "live_session_stats.json"
                    live_path.parent.mkdir(parents=True, exist_ok=True)
                    live_path.write_text(_json.dumps(live_stats, indent=2), encoding="utf-8")
                    brain_box.log_event("Exporting full report + graphs...")
                    chat_box.add_message("System", "📄 Generating full_evaluation_report.md + timestamped report & graphs...", "happy")

                    def _run_full_report():
                        import subprocess
                        script_path = Path(__file__).resolve().parent.parent / "scripts" / "generate_full_report.py"
                        try:
                            subprocess.run([sys.executable, str(script_path)], check=True)
                            brain_box.log_event("Full Report + Graphs Ready!")
                            chat_box.add_message("System", "📊 Full report & graphs saved to reports/full_evaluation_report.md", "happy")
                        except Exception as exc:
                            brain_box.log_event(f"Full report error: {exc}")

                    import threading
                    threading.Thread(target=_run_full_report, daemon=True).start()
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    if fgsm_attack.active:
                        fgsm_attack.adjust_epsilon(0.01)
                        brain_box.log_event(f"FGSM ε ↑ {fgsm_attack.epsilon:.3f}")
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    if fgsm_attack.active:
                        fgsm_attack.adjust_epsilon(-0.01)
                        brain_box.log_event(f"FGSM ε ↓ {fgsm_attack.epsilon:.3f}")

        if not running:
            break

        # 1. Fetch camera frame
        if not use_synthetic:
            ok, frame = cap.read()
            if not ok or frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
                frame = np.full((config.CAP_HEIGHT, config.CAP_WIDTH, 3), 40, dtype=np.uint8)
        else:
            frame = np.full((config.CAP_HEIGHT, config.CAP_WIDTH, 3), 40, dtype=np.uint8)
            for gx in range(0, config.CAP_WIDTH, 60):
                cv2.line(frame, (gx, 0), (gx, config.CAP_HEIGHT), (50, 50, 50), 1)
            for gy in range(0, config.CAP_HEIGHT, 60):
                cv2.line(frame, (0, gy), (config.CAP_WIDTH, gy), (50, 50, 50), 1)

        # Mirror camera feed (flip horizontally)
        frame = cv2.flip(frame, 1)

        # 2. Downscaled MediaPipe tracking & perception
        proc_w = config.PROCESS_WIDTH
        proc_h = config.PROCESS_HEIGHT
        small_frame = cv2.resize(frame, (proc_w, proc_h))
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Apply real-world environmental perturbation ([N] key)
        cur_env = env_modes[env_mode_idx]
        if cur_env == "LOW_LIGHT":
            rgb_small = np.clip(rgb_small.astype(np.float32) * 0.40, 0, 255).astype(np.uint8)
            frame = np.clip(frame.astype(np.float32) * 0.40, 0, 255).astype(np.uint8)
        elif cur_env == "BLUR":
            rgb_small = cv2.GaussianBlur(rgb_small, (9, 9), 0)
            frame = cv2.GaussianBlur(frame, (11, 11), 0)
        elif cur_env == "GAUSSIAN_NOISE":
            g_noise = np.random.normal(0, 22, rgb_small.shape).astype(np.float32)
            rgb_small = np.clip(rgb_small.astype(np.float32) + g_noise, 0, 255).astype(np.uint8)
            f_noise = np.random.normal(0, 22, frame.shape).astype(np.float32)
            frame = np.clip(frame.astype(np.float32) + f_noise, 0, 255).astype(np.uint8)

        # Apply FGSM adversarial noise to the processing frame (before gesture recognition)
        # 1. First, check perception on the clean frame when FGSM is active to establish ground truth
        clean_lm = None
        clean_gesture = "NONE"
        clean_score = 0.0

        if fgsm_attack.active:
            clean_lm, clean_gesture, clean_score = tracker.process(rgb_small)
            fgsm_attack.last_clean_gesture = clean_gesture
            fgsm_attack.last_clean_score = clean_score

            # Perturb frame with adversarial FGSM/PGD noise
            rgb_small = fgsm_attack.apply(rgb_small)
            if temporal_defense.active:
                rgb_small = temporal_defense.denoise_frame(rgb_small, method="median", ksize=3)
            # Also apply visible noise to display frame so user can see the perturbation
            frame = fgsm_attack.apply(frame)
            if temporal_defense.active:
                frame = temporal_defense.denoise_frame(frame, method="median", ksize=3)

        # Live Natural Perturbation ([N] key)
        cur_nat = nat_modes[nat_idx]
        if cur_nat == "GAUSSIAN_NOISE":
            noise_s = np.random.normal(0, 22, rgb_small.shape).astype(np.int16)
            rgb_small = np.clip(rgb_small.astype(np.int16) + noise_s, 0, 255).astype(np.uint8)
            noise_f = np.random.normal(0, 22, frame.shape).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise_f, 0, 255).astype(np.uint8)
        elif cur_nat == "GAUSSIAN_BLUR":
            rgb_small = cv2.GaussianBlur(rgb_small, (9, 9), 0)
            frame = cv2.GaussianBlur(frame, (9, 9), 0)
        elif cur_nat == "LOW_BRIGHTNESS":
            rgb_small = np.clip(rgb_small.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)
            frame = np.clip(frame.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)

        # A. Hand Gesture Tracking (crop CNN from full 640x480 RGB frame for training-matched detail)
        full_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        lm, raw_gesture, g_score = tracker.process(rgb_small, full_rgb=full_rgb)
        hand_side = "LEFT"

        if lm and config.SHOW_LANDMARKS:
            tracker.draw_landmarks(frame, lm)

        # Apply Temporal Smoothing Defense (averaging/voting over last 5 predictions)
        defended_gesture, def_score = temporal_defense.process(
            raw_gesture=raw_gesture,
            raw_score=g_score,
            base_fps=clock.get_fps()
        )

        # Effective gesture used by the pet: defended gesture if defense ON, else raw gesture
        active_gesture = defended_gesture if temporal_defense.active else raw_gesture

        # Evaluate FGSM attack effectiveness & record defense comparison
        defense_blocked_attack = False
        if fgsm_attack.active:
            fgsm_attack.last_attacked_gesture = raw_gesture
            fgsm_attack.last_attacked_score = g_score

            # Record comparative accuracy: clean ground truth vs raw attack vs defended
            temporal_defense.record_comparison(
                clean_gesture=clean_gesture,
                raw_attacked_gesture=raw_gesture,
                defended_gesture=defended_gesture
            )

            fgsm_hurt_cooldown = max(0.0, fgsm_hurt_cooldown - dt)
            hand_was_detected = (lm is not None) or (clean_lm is not None)

            # Attack evaluation on raw perception
            attack_won = fgsm_attack.evaluate_attack(
                gesture_before=clean_gesture,
                gesture_after=raw_gesture,
                hand_detected=hand_was_detected,
            )

            # Check if defense successfully blocked the attack
            if temporal_defense.active:
                # Defense succeeds if defended gesture restored the clean gesture or avoided confusion
                defense_blocked_attack = (
                    (clean_gesture != "NONE" and defended_gesture == clean_gesture)
                    or (not attack_won)
                )

            # Cat reacts with hurt animation ONLY if attack succeeded AND defense did NOT block it
            if attack_won and (not defense_blocked_attack) and cat_status == "ACTIVE" and emotion_overlay == "NONE" and fgsm_hurt_cooldown <= 0.0:
                fgsm_hurt_cooldown = 3.0  # 3s cooldown between hurt triggers
                previous_animation = current_animation
                emotion_overlay = "HURT"
                overlay_timer = overlay_duration
                pet.set_animation("hurt", restart=True)
                pet.set_mood_tint((255, 80, 80))
                if witch is not None:
                    witch.set_mood_tint((255, 80, 80))
                brain_box.log_event(f"FGSM flipped {clean_gesture} -> {raw_gesture}! Cat hurt!")
                chat_box.add_message("Pet", f"*hisses* Vision distorted! ({clean_gesture} broke)", "fearful")
                cat_mind.request_thought(emotion=observed_emotion, action=current_animation, under_attack=True)
            elif defense_blocked_attack and emotion_overlay == "HURT":
                # When defense succeeds, cancel hurt state and restore cat to normal behavior immediately
                emotion_overlay = "NONE"
                overlay_timer = 0.0
                current_animation = previous_animation if previous_animation else "idle"
                pet.set_animation(current_animation, restart=True)
                pet.set_mood_tint((255, 255, 255))
                brain_box.log_event(f"Defense blocked attack! Cat recovered.")
                chat_box.add_message("System", f"🛡️ Temporal Defense restored vision to {clean_gesture}!", "happy")
                cat_mind.request_thought(emotion=observed_emotion, action=current_animation, defense_active=True, defense_blocked=True)

        # B. Facial Expression Recognition with MediaPipe FaceLandmarker
        f_emotion, f_conf, blendshapes, face_lms = face_recognizer.process(rgb_small)
        if f_emotion != observed_emotion and cat_status == "ACTIVE":
            speech_ai.on_emotion_changed(new_emotion=f_emotion, old_emotion=observed_emotion)
        observed_emotion = f_emotion
        emotion_confidence = f_conf
        face_landmarks = face_lms

        # Draw visual facial perception box on camera feed
        if face_landmarks:
            face_recognizer.draw_face_box_and_emotion(frame, face_landmarks, observed_emotion, emotion_confidence)

        # Gesture temporal debouncing (using defended gesture if defense ON)
        if active_gesture == last_raw_gesture:
            gesture_streak += 1
        else:
            last_raw_gesture = active_gesture
            gesture_streak = 1

        if gesture_streak >= 2:
            detected_gesture = active_gesture

        # Latch release when hand is neutral/none
        if active_gesture == "NONE" and gesture_streak >= 3:
            active_gesture_handled = False

        # Spatial awareness for Witch: CNN pointing gestures -> 8-way walk/run; user face position -> idle direction
        if witch is not None and cat_status == "ACTIVE" and emotion_overlay == "NONE":
            # Determine direction FROM Witch TO User's face position (so Witch always looks at user)
            cand_dir = "down"
            if face_landmarks is not None:
                user_fx = cam_x + face_landmarks[1].x * cam_w
                user_fy = cam_y + face_landmarks[1].y * cam_h
                dx_u = user_fx - witch_x
                dy_u = user_fy - witch_y
                horiz = "right" if dx_u > 45 else ("left" if dx_u < -45 else "")
                vert = "up" if dy_u < -45 else ("down" if dy_u > 45 else "")
                if horiz == "right" and vert == "up":
                    cand_dir = "northeast"
                elif horiz == "left" and vert == "up":
                    cand_dir = "northwest"
                elif horiz == "right" and vert == "down":
                    cand_dir = "southeast"
                elif horiz == "left" and vert == "down":
                    cand_dir = "southwest"
                elif horiz:
                    cand_dir = horiz
                elif vert:
                    cand_dir = vert

            # Smoothly debounce face direction transitions (0.18s)
            if cand_dir == witch_face_candidate:
                witch_face_timer += dt
                if witch_face_timer >= 0.18:
                    witch_face_dir = cand_dir
            else:
                witch_face_candidate = cand_dir
                witch_face_timer = 0.0
            face_dir = witch_face_dir

            # Map CNN pointing gestures to witch movement (with walk -> run acceleration after 1.5s)
            point_dirs = {
                "POINT_LEFT": "left",
                "POINT_RIGHT": "right",
                "POINT_UP": "up",
                "POINT_DOWN": "down",
                "POINT_FRONT": "down",
                "POINT_BACK": "up",
            }

            if detected_gesture in point_dirs:
                if detected_gesture == last_point_gesture:
                    point_hold_time += dt
                else:
                    last_point_gesture = detected_gesture
                    point_hold_time = 0.0

                is_running = point_hold_time >= 1.5
                motion = "run" if is_running else "walk"
                speed = 260.0 if is_running else 180.0
                move_dir = point_dirs[detected_gesture]
                witch_vx, witch_vy = 0.0, 0.0

                if move_dir == "left":
                    witch_vx = -speed
                elif move_dir == "right":
                    witch_vx = speed
                elif move_dir == "down":
                    witch_vy = speed
                elif move_dir == "up":
                    witch_vy = -speed
                witch_action_label = f"{motion}-{move_dir}"
                witch.set_animation(witch_action_label)
                if witch_mind is not None:
                    witch_mind.request_thought(
                        emotion=observed_emotion,
                        action=f"{motion}_{move_dir}",
                        under_attack=fgsm_attack.active,
                        defense_active=temporal_defense.active,
                        defense_blocked=defense_blocked_attack
                    )
            elif detected_gesture in ("NONE", "OPEN_PALM", "FIST", "THUMBS_UP", "THUMBS_DOWN", "WHATAREYOUDOING"):
                last_point_gesture = "NONE"
                point_hold_time = 0.0
                # No pointing — stop moving, face the direction of user's face
                if witch_vx != 0.0 or witch_vy != 0.0:
                    witch_vx, witch_vy = 0.0, 0.0
                if not witch_jumping:
                    witch_action_label = "idle"
                    witch.set_animation(f"idle-{face_dir}")

            # Apply jump physics
            if witch_jumping:
                witch_jump_offset += witch_jump_vy * dt
                witch_jump_vy += 900.0 * dt
                if witch_jump_offset >= 0.0:
                    witch_jump_offset = 0.0
                    witch_jumping = False
                    witch_jump_vy = 0.0
                    witch.set_animation(f"idle-{face_dir}")

            # Apply spatial movement until hitting right-half screen bounds, then return to idle
            if witch_vx != 0.0 or witch_vy != 0.0:
                witch_x += witch_vx * dt
                witch_y += witch_vy * dt
                margin = 65
                witch_min_x = float(cam_x + cam_w // 2 + 50)
                witch_max_x = float(cam_x + cam_w - margin)
                hit_edge = False
                if witch_x <= witch_min_x:
                    witch_x = witch_min_x
                    hit_edge = True
                elif witch_x >= witch_max_x:
                    witch_x = witch_max_x
                    hit_edge = True
                if witch_y <= cam_y + margin:
                    witch_y = float(cam_y + margin)
                    hit_edge = True
                elif witch_y >= cam_y + cam_h - margin:
                    witch_y = float(cam_y + cam_h - margin)
                    hit_edge = True
                if hit_edge:
                    witch_vx, witch_vy = 0.0, 0.0
                    witch.set_animation(f"idle-{face_dir}")

        # ----------------------------------------------------
        # GESTURE ACTIONS & STATE MACHINE
        # 1. OPEN_PALM: Summon / Spawn cat
        # 2. FIST: Dismiss cat (play dead & disappear)
        # 3. THUMBS_UP: Reward (+1) -> updates contextual bandit & plays happy reaction
        # 4. THUMBS_DOWN: Punish (-1) -> updates contextual bandit & plays hurt reaction
        # ----------------------------------------------------
        if detected_gesture == "OPEN_PALM" and not active_gesture_handled:
            if cat_status in ("HIDDEN", "DISAPPEARING", "PLAYING_DEAD"):
                cat_status = "SPAWNING"
                pet_spawned = True
                cat_alpha = 255.0
                spawn_anim_progress = 0.0
                active_gesture_handled = True
                import random
                spawn_type = random.choice(["bottom", "left", "right"])
                if spawn_type == "bottom":
                    spawn_start_x = float(cam_x + cam_w // 2)
                    spawn_start_y = float(cam_y + cam_h + 90)
                    target_x = spawn_start_x
                    target_y = ground_y
                    current_animation = "jump"
                elif spawn_type == "left":
                    spawn_start_x = float(cam_x - 90)
                    spawn_start_y = ground_y
                    target_x = float(cam_x + 130)
                    target_y = ground_y
                    patrol_direction = 1.0
                    current_animation = "run"
                else:  # right
                    spawn_start_x = float(cam_x + cam_w + 90)
                    spawn_start_y = ground_y
                    target_x = float(cam_x + cam_w - 130)
                    target_y = ground_y
                    patrol_direction = -1.0
                    current_animation = "run"

                pet_x, pet_y = spawn_start_x, spawn_start_y
                witch_x = float(cam_x + int(cam_w * 0.65))
                witch_y = ground_y
                witch_vx, witch_vy = 0.0, 0.0
                witch_jumping = False
                witch_jump_offset = 0.0
                if witch is not None:
                    witch.set_animation("idle-down", restart=True)
                pet.set_animation(current_animation, restart=True)
                pet.set_mood_tint((255, 255, 255))
                if witch is not None:
                    witch.set_mood_tint((255, 255, 255))
                brain_box.last_input = "Palm: Summon Cat"
                brain_box.log_event(f"Palm: Summon ({spawn_type})")

        elif detected_gesture == "FIST" and not active_gesture_handled:
            if cat_status in ("ACTIVE", "SPAWNING"):
                cat_status = "PLAYING_DEAD"
                active_gesture_handled = True
                dead_hold_timer = 0.0
                current_animation = "dead"
                pet.set_animation("dead", restart=True)
                pet.set_mood_tint((255, 200, 200))
                brain_box.last_input = "Fist: Dismiss Cat"
                brain_box.log_event("Fist: Dismiss cat (Play Dead)")

        elif detected_gesture == "THUMBS_UP" and not active_gesture_handled:
            if cat_status == "ACTIVE" and emotion_overlay == "NONE":
                active_gesture_handled = True
                if hand_side == "LEFT" or witch is None:
                    # Reinforce Cat bandit (+ contagion spillover to Witch)
                    bandit.update_reward(1.0, context=observed_emotion, action=current_animation)
                    if witch is not None:
                        witch_bandit.update_reward(0.25, context=observed_emotion, action=witch_action_label)
                        witch.set_mood_tint((255, 245, 190))
                    speech_ai.on_reward_received(1.0, observed_emotion, current_animation)
                    cat_mind.request_thought(
                        emotion=observed_emotion,
                        action=current_animation,
                        reward=1.0
                    )
                    previous_animation = current_animation
                    emotion_overlay = "HAPPY"
                    overlay_timer = overlay_duration
                    pet.set_animation("jump", restart=True)
                    pet.set_mood_tint((255, 235, 120))
                    brain_box.last_input = "Thumb Up -> Cat (+1)"
                    brain_box.log_event(f"Cat Reward (+1): {current_animation} on {observed_emotion}")
                elif hand_side == "RIGHT" and witch is not None:
                    # Reinforce Witch bandit (+ contagion spillover to Cat)
                    witch_bandit.update_reward(1.0, context=observed_emotion, action=witch_action_label)
                    bandit.update_reward(0.25, context=observed_emotion, action=current_animation)
                    pet.set_mood_tint((255, 245, 190))
                    witch.set_mood_tint((255, 235, 120))
                    if not witch_jumping:
                        witch_jumping = True
                        witch_jump_vy = -260.0
                        witch.set_animation("run-up", restart=True)
                    if witch_mind is not None:
                        witch_mind.request_thought(
                            emotion=observed_emotion,
                            action=witch_action_label,
                            reward=1.0
                        )
                    overlay_timer = overlay_duration
                    brain_box.last_input = "Thumb Up -> Witch (+1)"
                    brain_box.log_event(f"Witch Reward (+1): {witch_action_label} on {observed_emotion}")

        elif detected_gesture == "THUMBS_DOWN" and not active_gesture_handled:
            if cat_status == "ACTIVE" and emotion_overlay == "NONE":
                active_gesture_handled = True
                if hand_side == "LEFT" or witch is None:
                    # Penalize Cat bandit (+ contagion spillover to Witch)
                    bandit.update_reward(-1.0, context=observed_emotion, action=current_animation)
                    if witch is not None:
                        witch_bandit.update_reward(-0.25, context=observed_emotion, action=witch_action_label)
                        witch.set_mood_tint((255, 190, 190))
                    speech_ai.on_reward_received(-1.0, observed_emotion, current_animation)
                    cat_mind.request_thought(
                        emotion=observed_emotion,
                        action=current_animation,
                        reward=-1.0
                    )
                    previous_animation = current_animation
                    emotion_overlay = "HURT"
                    overlay_timer = overlay_duration
                    pet.set_animation("hurt", restart=True)
                    pet.set_mood_tint((255, 120, 120))
                    brain_box.last_input = "Thumb Down -> Cat (-1)"
                    brain_box.log_event(f"Cat Punish (-1): {current_animation} on {observed_emotion}")
                elif hand_side == "RIGHT" and witch is not None:
                    # Penalize Witch bandit (+ contagion spillover to Cat)
                    witch_bandit.update_reward(-1.0, context=observed_emotion, action=witch_action_label)
                    bandit.update_reward(-0.25, context=observed_emotion, action=current_animation)
                    pet.set_mood_tint((255, 190, 190))
                    witch.set_mood_tint((255, 120, 120))
                    if witch_mind is not None:
                        witch_mind.request_thought(
                            emotion=observed_emotion,
                            action=witch_action_label,
                            reward=-1.0
                        )
                    overlay_timer = overlay_duration
                    brain_box.last_input = "Thumb Down -> Witch (-1)"
                    brain_box.log_event(f"Witch Punish (-1): {witch_action_label} on {observed_emotion}")

        elif detected_gesture == "WHATAREYOUDOING" and not active_gesture_handled:
            if cat_status == "ACTIVE" and emotion_overlay == "NONE":
                active_gesture_handled = True
                if hand_side == "LEFT" or witch is None:
                    previous_animation = current_animation
                    emotion_overlay = "CONFUSED"
                    overlay_timer = overlay_duration
                    pet.set_animation("itch", restart=True)
                    pet.set_mood_tint((200, 180, 255))
                    brain_box.last_input = "Confused -> Cat"
                    brain_box.log_event("Confused: Cat has no idea what is happening")
                elif hand_side == "RIGHT" and witch is not None:
                    witch.set_mood_tint((200, 180, 255))
                    if witch_mind is not None:
                        witch_mind.request_thought(emotion=observed_emotion, action="confused")
                    overlay_timer = overlay_duration
                    brain_box.last_input = "Confused -> Witch"
                    brain_box.log_event("Confused: Witch has no idea what is happening")

        # ----------------------------------------------------
        # AUTONOMOUS BANDIT DECISION CYCLE
        # When cat is ACTIVE and not showing temporary reward reaction,
        # it evaluates the observed facial expression periodically and picks action.
        # ----------------------------------------------------
        if cat_status == "ACTIVE" and emotion_overlay == "NONE":
            decision_timer -= dt
            if decision_timer <= 0.0:
                decision_timer = DECISION_INTERVAL
                # Choose autonomous action conditioned on user's face expression
                chosen_action, is_exploring = bandit.select_action(context=observed_emotion)
                speech_ai.on_bandit_decision(
                    emotion=observed_emotion,
                    action=chosen_action,
                    is_exploring=is_exploring
                )
                cat_mind.request_thought(
                    emotion=observed_emotion,
                    action=chosen_action,
                    is_exploring=is_exploring,
                    under_attack=fgsm_attack.active,
                    defense_active=temporal_defense.active,
                    defense_blocked=defense_blocked_attack
                )
                if witch_mind is not None:
                    witch_mind.request_thought(
                        emotion=observed_emotion,
                        action=witch_action_label,
                        is_exploring=is_exploring,
                        under_attack=fgsm_attack.active,
                        defense_active=temporal_defense.active,
                        defense_blocked=defense_blocked_attack
                    )
                if chosen_action != current_animation:
                    current_animation = chosen_action
                    previous_animation = chosen_action
                    pet.set_animation(current_animation, restart=True)
                    tag = "Explore" if is_exploring else "Exploit"
                    brain_box.log_event(f"Decided: {current_animation.upper()} ({tag})")

                # Witch autonomous Explore/Exploit (50% explore) when user is not pointing
                if witch is not None and detected_gesture not in ("POINT_LEFT", "POINT_RIGHT", "POINT_UP", "POINT_DOWN", "POINT_FRONT", "POINT_BACK"):
                    w_chosen, w_exploring = witch_bandit.select_action(context=observed_emotion)
                    witch_action_label = w_chosen
                    if w_chosen == "jump" and not witch_jumping:
                        witch_jumping = True
                        witch_jump_vy = -260.0
                        witch.set_animation("run-up", restart=True)
                    elif "-" in w_chosen:
                        w_mot, w_dir = w_chosen.split("-", 1)
                        w_spd = 140.0 if w_mot == "run" else 90.0
                        witch_vx = -w_spd if w_dir == "left" else (w_spd if w_dir == "right" else 0.0)
                        witch_vy = -w_spd if w_dir == "up" else (w_spd if w_dir == "down" else 0.0)
                        witch.set_animation(w_chosen)
                    else:
                        witch_vx, witch_vy = 0.0, 0.0
                        witch.set_animation(f"idle-{witch_face_dir}")

        # ----------------------------------------------------
        # Sprite Movement, Lifecycle & Physics
        # ----------------------------------------------------
        dx = 0.0
        render_y = ground_y

        if cat_status == "SPAWNING":
            spawn_anim_progress += dt / spawn_anim_duration
            if spawn_anim_progress >= 1.0:
                spawn_anim_progress = 1.0
                pet_x = target_x
                pet_y = target_y
                cat_status = "ACTIVE"
                # Select initial action for active cat
                chosen_action, is_exploring = bandit.select_action(context=observed_emotion)
                current_animation = chosen_action
                previous_animation = chosen_action
                pet.set_animation(current_animation, restart=True)
                brain_box.log_event("Cat is now ACTIVE & Autonomous")
            else:
                factor = np.sin(spawn_anim_progress * (np.pi / 2.0))
                pet_x = spawn_start_x + (target_x - spawn_start_x) * factor
                pet_y = spawn_start_y + (target_y - spawn_start_y) * factor
            render_y = pet_y

        elif cat_status == "ACTIVE":
            # Natural horizontal patrolling for Cat only when active without emotion overlay
            if current_animation in ("walk", "run", "slide") and emotion_overlay == "NONE":
                speed = 120.0 if current_animation == "run" else (90.0 if current_animation == "slide" else 65.0)
                dx = patrol_direction * speed * dt
                pet_x += dx

            # Bounds clamping for Cat (left half of camera viewport)
            min_x = cam_x + 90.0
            max_x = (cam_x + cam_w / 2.0 - 50.0) if witch is not None else (cam_x + cam_w - 90.0)
            if pet_x <= min_x:
                pet_x = min_x
                patrol_direction = 1.0
            elif pet_x >= max_x:
                pet_x = max_x
                patrol_direction = -1.0

            # Jump arc physics: for looping jump_fall or single-play happy jump
            if pet.current_animation == "jump_fall":
                jump_len = len(pet.animations.get("jump", []))
                fall_len = len(pet.animations.get("fall", []))
                idx = pet.current_frame_idx
                apex_height = 95.0
                if idx < jump_len:
                    prog = idx / max(1, jump_len)
                    up_fac = np.sin(prog * (np.pi / 2.0))
                    render_y = ground_y - (apex_height * up_fac)
                else:
                    fall_idx = idx - jump_len
                    fall_prog = fall_idx / max(1, fall_len)
                    down_fac = np.cos(fall_prog * (np.pi / 2.0))
                    render_y = ground_y - (apex_height * down_fac)
            elif emotion_overlay == "HAPPY" and pet.current_animation == "jump":
                jump_frames = pet.animations.get("jump", [])
                total_jf = max(1, len(jump_frames))
                progress = pet.current_frame_idx / total_jf
                hop_height = 80.0
                render_y = ground_y - (hop_height * np.sin(progress * np.pi))

        elif cat_status == "PLAYING_DEAD":
            if pet.is_finished:
                dead_hold_timer += dt
                if dead_hold_timer >= dead_hold_duration:
                    cat_status = "DISAPPEARING"
                    brain_box.log_event("Cat Disappearing...")

        elif cat_status == "DISAPPEARING":
            cat_alpha -= 280.0 * dt
            pet_y += 35.0 * dt
            render_y = pet_y
            if cat_alpha <= 0.0:
                cat_alpha = 0.0
                cat_status = "HIDDEN"
                pet_spawned = False
                brain_box.log_event("Cat Disappeared")

        # Update Pet Animator frames
        pet.facing_right = (patrol_direction > 0)
        pet.update(dt=dt, dx=dx)
        if witch is not None:
            witch.update(dt=dt, dx=witch_vx * dt)

        # Animation state flags
        PLAY_ONCE_ANIMS = {"dead"}
        is_looping = current_animation not in PLAY_ONCE_ANIMS and cat_status == "ACTIVE"
        is_holding = (current_animation in PLAY_ONCE_ANIMS and pet.is_finished) or cat_status == "PLAYING_DEAD"

        # Frame counter info
        curr_frames = pet.animations.get(pet.current_animation, [])
        total_frames = max(1, len(curr_frames))
        curr_idx = min(total_frames, pet.current_frame_idx + 1)

        # Prepare Contextual Bandit telemetry for Brain Box
        best_act_for_current, best_q_for_current = bandit.get_best_action_for_context(observed_emotion)
        cur_q = bandit.q_values.get(observed_emotion, {}).get(current_animation, 0.0)

        all_best = {}
        for ctx_name in bandit.contexts:
            b_act, b_q = bandit.get_best_action_for_context(ctx_name)
            all_best[ctx_name] = (b_act, b_q)

        bandit_telemetry = {
            "action": current_animation,
            "is_exploring": bandit.last_exploration,
            "q_val": cur_q,
            "best_action": best_act_for_current,
            "best_q": best_q_for_current,
            "total_decisions": bandit.total_decisions,
            "total_rewards": bandit.total_rewards,
            "all_best": all_best,
        }

        # Prepare Witch Bandit telemetry
        witch_bandit_telemetry = None
        if witch is not None:
            w_best_act, w_best_q = witch_bandit.get_best_action_for_context(observed_emotion)
            w_cur_q = witch_bandit.q_values.get(observed_emotion, {}).get(witch_action_label, 0.0)
            w_all_best = {}
            for ctx_name in witch_bandit.contexts:
                wb_act, wb_q = witch_bandit.get_best_action_for_context(ctx_name)
                w_all_best[ctx_name] = (wb_act, wb_q)
            witch_bandit_telemetry = {
                "action": witch_action_label,
                "is_exploring": witch_bandit.last_exploration,
                "q_val": w_cur_q,
                "best_action": w_best_act,
                "best_q": w_best_q,
                "total_decisions": witch_bandit.total_decisions,
                "total_rewards": witch_bandit.total_rewards,
                "all_best": w_all_best,
            }

        # ========================================================
        # RENDERING ORDER
        # ========================================================
        screen.fill((0, 0, 0))

        # Scale & Draw camera feed into center box
        resized_cam = cv2.resize(frame, (cam_w, cam_h), interpolation=cv2.INTER_LINEAR)
        cv2.cvtColor(resized_cam, cv2.COLOR_BGR2RGB, dst=resized_cam)
        cam_surface_scaled = pygame.image.frombuffer(resized_cam.data, (cam_w, cam_h), "RGB")
        screen.blit(cam_surface_scaled, (cam_x, cam_y))

        # Draw pet strictly clipped to camera rect
        screen.set_clip(camera_rect)
        if pet_spawned and cat_alpha > 5:
            if cat_alpha < 250:
                base_frame = pet.get_current_frame()
                faded_frame = base_frame.copy()
                faded_frame.set_alpha(int(cat_alpha))
                w, h = pet.target_size
                screen.blit(faded_frame, (int(pet_x - w / 2), int(render_y - h / 2)))
            else:
                pet.draw(
                    surface=screen,
                    x=pet_x,
                    y=render_y,
                    scale_factor=1.0,
                )
            if witch is not None:
                witch_render_y = witch_y + witch_jump_offset
                if cat_alpha < 250:
                    w_frame = witch.get_current_frame()
                    if w_frame is not None:
                        wf = w_frame.copy()
                        wf.set_alpha(int(cat_alpha))
                        ww, wh = witch.target_size
                        screen.blit(wf, (int(witch_x - ww / 2), int(witch_render_y - wh / 2)))
                else:
                    witch.draw(
                        surface=screen,
                        x=witch_x,
                        y=witch_render_y,
                        scale_factor=1.0,
                    )

            # Draw Cat & Witch Mind Thought Bubbles
            if cat_status in ("ACTIVE", "SPAWNING"):
                draw_thought_bubble(
                    screen, thought_font, cat_mind.get_typed_thought(),
                    pet_x, render_y, cam_x, cam_w,
                    bg_color=(255, 255, 255, 235), border_color=(148, 163, 184, 255),
                    tail_dir=-1, max_chars=28, y_offset=85,
                )
                if witch is not None and witch_mind is not None:
                    draw_thought_bubble(
                        screen, thought_font, witch_mind.get_typed_thought(),
                        witch_x, witch_y + witch_jump_offset, cam_x, cam_w,
                        bg_color=(245, 240, 255, 235), border_color=(167, 139, 250, 255),
                        tail_dir=1, max_chars=26, y_offset=95,
                    )

        screen.set_clip(None)

        # Subtle zone divider & labels for Cat (left) and Witch (right)
        if witch is not None:
            mid_x = cam_x + cam_w // 2
            div_surf = pygame.Surface((2, cam_h), pygame.SRCALPHA)
            div_surf.fill((0, 0, 0, 45))
            screen.blit(div_surf, (mid_x, cam_y))
            cat_lbl = hud_font.render("CAT (Bandit)" + (" [HAND]" if hand_side == "LEFT" else ""), True, (0, 0, 0))
            witch_lbl = hud_font.render("WITCH (Spatial)" + (" [HAND]" if hand_side == "RIGHT" else ""), True, (0, 0, 0))
            screen.blit(cat_lbl, (cam_x + 12, cam_y + cam_h - 22))
            screen.blit(witch_lbl, (mid_x + 12, cam_y + cam_h - 22))

        # HUD Information Overlay on Camera
        fps = clock.get_fps()
        fps_surf = hud_font.render(f"FPS: {fps:4.1f}", True, (0, 0, 0))
        screen.blit(fps_surf, (cam_x + 12, cam_y + 12))

        # Face emotion HUD
        face_hud = hud_font.render(f"Face: {observed_emotion.upper()} ({int(emotion_confidence*100)}%)", True, (0, 0, 0))
        screen.blit(face_hud, (cam_x + 12, cam_y + 28))

        gest_hud = hud_font.render(f"Gesture: {detected_gesture}", True, (0, 0, 0))
        screen.blit(gest_hud, (cam_x + 12, cam_y + 44))

        if witch is not None:
            status_surf = hud_font.render(f"Cat: {cat_status} ({current_animation.upper()}) | Witch: {witch.current_animation.upper()}", True, (0, 0, 0))
        else:
            status_surf = hud_font.render(f"Cat: {cat_status} | Action: {current_animation.upper()}", True, (0, 0, 0))
        screen.blit(status_surf, (cam_x + 12, cam_y + 60))

        if emotion_overlay != "NONE":
            o_surf = hud_font.render(f"Reaction: {emotion_overlay} ({overlay_timer:3.1f}s)", True, (0, 0, 0))
            screen.blit(o_surf, (cam_x + 12, cam_y + 76))
        if cur_env != "NONE":
            e_surf = hud_font.render(f"Env [N]: {cur_env}", True, (180, 0, 0))
            screen.blit(e_surf, (cam_x + 12, cam_y + 92))
        if nat_modes[nat_idx] != "OFF":
            n_surf = hud_font.render(f"Natural: {nat_modes[nat_idx]}", True, (0, 0, 0))
            screen.blit(n_surf, (cam_x + 12, cam_y + 92))

        if incident_step > 0:
            bar_rect = pygame.Rect(cam_x + 12, cam_y + cam_h - 62, cam_w - 24, 34)
            pygame.draw.rect(screen, (15, 23, 42), bar_rect, border_radius=6)
            pygame.draw.rect(screen, (248, 113, 113), bar_rect, width=2, border_radius=6)
            if incident_step == 1:
                prompt_txt = "What went wrong? [1]Gesture [2]Action [3]Expression [4]Spatial (Esc=Cancel)"
            elif incident_step == 2:
                subs = INCIDENT_MENU[incident_cat][1]
                opts = " ".join(f"[{i+1}]{s}" for i, s in enumerate(subs))
                prompt_txt = f"{INCIDENT_MENU[incident_cat][0]}: {opts} (Esc=Cancel)"
            elif incident_step == 3:
                exp_label = (
                    f"Expected gesture (got {detected_gesture})" if incident_cat == "1"
                    else (f"Expected action (got {current_animation})" if incident_cat == "2"
                    else (f"Expected emotion (got {observed_emotion})" if incident_cat == "3"
                    else "Expected movement/direction"))
                )
                prompt_txt = f"{exp_label} (Enter=Next): {incident_expected}_"
            else:
                prompt_txt = f"Note for {incident_sub} (Enter=Save): {incident_note}_"
            p_surf = hud_font.render(prompt_txt, True, (255, 255, 255))
            screen.blit(p_surf, (bar_rect.x + 10, bar_rect.y + 10))

        # FGSM Attack Overlay (red border, noise meter, confusion indicator, defense status)
        fgsm_attack.draw_attack_overlay(
            screen, camera_rect, hud_font, cam_x, cam_y,
            defense_active=temporal_defense.active,
            defense_blocked=defense_blocked_attack
        )

        # Draw Bottom Black Panel (60px) - Manual buttons removed
        draw_autonomous_bottom_bar(
            screen=screen,
            font=bottom_font,
            active_anim=current_animation,
            emotion_overlay=emotion_overlay,
            observed_emotion=observed_emotion,
            width=screen_w,
            height=screen_h
        )

        # Draw UI Sidebars
        # Left: Chat Box
        chat_box.update_and_draw(surface=screen)

        # Right: Autonomous Brain Box with Defense Control & Benchmarking
        brain_box.update_and_draw(
            surface=screen,
            current_animation=current_animation,
            frame_idx=curr_idx,
            total_frames=total_frames,
            emotion_overlay=emotion_overlay,
            overlay_timer=overlay_timer,
            is_looping=is_looping,
            is_holding=is_holding,
            detected_gesture=detected_gesture,
            cat_status=cat_status,
            observed_emotion=observed_emotion,
            emotion_confidence=emotion_confidence,
            bandit_info=bandit_telemetry,
            fgsm_active=fgsm_attack.active,
            defense_stats=temporal_defense.get_comparison_stats(),
            witch_bandit_info=witch_bandit_telemetry,
            speech_online=(cat_mind.is_online or (witch_mind is not None and witch_mind.is_online)),
        )

        pygame.display.flip()

    # Cleanup
    try:
        bandit.save_policy()
        if witch is not None:
            witch_bandit.save_policy()
    except Exception:
        pass
    try:
        speech_ai.stop()
    except Exception:
        pass
    try:
        tracker.close()
    except Exception:
        pass
    try:
        face_recognizer.close()
    except Exception:
        pass
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass
    try:
        pygame.quit()
    except Exception:
        pass
    print("AURA shutdown completed gracefully.")
    os._exit(0)


if __name__ == "__main__":
    main()