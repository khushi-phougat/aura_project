"""
AURA - Direct Animation Testing & Control System.

Features:
1. DIRECT ANIMATION CONTROLS (Keys 1-8):
   - [1] Idle: Loop idle animation forever
   - [2] Walk: Loop walk animation forever
   - [3] Run: Loop run animation forever
   - [4] Jump: Play jump animation ONCE, then hold last frame
   - [5] Fall: Play fall animation ONCE, then hold last frame
   - [6] Hurt: Loop hurt animation forever
   - [7] Slide: Loop slide animation forever
   - [8] Dead: Play dead animation ONCE, then hold last frame

2. REWARD / PUNISH OVERLAY:
   - [Space]: Reward (+1) -> Show HAPPY overlay for 2 seconds, then return to current animation
   - [Backspace]: Punish (-1) -> Show HURT overlay for 2 seconds, then return to current animation

3. NO BANDIT ACTIONS:
   - Completely removes approach/perch/follow/hide from the controls.

4. UI LAYOUT:
   - Bottom Bar (60px): Shows 8 animation keys + reward/punish keys
   - Right Sidebar (250px): Brain Box displaying Current Animation, Frame, Emotion Overlay, and Last Input
   - Left Sidebar (250px): Multimodal Chat Box
   - Center Viewport: Camera feed with clipped pet animations
"""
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
from brain_box import BrainBox
from chat_box import ChatBox
from pet_animator import PetAnimator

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
    def __init__(self, model_path):
        self.use_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        if self.use_solutions:
            self.mp_hands = mp.solutions.hands
            self.detector = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.5,
            )
            self.mp_draw = mp.solutions.drawing_utils
        else:
            model_file = Path(model_path)
            if not model_file.exists():
                print(f"Downloading hand landmarker model to {model_file}...")
                model_file.parent.mkdir(parents=True, exist_ok=True)
                url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
                urllib.request.urlretrieve(url, str(model_file))

            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            base_options = python.BaseOptions(model_asset_path=str(model_file))
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.5,
            )
            self.detector = vision.HandLandmarker.create_from_options(options)

    def process(self, rgb_image):
        if self.use_solutions:
            res = self.detector.process(rgb_image)
            if res.multi_hand_landmarks:
                return res.multi_hand_landmarks[0].landmark
            return None
        else:
            rgb_cont = np.ascontiguousarray(rgb_image)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_cont)
            res = self.detector.detect(mp_image)
            if res.hand_landmarks:
                return res.hand_landmarks[0]
            return None

    def draw_landmarks(self, frame, landmarks):
        if self.use_solutions:
            class DummyHand:
                def __init__(self, lm): self.landmark = lm
            self.mp_draw.draw_landmarks(frame, DummyHand(landmarks), self.mp_hands.HAND_CONNECTIONS)
        else:
            draw_custom_landmarks(frame, landmarks)

    def close(self):
        if hasattr(self.detector, "close"):
            self.detector.close()


def init_camera(preferred_idx=0, width=640, height=480):
    """Attempt to open camera capped at 640x480 max for performance."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    indices_to_try = [preferred_idx] + [i for i in range(4) if i != preferred_idx]

    for idx in indices_to_try:
        for backend in backends:
            try:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

                    for _ in range(5):
                        ok, frame = cap.read()
                        if ok and frame is not None and isinstance(frame, np.ndarray) and frame.size > 0 and frame.ndim == 3:
                            print(f"Successfully opened camera on index {idx} at {width}x{height}")
                            return cap
                        time.sleep(0.04)
                    cap.release()
            except Exception:
                pass
    return None


def draw_bottom_bar(screen: pygame.Surface, font: pygame.font.Font, active_anim: str, emotion_overlay: str, width: int, height: int):
    """
    Renders the 60px bottom black control panel showing:
    [1] Idle  [2] Walk  [3] Run  [4] Jump  [5] Fall  [6] Hurt  [7] Slide  [8] Dead/Crouch  |  [Space] Reward  [Backspace] Punish
    """
    bar_h = 60
    bar_y = height - bar_h
    bar_rect = pygame.Rect(0, bar_y, width, bar_h)

    # Dark background & top separator
    pygame.draw.rect(screen, (8, 10, 15), bar_rect)
    pygame.draw.line(screen, (45, 55, 72), (0, bar_y), (width, bar_y), 2)

    # Key buttons definitions: (key_num, label, anim_key)
    buttons = [
        ("1", "Idle", "idle"),
        ("2", "Walk", "walk"),
        ("3", "Run", "run"),
        ("4", "Jump+Fall", "jump_fall"),
        ("5", "Hurt", "hurt"),
        ("6", "Slide", "slide"),
        ("7", "Dead/Crouch", "dead"),
    ]

    # Draw key indicators
    start_x = 260
    spacing = 80
    btn_y = bar_y + 12

    for key_num, label, anim_key in buttons:
        is_active = (active_anim == anim_key and emotion_overlay == "NONE")
        txt_col = (34, 197, 94) if is_active else (203, 213, 225)
        k_surf = font.render(f"[{key_num}] {label}", True, txt_col)
        screen.blit(k_surf, (start_x, btn_y))
        start_x += spacing + (22 if key_num == "8" else 0)

    # Separator
    sep_x = start_x + 10
    pygame.draw.line(screen, (51, 65, 85), (sep_x, bar_y + 10), (sep_x, bar_y + bar_h - 10), 1)

    # Reward & Punish buttons
    rew_col = (34, 197, 94) if emotion_overlay == "HAPPY" else (147, 197, 253)
    pun_col = (239, 68, 68) if emotion_overlay == "HURT" else (248, 113, 113)

    rew_surf = font.render("[Space] Reward (+1)", True, rew_col)
    pun_surf = font.render("[Backspace] Punish (-1)", True, pun_col)

    screen.blit(rew_surf, (sep_x + 18, btn_y))
    screen.blit(pun_surf, (sep_x + 18, btn_y + 20))


def main():
    # Initialize Pygame Display
    pygame.init()
    pygame.font.init()
    screen_w = config.SCREEN_WIDTH
    screen_h = config.SCREEN_HEIGHT
    fps_limit = config.FPS_LIMIT

    screen = pygame.display.set_mode((screen_w, screen_h))
    pygame.display.set_caption("AURA - Direct Animation Testing & Control System")
    clock = pygame.time.Clock()

    # Layout Rectangles
    cam_x, cam_y, cam_w, cam_h = config.CAMERA_BOX
    camera_rect = pygame.Rect(cam_x, cam_y, cam_w, cam_h)

    # Sidebars:
    # Left Sidebar (250px): Chat Box
    # Right Sidebar (250px): Brain Box (Raw Animation State)
    chat_box = ChatBox(screen_height=screen_h, screen_width=screen_w, x_offset=0)
    brain_box = BrainBox(screen_height=screen_h, screen_width=screen_w, x_offset=screen_w - 250)

    # Font setup
    hud_font = pygame.font.SysFont("consolas", 12)
    bottom_font = pygame.font.SysFont("consolas", 11, bold=True)

    # Pet Animator instance (180px smoothscale)
    pet = PetAnimator(target_size=(180, 180))

    # Direct Animation State Management
    # Raw animations: "idle", "walk", "run", "jump", "fall", "hurt", "slide", "dead"
    # Loop animations: idle, walk, run, hurt, slide, jump_fall (looping arc)
    # Play-once-and-hold: dead only
    PLAY_ONCE_ANIMS = {"dead"}
    current_animation = "idle"
    pet.set_animation(current_animation, restart=True)

    # Emotion overlay state (shows for 2.0s on reward/punish, doesn't change current_animation)
    emotion_overlay = "NONE"   # "NONE", "HAPPY", "HURT"
    overlay_timer = 0.0
    overlay_duration = 2.0

    # Pet position state inside camera box
    pet_spawned = True
    pet_x = float(cam_x + cam_w // 2)
    pet_y = float(cam_y + int(cam_h * 0.72))
    patrol_direction = 1.0

    # Ground Y: the resting vertical position of the cat (bottom 28% of camera rect)
    ground_y = float(cam_y + int(cam_h * 0.72))

    # Camera capture
    cap = init_camera(config.CAMERA_INDEX, config.CAP_WIDTH, config.CAP_HEIGHT)
    use_synthetic = False
    if cap is None:
        print("Notice: No physical webcam detected. Operating in synthetic simulation mode.")
        use_synthetic = True

    model_task_path = Path(__file__).parent.parent / "models" / "hand_landmarker.task"
    tracker = HandTracker(model_task_path)

    print("=" * 60)
    print("AURA DIRECT ANIMATION TESTING CONTROLS:")
    print("  [1] Idle        (Loop forever)")
    print("  [2] Walk        (Loop forever)")
    print("  [3] Run         (Loop forever)")
    print("  [4] Jump+Fall   (Looping arc: up then down)")
    print("  [5] Hurt        (Loop pained expression forever)")
    print("  [6] Slide       (Loop sliding motion forever)")
    print("  [7] Dead/Crouch (Play once and hold playing dead)")
    print("  [Space]     Reward (+1): Happy overlay for 2 seconds")
    print("  [Backspace] Punish (-1): Hurt overlay for 2 seconds")
    print("  [H]         Toggle Right Sidebar")
    print("  [T]         Toggle Chat Box")
    print("=" * 60)

    running = True
    while running:
        dt = clock.tick(fps_limit) / 1000.0

        # Decrement emotion overlay timer
        if overlay_timer > 0.0:
            overlay_timer -= dt
            if overlay_timer <= 0.0:
                overlay_timer = 0.0
                emotion_overlay = "NONE"
                # Return to current animation
                pet.set_animation(current_animation, restart=False)
                pet.set_mood_tint((255, 255, 255))
                brain_box.log_event("Overlay expired -> returned to " + current_animation)

        # Handle Pygame Events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                # Chat Box priority if typing
                if chat_box.active or (event.key == pygame.K_t and not chat_box.active):
                    if chat_box.handle_keydown(
                        event=event,
                        visual_emotion="happy" if emotion_overlay == "HAPPY" else ("sad" if emotion_overlay == "HURT" else "neutral"),
                        brain_box=brain_box,
                        primary_pet=None
                    ):
                        continue

                # Standard global key controls
                if event.key == pygame.K_q and (pygame.key.get_mods() & pygame.KMOD_CTRL):
                    running = False
                elif event.key == pygame.K_h:
                    brain_box.toggle_visibility()
                # Direct Animation Selection (Keys 1-8)
                elif event.key == pygame.K_1:
                    current_animation = "idle"
                    pet.set_animation(current_animation, restart=True)
                    brain_box.last_input = "Key [1] Idle"
                    brain_box.log_event("Anim: IDLE (loop)")
                elif event.key == pygame.K_2:
                    current_animation = "walk"
                    pet.set_animation(current_animation, restart=True)
                    brain_box.last_input = "Key [2] Walk"
                    brain_box.log_event("Anim: WALK (loop)")
                elif event.key == pygame.K_3:
                    current_animation = "run"
                    pet.set_animation(current_animation, restart=True)
                    brain_box.last_input = "Key [3] Run"
                    brain_box.log_event("Anim: RUN (loop)")
                elif event.key == pygame.K_4:
                    current_animation = "jump_fall"
                    pet.set_animation(current_animation, restart=True)
                    brain_box.last_input = "Key [4] Jump+Fall"
                    brain_box.log_event("Anim: JUMP+FALL (looping arc)")
                elif event.key == pygame.K_5:
                    current_animation = "hurt"
                    pet.set_animation(current_animation, restart=True)
                    brain_box.last_input = "Key [5] Hurt"
                    brain_box.log_event("Anim: HURT (loop)")
                elif event.key == pygame.K_6:
                    current_animation = "slide"
                    pet.set_animation(current_animation, restart=True)
                    brain_box.last_input = "Key [6] Slide"
                    brain_box.log_event("Anim: SLIDE (loop)")
                elif event.key == pygame.K_7:
                    current_animation = "dead"
                    pet.set_animation(current_animation, restart=True)
                    brain_box.last_input = "Key [7] Dead/Crouch"
                    brain_box.log_event("Anim: DEAD (play once & hold)")


                # Reward & Punish Controls (Temporary 2.0s overlay, doesn't change current_animation)
                elif event.key == pygame.K_SPACE:
                    emotion_overlay = "HAPPY"
                    overlay_timer = overlay_duration
                    pet.set_animation("jump", restart=True)
                    pet.set_mood_tint((255, 235, 120))  # Warm Happy Yellow Tint
                    brain_box.last_input = "Space (+1)"
                    brain_box.log_event("Reward (+1): Happy Overlay 2s")
                elif event.key == pygame.K_BACKSPACE:
                    emotion_overlay = "HURT"
                    overlay_timer = overlay_duration
                    pet.set_animation("hurt", restart=True)
                    pet.set_mood_tint((255, 120, 120))  # Alert Hurt Red Tint
                    brain_box.last_input = "Backspace (-1)"
                    brain_box.log_event("Punish (-1): Hurt Overlay 2s")
                elif event.key == pygame.K_s:
                    pet_spawned = not pet_spawned
                    brain_box.log_event(f"Pet spawn: {pet_spawned}")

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

        # 2. Downscaled MediaPipe tracking
        proc_w = config.PROCESS_WIDTH
        proc_h = config.PROCESS_HEIGHT
        small_frame = cv2.resize(frame, (proc_w, proc_h))
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        lm = tracker.process(rgb_small)

        if lm and config.SHOW_LANDMARKS:
            tracker.draw_landmarks(frame, lm)

        # 3. Sprite Movement & Animation Update
        # If active animation is walk, run, or slide, allow natural horizontal movement
        dx = 0.0
        active_anim = pet.current_animation
        if current_animation in ("walk", "run", "slide") and emotion_overlay == "NONE":
            speed = 120.0 if current_animation == "run" else (90.0 if current_animation == "slide" else 65.0)
            dx = patrol_direction * speed * dt
            pet_x += dx

        # Clamp pet position to camera rect bounds with 90px margin
        min_x = cam_x + 90.0
        max_x = cam_x + cam_w - 90.0
        if pet_x <= min_x:
            pet_x = min_x
            patrol_direction = 1.0
        elif pet_x >= max_x:
            pet_x = max_x
            patrol_direction = -1.0

        # Update Pet Animator frames
        pet.facing_right = (patrol_direction > 0)
        pet.update(dt=dt, dx=dx)

        # Animation state flags
        # jump_fall is NOT in PLAY_ONCE_ANIMS — it loops continuously
        is_looping = current_animation not in PLAY_ONCE_ANIMS
        is_holding = (current_animation in PLAY_ONCE_ANIMS and pet.is_finished)

        # Frame counter info
        curr_frames = pet.animations.get(pet.current_animation, [])
        total_frames = max(1, len(curr_frames))
        curr_idx = min(total_frames, pet.current_frame_idx + 1)

        # Realistic Jump + Fall vertical physics arc:
        # In jump_fall: jump is first half (frames 0 to jump_len-1), fall is second half (frames jump_len to total-1)
        # Cat goes smoothly UP during jump, reaches apex right where jump ends, and comes smoothly DOWN during fall.
        render_y = ground_y
        if pet.current_animation == "jump_fall":
            jump_len = len(pet.animations.get("jump", []))
            fall_len = len(pet.animations.get("fall", []))
            total_jf = jump_len + fall_len
            idx = pet.current_frame_idx
            apex_height = 95.0  # max height jump in pixels

            if idx < jump_len:
                # Ascent phase (0.0 to 1.0)
                progress = idx / max(1, jump_len)
                # Sine easing for realistic upward momentum deceleration near apex
                up_factor = np.sin(progress * (np.pi / 2.0))
                render_y = ground_y - (apex_height * up_factor)
            else:
                # Descent phase: starts from where jump left (apex) and comes down
                fall_idx = idx - jump_len
                fall_progress = fall_idx / max(1, fall_len)
                # Cosine easing starting from apex (1.0 down to 0.0)
                down_factor = np.cos(fall_progress * (np.pi / 2.0))
                render_y = ground_y - (apex_height * down_factor)

        # ========================================================
        # 4. RENDERING ORDER (Cinematic Letterbox Architecture)
        # ========================================================
        # A. Screen black base
        screen.fill((0, 0, 0))

        # B. Scale & Draw camera feed into center box
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cam_surface_raw = pygame.surfarray.make_surface(np.rot90(frame_rgb))
        cam_surface_raw = pygame.transform.flip(cam_surface_raw, True, False)
        cam_surface_scaled = pygame.transform.smoothscale(cam_surface_raw, (cam_w, cam_h))
        screen.blit(cam_surface_scaled, (cam_x, cam_y))

        # C. Draw pets strictly clipped to camera rect
        screen.set_clip(camera_rect)
        if pet_spawned:
            pet.draw(
                surface=screen,
                x=pet_x,
                y=render_y,
                scale_factor=1.0,
            )
        screen.set_clip(None)

        # D. HUD Information Overlay
        fps = clock.get_fps()
        fps_surf = hud_font.render(f"FPS: {fps:4.1f}", True, (34, 197, 94))
        screen.blit(fps_surf, (cam_x + 12, cam_y + 12))

        status_surf = hud_font.render(f"Animation: {pet.current_animation.upper()} | Frame: {curr_idx}/{total_frames}", True, (226, 232, 240))
        screen.blit(status_surf, (cam_x + 12, cam_y + 28))

        if emotion_overlay != "NONE":
            overlay_color = (250, 204, 21) if emotion_overlay == "HAPPY" else (239, 68, 68)
            o_surf = hud_font.render(f"Overlay: {emotion_overlay} ({overlay_timer:3.1f}s)", True, overlay_color)
            screen.blit(o_surf, (cam_x + 12, cam_y + 44))

        # E. Draw Bottom Black Panel (60px) with Key Buttons
        draw_bottom_bar(
            screen=screen,
            font=bottom_font,
            active_anim=current_animation,
            emotion_overlay=emotion_overlay,
            width=screen_w,
            height=screen_h
        )

        # F. Draw UI Sidebars
        # Left Sidebar: Chat Box
        chat_box.update_and_draw(surface=screen)

        # Right Sidebar: Brain Box (Raw Animation State)
        brain_box.update_and_draw(
            surface=screen,
            current_animation=current_animation,
            frame_idx=curr_idx,
            total_frames=total_frames,
            emotion_overlay=emotion_overlay,
            overlay_timer=overlay_timer,
            is_looping=is_looping,
            is_holding=is_holding,
        )

        pygame.display.flip()

    # Cleanup
    tracker.close()
    if cap is not None:
        cap.release()
    pygame.quit()
    print("AURA shutdown completed gracefully.")


if __name__ == "__main__":
    main()