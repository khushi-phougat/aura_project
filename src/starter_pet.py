"""
AURA - Modular Skeletal Animated Pet System with MediaPipe and Mesa Integration.
Refactored to replace static pet sprites with:
1. Modular PetAnimator (procedurally generated limbs, cached rotation, dirty rects)
2. 2-Bone IK Solver (law of cosines, elbow clamping, perch action towards MediaPipe landmark 8)
3. Emotion & Action state machine with smooth 500ms transitions
4. Gesture mirroring (OPEN_PALM wave, FIST hide, PEACE happy/tilt, POINT gaze) with 2s cooldown
5. Mesa agent rendering & spatial mood contagion visualization (color lerp via BLEND_RGBA_MULT)
6. CPU-only performance profiling: FPS overlay + average render time per pet (RQ4)
"""
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pygame
import yaml

from pet_animator import PetAnimator
from mesa_pet_agent import AuraPetModel

# ---------- Load config ----------
config_path = Path(__file__).parent.parent / "configs" / "config.yaml"
try:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
except Exception as e:
    print(f"Error loading config at {config_path}: {e}")
    sys.exit(1)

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

# ---------- Gesture Recognizer with Cooldown ----------
class GestureRecognizer:
    """
    Recognizes OPEN_PALM, FIST, PEACE, POINT.
    Maintains a 2.0-second cooldown between gesture transitions to prevent jitter.
    """
    def __init__(self, cooldown_duration: float = 2.0):
        self.cooldown_duration = cooldown_duration
        self.last_gesture_time = 0.0
        self.current_gesture = "NONE"

    def classify(self, lm, current_time: float) -> str:
        if not lm or len(lm) < 21:
            return "NONE"

        # Check finger states: extended if tip.y < pip.y (y grows downward)
        index_open = lm[8].y < lm[6].y
        middle_open = lm[12].y < lm[10].y
        ring_open = lm[16].y < lm[14].y
        pinky_open = lm[20].y < lm[18].y

        # Detect raw gesture
        raw_gesture = "NONE"
        if not index_open and not middle_open and not ring_open and not pinky_open:
            raw_gesture = "FIST"
        elif index_open and middle_open and ring_open and pinky_open:
            raw_gesture = "OPEN_PALM"
        elif index_open and middle_open and not ring_open and not pinky_open:
            raw_gesture = "PEACE"
        elif index_open and not middle_open and not ring_open and not pinky_open:
            raw_gesture = "POINT"
        else:
            raw_gesture = "OPEN_PALM" # partial open default

        # Apply 2-second cooldown to avoid jitter
        if raw_gesture != self.current_gesture:
            if current_time - self.last_gesture_time >= self.cooldown_duration:
                self.current_gesture = raw_gesture
                self.last_gesture_time = current_time

        return self.current_gesture


def init_camera(preferred_idx, width=1280, height=720):
    """Attempt to open camera by index using DirectShow on Windows."""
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
                            print(f"Successfully opened camera on index {idx} (backend {backend})")
                            return cap
                        time.sleep(0.05)
                    cap.release()
            except Exception:
                pass
    return None

def main():
    width = cfg.get("width", 1280)
    height = cfg.get("height", 720)
    cap = init_camera(cfg.get("camera_index", 0), width, height)
    use_synthetic = False
    if cap is None:
        print("Notice: No physical webcam detected. Operating in synthetic desktop simulation mode.")
        use_synthetic = True

    model_task_path = Path(__file__).parent.parent / "models" / "hand_landmarker.task"
    tracker = HandTracker(model_task_path)
    gesture_recognizer = GestureRecognizer(cooldown_duration=2.0)

    # Multi-agent Mesa simulation model (1 agent)
    num_agents = cfg.get("num_agents", 1)
    mesa_model = AuraPetModel(num_agents=num_agents, width=width, height=height)

    # Primary pet position tracking
    smooth = cfg.get("smoothing", 0.35)
    primary_pet = mesa_model.agents_list[0]
    primary_pet.x = width // 2
    primary_pet.y = height * 0.7  # Start near ground level
    
    # Pet spawn & movement state
    pet_spawned = False
    patrol_direction = 1.0
    patrol_speed = 90.0
    wander_target_x = float(primary_pet.x)
    wander_target_y = float(primary_pet.y)
    wander_timer = 0.0

    # Pygame surface setup for modular pet rendering
    pygame.init()
    pet_render_surface = pygame.Surface((width, height), pygame.SRCALPHA)

    window_name = "AURA - Modular Animated Pet System"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("Running AURA! Press 'q' or close window to quit.")
    print("Show your OPEN PALM once to spawn the cat! Then it will stay and wander continuously.")
    print("Keyboard shortcuts: '1'->Happy, '2'->Sad, '3'->Neutral | 'p'->Perch, 'h'->Hide, 'a'->Approach | 's'->Spawn/Despawn")

    prev_time = time.time()
    debug_ik_active = False

    try:
        while True:
            t0 = time.time()
            dt = max(1e-4, min(0.1, t0 - prev_time))
            prev_time = t0

            if not use_synthetic:
                ok, frame = cap.read()
                if not ok or frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
                    time.sleep(0.01)
                    continue
            else:
                # Generate synthetic test camera frame
                frame = np.full((height, width, 3), 40, dtype=np.uint8)
                # Draw subtle background grid
                for gx in range(0, width, 80):
                    cv2.line(frame, (gx, 0), (gx, height), (50, 50, 50), 1)
                for gy in range(0, height, 80):
                    cv2.line(frame, (0, gy), (width, gy), (50, 50, 50), 1)

            # Perception at reduced process width
            proc_w = cfg.get("process_width", 640)
            small_h = max(1, int(frame.shape[0] * proc_w / frame.shape[1]))
            small = cv2.resize(frame, (proc_w, small_h))
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            lm = tracker.process(rgb)

            hand_pos = None
            hand_index8_pos = None
            detected_gesture = "NONE"

            if lm:
                if cfg.get("show_landmarks", True):
                    tracker.draw_landmarks(frame, lm)

                # Wrist is landmark 0
                wrist = lm[0]
                tx, ty = wrist.x * frame.shape[1], wrist.y * frame.shape[0]
                hand_pos = (tx, ty)

                # Index fingertip is landmark 8
                index8 = lm[8]
                hand_index8_pos = (index8.x * frame.shape[1], index8.y * frame.shape[0])

                # Gesture classification
                detected_gesture = gesture_recognizer.classify(lm, t0)

                # Spawn pet when palm is detected
                if detected_gesture == "OPEN_PALM":
                    if not pet_spawned:
                        pet_spawned = True
                        primary_pet.x = tx
                        primary_pet.y = ty
                        print("[AURA] Pet summoned by OPEN PALM!")
                    primary_pet.action = "approach"
                elif detected_gesture == "FIST":
                    primary_pet.action = "hide"
                elif detected_gesture == "PEACE":
                    primary_pet.emotion = "happy"
                elif detected_gesture == "POINT":
                    primary_pet.action = "follow"

                # If pet is spawned and hand is present, gently guide towards hand when approaching or following
                if pet_spawned and detected_gesture in ("OPEN_PALM", "POINT"):
                    dx_hand = tx - primary_pet.x
                    dy_hand = ty - primary_pet.y
                    primary_pet.x += dx_hand * 0.08
                    primary_pet.y += dy_hand * 0.08
                    if abs(dx_hand) > 1.0:
                        patrol_direction = 1.0 if dx_hand > 0 else -1.0

            # Step Mesa multi-agent model (behavior + mood)
            mesa_model.step()
            # Update spatial mood contagion
            mesa_model.update_mood_contagion(dt, distance_threshold=100.0, mood_threshold=0.4)

            # Continuous autonomous wandering when pet is spawned
            dx_pet = 0.0
            if pet_spawned:
                # If hand is not actively pulling the pet, do natural wandering
                if not lm or detected_gesture not in ("OPEN_PALM", "POINT"):
                    wander_timer += dt
                    if wander_timer > 3.0:
                        wander_timer = 0.0
                        # Pick new destination or change action
                        if np.random.rand() < 0.3:
                            patrol_direction *= -1.0

                    # Move based on active action
                    if primary_pet.action in ("approach", "follow"):
                        current_speed = patrol_speed * (1.4 if primary_pet.action == "approach" else 0.8)
                        dx_pet = patrol_direction * current_speed * dt
                        primary_pet.x += dx_pet
                    elif primary_pet.action == "hide":
                        # Slide a bit then stay
                        dx_pet = patrol_direction * patrol_speed * 0.5 * dt
                        primary_pet.x += dx_pet
                    else: # perch, idle
                        dx_pet = 0.0

                    # Keep pet within screen bounds & bounce
                    min_x, max_x = 70.0, width - 70.0
                    if primary_pet.x <= min_x:
                        primary_pet.x = min_x
                        patrol_direction = 1.0
                    elif primary_pet.x >= max_x:
                        primary_pet.x = max_x
                        patrol_direction = -1.0

            # Clear pet render overlay surface
            pet_render_surface.fill((0, 0, 0, 0))

            # Render all Mesa agents using PetAnimator
            dirty_rects = []
            pet_render_times = []

            for i, agent in enumerate(mesa_model.agents_list):
                # Only render primary pet if spawned (other swarm agents spawn as normal)
                if i == 0 and not pet_spawned:
                    continue

                agent.animator.facing_right = (patrol_direction > 0)
                agent.animator.update(
                    dt=dt,
                    emotion=agent.emotion,
                    action=agent.action,
                    dx=dx_pet if i == 0 else None,
                )

                # Draw pet: animator.draw(surface, x, y)
                bbox = agent.animator.draw(
                    surface=pet_render_surface,
                    x=agent.x,
                    y=agent.y,
                )
                dirty_rects.append(bbox)
                pet_render_times.append(agent.animator.avg_render_time_ms)

            # Composite Pygame RGBA surface onto OpenCV BGR frame (CPU-optimized)
            if hasattr(pygame.image, "tobytes"):
                rgba_bytes = pygame.image.tobytes(pet_render_surface, "RGBA")
            else:
                rgba_bytes = pygame.image.tostring(pet_render_surface, "RGBA")
            rgba_np = np.frombuffer(rgba_bytes, dtype=np.uint8).reshape((height, width, 4))
            alpha_mask = rgba_np[:, :, 3:4] / 255.0

            # Alpha blend onto OpenCV frame
            rgb_pet = rgba_np[:, :, :3]
            bgr_pet = cv2.cvtColor(rgb_pet, cv2.COLOR_RGB2BGR)
            frame[:] = (bgr_pet * alpha_mask + frame * (1.0 - alpha_mask)).astype(np.uint8)

            # Performance Evaluation Overlays
            fps = 1.0 / max(dt, 1e-6)
            avg_pet_ms = sum(pet_render_times) / max(1, len(pet_render_times)) if pet_render_times else 0.0

            cv2.putText(frame, f"FPS: {fps:5.1f}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
            status_text = "PET ACTIVE" if pet_spawned else "SHOW PALM TO SUMMON"
            status_color = (0, 255, 100) if pet_spawned else (0, 165, 255)
            cv2.putText(frame, f"Status: {status_text}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)
            cv2.putText(frame, f"Gesture: {detected_gesture}", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 100), 2)
            if pet_spawned:
                cv2.putText(frame, f"Action: {primary_pet.action} | Emotion: {primary_pet.emotion}", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 255, 100), 2)

            # Mood status badges for agents
            if pet_spawned:
                for idx, ag in enumerate(mesa_model.agents_list):
                    tint_color = (0, 165, 255) if ag.mood >= 0.4 else (255, 100, 50)
                    badge_text = f"Agent {idx}: mood={ag.mood:.2f}"
                    cv2.putText(frame, badge_text, (int(ag.x - 45), int(ag.y - 45)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, tint_color, 1)

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("1"):
                primary_pet.emotion = "happy"
                primary_pet.mood = 0.8
            elif key == ord("2"):
                primary_pet.emotion = "sad"
                primary_pet.mood = 0.2
            elif key == ord("3"):
                primary_pet.emotion = "neutral"
                primary_pet.mood = 0.5
            elif key == ord("p"):
                primary_pet.action = "perch"
            elif key == ord("h"):
                primary_pet.action = "hide"
            elif key == ord("a"):
                primary_pet.action = "approach"
            elif key == ord("s"):
                pet_spawned = not pet_spawned
                print(f"[AURA] Pet spawn toggled: {pet_spawned}")

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    finally:
        tracker.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        pygame.quit()

if __name__ == "__main__":
    main()