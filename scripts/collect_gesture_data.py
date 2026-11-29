"""
Automatic Gesture Data Collector
--------------------------------
Opens a live webcam feed, detects your hand with MediaPipe HandLandmarker,
draws a bounding box around it, auto-crops the hand region, and saves
~5 frames per second while you press and hold a gesture key.

Saved structure:
    data/gestures/<gesture_name>/0001.png, 0002.png, ...

Controls (hold key to record):
    A : open_palm
    S : closed_fist
    D : thumbs_up
    F : thumbs_down
    G : whatareyoudoing
    E : point_up
    R : point_down
    T : point_left
    Y : point_right
    U : point_front
    V : point_back
    Q / ESC : Quit
"""

import ctypes
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Configuration ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "gestures"

SAVE_FPS = 5.0
SAVE_INTERVAL = 1.0 / SAVE_FPS
BBOX_PADDING = 30  # pixels around hand landmarks
CROP_SIZE = (224, 224)  # saved image size (width, height)

# Map keyboard key (lowercase) -> gesture folder name
GESTURE_KEYS = {
    "a": "open_palm",
    "s": "closed_fist",
    "d": "thumbs_up",
    "f": "thumbs_down",
    "g": "whatareyoudoing",
    "e": "point_up",
    "r": "point_down",
    "t": "point_left",
    "y": "point_right",
    "u": "point_front",
    "v": "point_back"
}


def is_key_held_windows(char: str) -> bool:
    """Check if a key is currently held down on Windows."""
    vk_code = ord(char.upper())
    return (ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000) != 0


def get_next_index(class_dir: Path) -> int:
    """Return the next sequential 1-based index for PNG files in class_dir."""
    existing = sorted(class_dir.glob("*.png"))
    if not existing:
        return 1
    max_idx = 0
    for p in existing:
        if p.stem.isdigit():
            max_idx = max(max_idx, int(p.stem))
    return max_idx + 1


def count_existing_samples() -> dict[str, int]:
    """Count existing .png samples per gesture class."""
    counts = {}
    for gesture in GESTURE_KEYS.values():
        class_dir = OUTPUT_ROOT / gesture
        class_dir.mkdir(parents=True, exist_ok=True)
        counts[gesture] = len(list(class_dir.glob("*.png")))
    return counts


def get_hand_bbox(landmarks, frame_w: int, frame_h: int, pad: int = BBOX_PADDING):
    """Compute clamped (x1, y1, x2, y2) bounding box around hand landmarks."""
    xs = [lm.x * frame_w for lm in landmarks]
    ys = [lm.y * frame_h for lm in landmarks]
    x1 = max(0, int(min(xs)) - pad)
    y1 = max(0, int(min(ys)) - pad)
    x2 = min(frame_w, int(max(xs)) + pad)
    y2 = min(frame_h, int(max(ys)) + pad)
    return x1, y1, x2, y2


def main():
    if not MODEL_PATH.exists():
        print(f"Error: HandLandmarker model not found at {MODEL_PATH}")
        sys.exit(1)

    counts = count_existing_samples()
    next_indices = {
        gesture: get_next_index(OUTPUT_ROOT / gesture)
        for gesture in GESTURE_KEYS.values()
    }

    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        sys.exit(1)

    last_save_time = 0.0
    use_win_async = sys.platform == "win32"

    print("Webcam opened. Hold a gesture key (A/S/D/F/G/) to collect samples. Press Q or ESC to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)

            # Determine which gesture key (if any) is currently held
            active_gesture = None
            key_code = cv2.waitKey(1) & 0xFF
            if key_code in (ord("q"), ord("Q"), 27):  # Q or ESC
                break

            if use_win_async:
                for k, gesture in GESTURE_KEYS.items():
                    if is_key_held_windows(k):
                        active_gesture = gesture
                        break
            else:
                ch = chr(key_code).lower() if key_code != 255 else ""
                if ch in GESTURE_KEYS:
                    active_gesture = GESTURE_KEYS[ch]

            hand_crop = None
            if result.hand_landmarks:
                x1, y1, x2, y2 = get_hand_bbox(result.hand_landmarks[0], w, h)
                if x2 > x1 and y2 > y1:
                    hand_crop = frame[y1:y2, x1:x2]
                    box_color = (0, 0, 255) if active_gesture else (0, 255, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            # Save at ~5 FPS while holding a key and a hand is detected
            now = time.time()
            if active_gesture and hand_crop is not None and (now - last_save_time) >= SAVE_INTERVAL:
                resized = cv2.resize(hand_crop, CROP_SIZE, interpolation=cv2.INTER_AREA)
                idx = next_indices[active_gesture]
                out_path = OUTPUT_ROOT / active_gesture / f"{idx:04d}.png"
                cv2.imwrite(str(out_path), resized)
                next_indices[active_gesture] += 1
                counts[active_gesture] += 1
                last_save_time = now

            # Draw HUD
            status_text = (
                f"RECORDING: {active_gesture}"
                if active_gesture
                else "Hold key (A/S/D/F/G) to record | Q/ESC to quit"
            )
            status_color = (0, 0, 255) if active_gesture else (255, 255, 255)
            cv2.putText(frame, status_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

            y_offset = 60
            for k, gesture in GESTURE_KEYS.items():
                line = f"[{k.upper()}] {gesture}: {counts[gesture]}"
                color = (0, 255, 255) if gesture == active_gesture else (200, 200, 200)
                cv2.putText(frame, line, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
                y_offset += 24

            cv2.imshow("AURA Gesture Data Collector", frame)

    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        print("Collection finished. Sample counts:", counts)


if __name__ == "__main__":
    main()

