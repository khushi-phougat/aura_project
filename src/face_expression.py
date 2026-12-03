"""
Facial Expression Recognizer using MediaPipe FaceLandmarker with Blendshapes.
Detects facial expressions/emotions (happy, sad, surprised, fearful, neutral)
from webcam frames or returns neutral if no face is detected.
"""
import os
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


class FaceExpressionRecognizer:
    """
    Robust Face Expression Recognizer utilizing MediaPipe FaceLandmarker & Blendshapes.
    Blendshapes provide standardized muscular action units (e.g. smile, mouth frown, brow raise).
    """

    MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

    def __init__(self, model_path: Optional[str] = None):
        if model_path is None:
            self.model_path = Path(__file__).parent.parent / "models" / "face_landmarker.task"
        else:
            self.model_path = Path(model_path)

        self._ensure_model_exists()
        self.detector = None
        self._init_detector()

        # Smoothing & temporal consistency
        self.last_detected_emotion = "neutral"
        self.emotion_confidence = 0.0
        self.history = []

    def _ensure_model_exists(self):
        if not self.model_path.exists():
            print(f"Downloading face landmarker model to {self.model_path}...")
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                urllib.request.urlretrieve(self.MODEL_URL, str(self.model_path))
            except Exception as e:
                print(f"Warning: could not download face landmarker: {e}")

    def _init_detector(self):
        if not self.model_path.exists():
            print("FaceLandmarker model file missing.")
            return

        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        try:
            base_options = python.BaseOptions(model_asset_path=str(self.model_path))
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=True,
            )
            self.detector = vision.FaceLandmarker.create_from_options(options)
            print("FaceLandmarker with Blendshapes initialized successfully.")
        except Exception as e:
            print(f"Failed to initialize FaceLandmarker: {e}")
            self.detector = None

    def process(self, rgb_image: np.ndarray) -> Tuple[str, float, Dict[str, float], Optional[any]]:
        """
        Analyzes an RGB image for facial expressions.
        Returns:
            (emotion, confidence, blendshape_dict, landmarks)
            where emotion is one of: "happy", "sad", "surprised", "fearful", "neutral"
        """
        if self.detector is None:
            return "neutral", 0.0, {}, None

        rgb_cont = np.ascontiguousarray(rgb_image)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_cont)

        try:
            res = self.detector.detect(mp_image)
        except Exception as e:
            return "neutral", 0.0, {}, None

        if not res.face_landmarks or not res.face_blendshapes:
            return "neutral", 0.0, {}, None

        landmarks = res.face_landmarks[0]
        blendshapes_categories = res.face_blendshapes[0]
        bs: Dict[str, float] = {b.category_name: b.score for b in blendshapes_categories}

        # MediaPipe facial blendshapes:
        # Smile / Happiness
        smile_l = bs.get("mouthSmileLeft", 0.0)
        smile_r = bs.get("mouthSmileRight", 0.0)
        mouth_smile = (smile_l + smile_r) / 2.0
        cheek_squint = (bs.get("cheekSquintLeft", 0.0) + bs.get("cheekSquintRight", 0.0)) / 2.0
        happy_score = (mouth_smile * 0.7) + (cheek_squint * 0.3)

        # Sadness / Frown
        frown_l = bs.get("mouthFrownLeft", 0.0)
        frown_r = bs.get("mouthFrownRight", 0.0)
        mouth_frown = (frown_l + frown_r) / 2.0
        brow_inner_up = bs.get("browInnerUp", 0.0)
        mouth_press = (bs.get("mouthPressLeft", 0.0) + bs.get("mouthPressRight", 0.0)) / 2.0
        sad_score = min(1.0, (mouth_frown * 0.65) + (brow_inner_up * 0.35) + (mouth_press * 0.10))

        # Surprise / Open Mouth / Raised Brow
        jaw_open = bs.get("jawOpen", 0.0)
        brow_outer_up_l = bs.get("browOuterUpLeft", 0.0)
        brow_outer_up_r = bs.get("browOuterUpRight", 0.0)
        brow_outer_up = (brow_outer_up_l + brow_outer_up_r) / 2.0
        eye_wide = (bs.get("eyeWideLeft", 0.0) + bs.get("eyeWideRight", 0.0)) / 2.0
        surprise_score = (jaw_open * 0.5) + (brow_outer_up * 0.3) + (eye_wide * 0.2)

        # Fear / Concern / Angry (furrowed brows + wide/squinted eyes)
        brow_down_l = bs.get("browDownLeft", 0.0)
        brow_down_r = bs.get("browDownRight", 0.0)
        brow_down = (brow_down_l + brow_down_r) / 2.0
        nose_sneer = (bs.get("noseSneerLeft", 0.0) + bs.get("noseSneerRight", 0.0)) / 2.0
        fear_score = min(1.0, (brow_down * 0.60) + (brow_inner_up * 0.30) + (eye_wide * 0.25) + (nose_sneer * 0.25))

        # Classification decision logic with thresholds
        scores = {
            "happy": happy_score,
            "sad": sad_score,
            "surprised": surprise_score,
            "fearful": fear_score,
        }

        # Check for highest emotion above threshold
        best_emotion, best_score = max(scores.items(), key=lambda item: item[1])

        # Per-emotion thresholds (sad/fearful blendshapes have smaller natural magnitudes than smile)
        thresholds = {"happy": 0.28, "surprised": 0.28, "sad": 0.24, "fearful": 0.23}
        if best_score < thresholds.get(best_emotion, 0.28):
            detected_emotion = "neutral"
            conf = 1.0 - best_score
        else:
            detected_emotion = best_emotion
            conf = float(best_score)

        self.last_detected_emotion = detected_emotion
        self.emotion_confidence = conf

        return detected_emotion, conf, bs, landmarks

    def draw_face_box_and_emotion(
        self,
        frame: np.ndarray,
        landmarks: any,
        emotion: str,
        confidence: float,
    ):
        """Draws a subtle bounding box and emotion label over the user's face."""
        if landmarks is None or len(landmarks) == 0:
            return

        h, w = frame.shape[:2]
        xs = [int(lm.x * w) for lm in landmarks]
        ys = [int(lm.y * h) for lm in landmarks]

        min_x = max(0, min(xs) - 10)
        max_x = min(w, max(xs) + 10)
        min_y = max(0, min(ys) - 20)
        max_y = min(h, max(ys) + 10)

        color_map = {
            "happy": (40, 220, 100),       # Vibrant Green
            "sad": (240, 160, 60),         # Ocean Blue (in BGR)
            "surprised": (255, 220, 40),   # Yellow/Cyan
            "fearful": (50, 70, 240),      # Crimson Red
            "neutral": (180, 180, 180),    # Soft Slate
        }
        bgr = color_map.get(emotion, (180, 180, 180))

        # Draw rounded corner brackets
        corner_len = min(20, (max_x - min_x) // 4)
        # Top-left
        cv2.line(frame, (min_x, min_y), (min_x + corner_len, min_y), bgr, 2)
        cv2.line(frame, (min_x, min_y), (min_x, min_y + corner_len), bgr, 2)
        # Top-right
        cv2.line(frame, (max_x, min_y), (max_x - corner_len, min_y), bgr, 2)
        cv2.line(frame, (max_x, min_y), (max_x, min_y + corner_len), bgr, 2)
        # Bottom-left
        cv2.line(frame, (min_x, max_y), (min_x + corner_len, max_y), bgr, 2)
        cv2.line(frame, (min_x, max_y), (min_x, max_y - corner_len), bgr, 2)
        # Bottom-right
        cv2.line(frame, (max_x, max_y), (max_x - corner_len, max_y), bgr, 2)
        cv2.line(frame, (max_x, max_y), (max_x, max_y - corner_len), bgr, 2)

        # Label tag
        label = f"Face: {emotion.upper()} ({int(confidence * 100)}%)"
        cv2.putText(
            frame,
            label,
            (min_x, max(18, min_y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            bgr,
            1,
            cv2.LINE_AA,
        )

    def close(self):
        """Safely close MediaPipe detector without blocking on telemetry network calls."""
        def _do_close():
            try:
                if self.detector and hasattr(self.detector, "close"):
                    self.detector.close()
            except Exception:
                pass

        t = threading.Thread(target=_do_close, daemon=True)
        t.start()
        t.join(timeout=0.3)
