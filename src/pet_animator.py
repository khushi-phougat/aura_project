"""
Modular Pet Animator for AURA.
Features:
- Z-order limb/body/head/expressions rendering
- Rotation around joint pivots (shoulder/hip)
- 15-degree quantized pre-rotated sprite cache
- 2-bone IK reaching for perching
- Action and Emotion state machine with 500ms smooth transitions
- Blue mood contagion tint (BLEND_RGBA_MULT)
- Dirty bounding-box tracking and render profiling (avg render time per pet)
"""
import os
import math
import time
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Any

import pygame
import numpy as np

from asset_generator import ensure_pet_assets
from ik_solver import TwoBoneIK, DEBUG_IK

class PetAnimator:
    """
    Modular 2D skeletal / procedural animator for AURA virtual pets.
    """
    def __init__(self, assets_dir: Optional[Path] = None):
        if not pygame.get_init():
            pygame.init()
        if pygame.display.get_surface() is None:
            # Initialize hidden or dummy video mode so .convert_alpha() succeeds in both headless and GUI modes
            try:
                pygame.display.set_mode((1, 1), pygame.HIDDEN)
            except Exception:
                pass

        if assets_dir is None:
            self.assets_dir = Path(__file__).parent.parent / "assets" / "pet_parts"
        else:
            self.assets_dir = Path(assets_dir)

        # 1. Load manifest and surfaces (procedurally generate if missing)
        self.manifest = ensure_pet_assets(self.assets_dir)
        self.raw_surfaces: Dict[str, pygame.Surface] = {}
        for part_name, meta in self.manifest.items():
            img_path = self.assets_dir / meta["file"]
            surf = pygame.image.load(str(img_path))
            # Convert alpha for high performance CPU rendering
            self.raw_surfaces[part_name] = surf.convert_alpha()

        # Cache for rotated parts quantized to 15 degrees: {(part_name, quantized_angle): surface}
        self.rotation_cache: Dict[Tuple[str, int], pygame.Surface] = {}

        # 2. Kinematics & IK
        self.ik_solver = TwoBoneIK(l1=25.0, l2=20.0)

        # 3. State Machine: Emotions & Actions
        self.current_emotion = "neutral"
        self.target_emotion = "neutral"
        self.emotion_transition_t = 1.0  # 0.0 -> 1.0 (500ms transition)
        self.transition_duration = 0.5   # 500ms smooth transitions

        self.current_action = "approach"

        # Parameters for emotions (interpolated values)
        # Happy: tail wag 5Hz, bounce, blush circles
        # Sad: scale_y=0.85, head down 15 deg, tail between legs, desaturate 20%
        # Neutral: breathing scale 1.0 -> 1.02 sine wave
        self.params = {
            "scale_x": 1.0,
            "scale_y": 1.0,
            "head_angle": 0.0,
            "tail_angle": 0.0,
            "desaturate": 0.0,
            "blush_alpha": 0.0,
            "bounce_offset": 0.0,
            "color_tint": (255, 255, 255, 255), # for mood contagion lerp
        }

        # Timer & Oscillators
        self.time_alive = 0.0
        self.dt = 0.016

        # Hand landmark / target tracking for perch & gaze
        self.target_perch_pos: Optional[Tuple[float, float]] = None
        self.hand_pos: Optional[Tuple[float, float]] = None
        self.is_waving = False
        self.wave_time = 0.0

        # Performance profiling & dirty rectangle tracking
        self.last_bbox: Optional[pygame.Rect] = None
        self.render_times: List[float] = []
        self.avg_render_time_ms = 0.0

    def set_emotion(self, emotion: str):
        if emotion in ["happy", "neutral", "sad"]:
            if emotion != self.target_emotion:
                self.target_emotion = emotion
                self.emotion_transition_t = 0.0

    def set_action(self, action: str):
        if action in ["approach", "perch", "follow", "hide"]:
            self.current_action = action

    def trigger_wave(self):
        """Wave right front leg (rotate 90° + oscillate) for OPEN_PALM"""
        self.is_waving = True
        self.wave_time = 0.0

    def set_mood_tint(self, tint_rgb: Tuple[int, int, int]):
        """Sets target color tint for mood contagion (lerped smoothly)"""
        self.params["color_tint"] = (int(tint_rgb[0]), int(tint_rgb[1]), int(tint_rgb[2]), 255)

    def _quantize_angle(self, angle_deg: float) -> int:
        """Quantize angle to nearest 15 degrees for caching"""
        normalized = round(angle_deg / 15.0) * 15
        return int(normalized % 360)

    def get_rotated_surface(self, part_name: str, angle_deg: float) -> Tuple[pygame.Surface, int]:
        """Returns quantized rotated surface from cache"""
        q_angle = self._quantize_angle(angle_deg)
        cache_key = (part_name, q_angle)
        if cache_key not in self.rotation_cache:
            base_surf = self.raw_surfaces[part_name]
            if q_angle == 0:
                rotated = base_surf.copy()
            else:
                rotated = pygame.transform.rotate(base_surf, q_angle).convert_alpha()
            self.rotation_cache[cache_key] = rotated
        return self.rotation_cache[cache_key], q_angle

    def rotate_limb(
        self,
        surface: pygame.Surface,
        angle_deg: float,
        pivot: Tuple[float, float],
        part_name: Optional[str] = None
    ) -> Tuple[pygame.Surface, Tuple[float, float]]:
        """
        Rotates surface around pivot (shoulder/hip), not center.
        Returns (rotated_surface, new_top_left_offset_from_pivot)
        such that blitting at (pivot_x + offset_x, pivot_y + offset_y)
        correctly pins the rotated limb at the pivot point.
        """
        # We use cached rotation for 15-degree quantized angles
        q_angle = self._quantize_angle(angle_deg)
        orig_w, orig_h = surface.get_size()
        pivot_x, pivot_y = pivot

        # Center of original surface relative to pivot
        cx = orig_w / 2.0 - pivot_x
        cy = orig_h / 2.0 - pivot_y

        rad = math.radians(q_angle)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)

        # Pygame rotates CCW for positive angle, screen y is downward
        # New center relative to pivot:
        new_cx = cx * cos_a + cy * sin_a
        new_cy = -cx * sin_a + cy * cos_a

        # Fetch rotated surface from cache if part_name is known
        if part_name and part_name in self.raw_surfaces:
            rot_surf, _ = self.get_rotated_surface(part_name, angle_deg)
        else:
            rot_surf = pygame.transform.rotate(surface, q_angle).convert_alpha()

        rot_w, rot_h = rot_surf.get_size()
        # Top-left offset from pivot
        offset_x = new_cx - rot_w / 2.0
        offset_y = new_cy - rot_h / 2.0

        return rot_surf, (offset_x, offset_y)

    def update(
        self,
        dt: float,
        emotion: Optional[str] = None,
        action: Optional[str] = None,
        hand_pos: Optional[Tuple[float, float]] = None
    ):
        """
        Updates state machines, smooth 500ms emotion transitions, and kinematics.
        """
        self.dt = dt
        self.time_alive += dt

        if emotion:
            self.set_emotion(emotion)
        if action:
            self.set_action(action)
        if hand_pos:
            self.hand_pos = hand_pos

        # Update smooth emotion transition (500ms)
        if self.emotion_transition_t < 1.0:
            self.emotion_transition_t = min(1.0, self.emotion_transition_t + dt / self.transition_duration)
            if self.emotion_transition_t >= 1.0:
                self.current_emotion = self.target_emotion

        # Emotion state target parameters:
        # Happy: tail wag 5Hz, bounce, blush circles
        # Sad: scale_y=0.85, head down 15 deg, tail between legs, desaturate 20%
        # Neutral: breathing scale 1.0 -> 1.02 sine wave
        t_now = self.time_alive

        # Base target attributes depending on target_emotion
        if self.target_emotion == "happy":
            t_scale_x = 1.0
            t_scale_y = 1.05 + 0.05 * math.sin(t_now * 8.0) # energetic bounce
            t_head_angle = 6.0 * math.sin(t_now * 4.0)
            t_tail_angle = 35.0 * math.sin(t_now * (5.0 * 2.0 * math.pi)) # 5Hz wag
            t_desat = 0.0
            t_blush = 220.0
            t_bounce = -abs(math.sin(t_now * 10.0)) * 6.0
        elif self.target_emotion == "sad":
            t_scale_x = 0.95
            t_scale_y = 0.85 # hunch scale_y=0.85
            t_head_angle = -15.0 # head down 15°
            t_tail_angle = -50.0 # tail tucked between legs
            t_desat = 0.20 # desaturate 20%
            t_blush = 0.0
            t_bounce = 3.0
        else: # neutral
            # breathing scale 1.0 -> 1.02 sine wave
            breath = 1.0 + 0.02 * (0.5 + 0.5 * math.sin(t_now * 2.5))
            t_scale_x = breath
            t_scale_y = breath
            t_head_angle = 2.0 * math.sin(t_now * 1.5)
            t_tail_angle = 8.0 * math.sin(t_now * 2.0)
            t_desat = 0.0
            t_blush = 40.0
            t_bounce = 0.0

        # Action-specific parameter overrides:
        # - hide: scale to 60%, legs tucked, tremble
        # - follow: lean forward 10°
        if self.current_action == "hide":
            t_scale_x *= 0.60
            t_scale_y *= 0.60
            tremble = 1.5 * math.sin(t_now * 45.0) # tremble
            t_bounce += tremble
            t_head_angle -= 10.0
        elif self.current_action == "follow":
            t_head_angle += 10.0 # lean forward 10°

        # Lerp current params toward target
        lerp_rate = 1.0 - math.exp(-6.0 * dt)
        self.params["scale_x"] += (t_scale_x - self.params["scale_x"]) * lerp_rate
        self.params["scale_y"] += (t_scale_y - self.params["scale_y"]) * lerp_rate
        self.params["head_angle"] += (t_head_angle - self.params["head_angle"]) * lerp_rate
        self.params["tail_angle"] += (t_tail_angle - self.params["tail_angle"]) * lerp_rate
        self.params["desaturate"] += (t_desat - self.params["desaturate"]) * lerp_rate
        self.params["blush_alpha"] += (t_blush - self.params["blush_alpha"]) * lerp_rate
        self.params["bounce_offset"] += (t_bounce - self.params["bounce_offset"]) * lerp_rate

        # Update gesture wave state if triggered
        if self.is_waving:
            self.wave_time += dt
            if self.wave_time > 1.8: # Wave for 1.8 seconds
                self.is_waving = False

    def draw(
        self,
        surface: pygame.Surface,
        x: float,
        y: float,
        debug_ik: Optional[bool] = None
    ) -> pygame.Rect:
        """
        Renders pet with z-ordering:
        back leg -> tail -> body -> front legs -> head -> expressions
        Returns updated bounding box for dirty rectangle tracking.
        """
        t_start = time.perf_counter()
        if debug_ik is None:
            debug_ik = DEBUG_IK

        # Pet body root center
        root_x = float(x)
        root_y = float(y) + self.params["bounce_offset"]

        # Body dimensions & pivots
        body_meta = self.manifest["body"]
        body_w = body_meta["width"]
        body_h = body_meta["height"]

        # Base body top-left
        body_tl_x = root_x - body_meta["pivot"][0]
        body_tl_y = root_y - body_meta["pivot"][1]

        # Shoulder & Hip positions in world coords
        shoulder_x = body_tl_x + body_meta["shoulder_pivot"][0]
        shoulder_y = body_tl_y + body_meta["shoulder_pivot"][1]
        hip_x = body_tl_x + body_meta["hip_pivot"][0]
        hip_y = body_tl_y + body_meta["hip_pivot"][1]

        # Calculate limb angles based on action & emotions
        t_now = self.time_alive

        # Default walk cycle (approach) or idle angles
        if self.current_action == "approach":
            # approach: walk cycle (legs swing sine wave)
            walk_speed = 7.0
            front_leg_angle = 25.0 * math.sin(t_now * walk_speed)
            back_leg_angle = -25.0 * math.sin(t_now * walk_speed)
        elif self.current_action == "hide":
            front_leg_angle = 60.0 # tucked
            back_leg_angle = -50.0
        else: # follow, perch, etc.
            front_leg_angle = 5.0 * math.sin(t_now * 3.0)
            back_leg_angle = -5.0 * math.sin(t_now * 3.0)

        # Waving overrides front right leg
        wave_angle_r = front_leg_angle
        if self.is_waving:
            # OPEN_PALM: wave right front leg (rotate 90° + oscillate)
            wave_angle_r = -90.0 + 25.0 * math.sin(self.wave_time * 14.0)

        # Perch action: front legs IK toward MediaPipe landmark index 8 (or target)
        ik_active = (self.current_action == "perch" and self.hand_pos is not None)
        ik_joint_l, ik_end_l = None, None
        ik_joint_r, ik_end_r = None, None
        if ik_active:
            target_x, target_y = self.hand_pos
            ik_joint_l, ik_end_l, angle_l, _ = self.ik_solver.solve(shoulder_x - 5, shoulder_y, target_x - 8, target_y, flip_elbow=False)
            ik_joint_r, ik_end_r, angle_r, _ = self.ik_solver.solve(shoulder_x + 5, shoulder_y, target_x + 8, target_y, flip_elbow=True)

        # Helper to get surface
        def get_named_part(name: str) -> pygame.Surface:
            return self.raw_surfaces[name]

        # Dirty bounding box tracker
        min_bx, min_by = 999999.0, 999999.0
        max_bx, max_by = -999999.0, -999999.0

        def track_rect(rx, ry, rw, rh):
            nonlocal min_bx, min_by, max_bx, max_by
            if rx < min_bx: min_bx = rx
            if ry < min_by: min_by = ry
            if rx + rw > max_bx: max_bx = rx + rw
            if ry + rh > max_by: max_by = ry + rh

        # Draw helper with pivot rotation
        def blit_limb(part_name: str, pivot_x: float, pivot_y: float, angle_deg: float):
            surf = get_named_part(part_name)
            p_pivot = self.manifest[part_name]["pivot"]
            rot_surf, offset = self.rotate_limb(surf, angle_deg, p_pivot, part_name=part_name)
            dest_x = pivot_x + offset[0]
            dest_y = pivot_y + offset[1]
            surface.blit(rot_surf, (dest_x, dest_y))
            track_rect(dest_x, dest_y, rot_surf.get_width(), rot_surf.get_height())

        # ================= Z-ORDER RENDERING =================
        # Z-order: back leg -> tail -> body -> front legs -> head -> expressions

        # 1. Back Legs (behind body)
        blit_limb("leg_back_right", hip_x + 4, hip_y, back_leg_angle - 10)
        blit_limb("leg_back_left", shoulder_x + 4, shoulder_y, -front_leg_angle - 10)

        # 2. Tail
        tail_pivot_x = body_tl_x + body_w - 6
        tail_pivot_y = body_tl_y + body_h * 0.55
        blit_limb("tail", tail_pivot_x, tail_pivot_y, self.params["tail_angle"])

        # 3. Body
        body_surf = get_named_part("body")
        # Apply scaling (breathing, sad hunch, hide scale)
        s_w = max(10, int(body_w * self.params["scale_x"]))
        s_h = max(10, int(body_h * self.params["scale_y"]))
        if s_w != body_w or s_h != body_h:
            scaled_body = pygame.transform.smoothscale(body_surf, (s_w, s_h))
        else:
            scaled_body = body_surf

        b_dest_x = root_x - s_w * 0.5
        b_dest_y = root_y - s_h * 0.5
        surface.blit(scaled_body, (b_dest_x, b_dest_y))
        track_rect(b_dest_x, b_dest_y, s_w, s_h)

        # 4. Front Legs
        if ik_active and ik_joint_l and ik_joint_r:
            # Render IK bone legs for perching
            # Left leg
            p0 = (shoulder_x - 5, shoulder_y)
            p1 = ik_joint_l
            p2 = ik_end_l
            pygame.draw.line(surface, (74, 20, 140), p0, p1, width=7)
            pygame.draw.line(surface, (179, 157, 219), p0, p1, width=4)
            pygame.draw.line(surface, (74, 20, 140), p1, p2, width=6)
            pygame.draw.line(surface, (179, 157, 219), p1, p2, width=3)
            pygame.draw.circle(surface, (74, 20, 140), (int(p2[0]), int(p2[1])), 4)
            track_rect(min(p0[0], p1[0], p2[0]), min(p0[1], p1[1], p2[1]), 30, 30)

            # Right leg
            p0_r = (shoulder_x + 5, shoulder_y)
            p1_r = ik_joint_r
            p2_r = ik_end_r
            pygame.draw.line(surface, (74, 20, 140), p0_r, p1_r, width=7)
            pygame.draw.line(surface, (179, 157, 219), p0_r, p1_r, width=4)
            pygame.draw.line(surface, (74, 20, 140), p1_r, p2_r, width=6)
            pygame.draw.line(surface, (179, 157, 219), p1_r, p2_r, width=3)
            pygame.draw.circle(surface, (74, 20, 140), (int(p2_r[0]), int(p2_r[1])), 4)

            if debug_ik:
                self.ik_solver.draw_debug(surface, p0, p1, p2)
                self.ik_solver.draw_debug(surface, p0_r, p1_r, p2_r)
        else:
            blit_limb("leg_front_left", shoulder_x - 4, shoulder_y, front_leg_angle)
            blit_limb("leg_front_right", shoulder_x + 8, shoulder_y, wave_angle_r)

        # 5. Head
        head_pivot_x = body_tl_x + 12
        head_pivot_y = body_tl_y + 14
        head_surf = get_named_part("head")
        head_p = self.manifest["head"]["pivot"]

        # Gaze towards hand landmark if available or action POINT
        head_rot = self.params["head_angle"]
        if self.hand_pos is not None and not ik_active:
            dx = self.hand_pos[0] - head_pivot_x
            dy = self.hand_pos[1] - head_pivot_y
            target_head = math.degrees(math.atan2(dy, dx))
            # Clamp gaze to realistic head tilt (-30 to +30 deg)
            head_rot += np.clip(target_head, -30.0, 30.0) * 0.35

        rot_head, h_offset = self.rotate_limb(head_surf, head_rot, head_p, part_name="head")
        head_dest_x = head_pivot_x + h_offset[0]
        head_dest_y = head_pivot_y + h_offset[1]
        surface.blit(rot_head, (head_dest_x, head_dest_y))
        track_rect(head_dest_x, head_dest_y, rot_head.get_width(), rot_head.get_height())

        # 6. Facial Expressions (pinned to head center)
        head_center_x = head_dest_x + rot_head.get_width() * 0.5
        head_center_y = head_dest_y + rot_head.get_height() * 0.55

        # Choose emotion sprites based on current emotion
        if self.current_emotion == "happy":
            eye_key = "eyes_happy"
            mouth_key = "mouth_happy"
        elif self.current_emotion == "sad":
            eye_key = "eyes_sad"
            mouth_key = "mouth_sad"
        else:
            eye_key = "eyes_neutral"
            mouth_key = "mouth_o" if self.current_action == "hide" else "mouth_happy"

        eye_surf = get_named_part(eye_key)
        mouth_surf = get_named_part(mouth_key)

        # Eyes
        eye_x = head_center_x - eye_surf.get_width() * 0.5
        eye_y = head_center_y - 8
        surface.blit(eye_surf, (eye_x, eye_y))
        track_rect(eye_x, eye_y, eye_surf.get_width(), eye_surf.get_height())

        # Mouth
        mouth_x = head_center_x - mouth_surf.get_width() * 0.5
        mouth_y = head_center_y + 5
        surface.blit(mouth_surf, (mouth_x, mouth_y))
        track_rect(mouth_x, mouth_y, mouth_surf.get_width(), mouth_surf.get_height())

        # Blush circles (happy or neutral soft blush)
        if self.params["blush_alpha"] > 5.0 and "blush" in self.raw_surfaces:
            blush_surf = get_named_part("blush").copy()
            blush_surf.set_alpha(int(self.params["blush_alpha"]))
            bx = head_center_x - blush_surf.get_width() * 0.5
            by = head_center_y - 2
            surface.blit(blush_surf, (bx, by))

        # Mood contagion color tint overlay if tinted (BLEND_RGBA_MULT)
        tint = self.params["color_tint"]
        if tint[:3] != (255, 255, 255):
            w = int(max_bx - min_bx + 16)
            h = int(max_by - min_by + 16)
            if w > 0 and h > 0:
                tint_surf = pygame.Surface((w, h), pygame.SRCALPHA)
                tint_surf.fill((tint[0], tint[1], tint[2], 255))
                surface.blit(tint_surf, (int(min_bx - 8), int(min_by - 8)), special_flags=pygame.BLEND_RGBA_MULT)

        # Compute dirty rectangle bbox
        pad = 6
        bbox = pygame.Rect(
            int(min_bx - pad),
            int(min_by - pad),
            int(max_bx - min_bx + pad * 2),
            int(max_by - min_by + pad * 2)
        )
        self.last_bbox = bbox

        # Record render profiling time
        render_ms = (time.perf_counter() - t_start) * 1000.0
        self.render_times.append(render_ms)
        if len(self.render_times) > 60:
            self.render_times.pop(0)
        self.avg_render_time_ms = sum(self.render_times) / len(self.render_times)

        return bbox
