"""
2-Bone Inverse Kinematics solver using the Law of Cosines.
Upper leg: 25px, Lower leg: 20px.
Used for pet reaching and perching.
"""
from typing import Tuple, Optional
import numpy as np
import pygame

DEBUG_IK = False

class TwoBoneIK:
    """
    Two-bone kinematic chain solver in 2D.
    Upper leg length l1 = 25.0
    Lower leg length l2 = 20.0
    """
    def __init__(self, l1: float = 25.0, l2: float = 20.0, min_elbow_deg: float = 10.0, max_elbow_deg: float = 160.0):
        self.l1 = float(l1)
        self.l2 = float(l2)
        # Elbow angle limits in degrees (natural joint range)
        self.min_elbow_rad = np.radians(min_elbow_deg)
        self.max_elbow_rad = np.radians(max_elbow_deg)

    def solve(
        self,
        base_x: float,
        base_y: float,
        target_x: float,
        target_y: float,
        flip_elbow: bool = False
    ) -> Tuple[Tuple[float, float], Tuple[float, float], float, float]:
        """
        Solves IK given base (root/shoulder/hip) and target (end-effector).
        Returns:
            joint_pos: (jx, jy) coordinates of intermediate joint (elbow/knee)
            end_pos: (ex, ey) coordinates of foot/paw
            theta1: upper bone angle (radians relative to positive x-axis)
            theta2: lower bone relative angle or angle of lower segment
        """
        dx = float(target_x - base_x)
        dy = float(target_y - base_y)
        dist = np.hypot(dx, dy)

        max_reach = self.l1 + self.l2
        min_reach = abs(self.l1 - self.l2) + 0.1

        # Angle from base to target
        target_angle = np.arctan2(dy, dx)

        # Handle unreachable distance
        if dist >= max_reach:
            # Fully extended in target direction
            jx = base_x + self.l1 * np.cos(target_angle)
            jy = base_y + self.l1 * np.sin(target_angle)
            ex = base_x + max_reach * np.cos(target_angle)
            ey = base_y + max_reach * np.sin(target_angle)
            return (jx, jy), (ex, ey), target_angle, 0.0

        if dist < min_reach:
            dist = min_reach

        # Law of cosines:
        # dist^2 = l1^2 + l2^2 - 2 * l1 * l2 * cos(pi - alpha)
        # cos(alpha_interior) = (l1^2 + l2^2 - dist^2) / (2 * l1 * l2)
        cos_elbow_int = (self.l1**2 + self.l2**2 - dist**2) / (2.0 * self.l1 * self.l2)
        cos_elbow_int = np.clip(cos_elbow_int, -1.0, 1.0)
        elbow_int_angle = np.arccos(cos_elbow_int) # interior angle at elbow

        # Exterior angle / bend angle
        elbow_angle = np.pi - elbow_int_angle
        # Clamp elbow to natural range
        elbow_angle = np.clip(elbow_angle, self.min_elbow_rad, self.max_elbow_rad)
        elbow_int_angle = np.pi - elbow_angle

        # Angle at base (between l1 and line to target)
        cos_base_sub = (self.l1**2 + dist**2 - self.l2**2) / (2.0 * self.l1 * dist)
        cos_base_sub = np.clip(cos_base_sub, -1.0, 1.0)
        base_sub_angle = np.arccos(cos_base_sub)

        sign = -1.0 if flip_elbow else 1.0
        theta1 = target_angle + sign * base_sub_angle

        # Intermediate joint position
        jx = base_x + self.l1 * np.cos(theta1)
        jy = base_y + self.l1 * np.sin(theta1)

        # Bone 2 angle relative to world
        theta2_world = theta1 - sign * (np.pi - elbow_int_angle)
        ex = jx + self.l2 * np.cos(theta2_world)
        ey = jy + self.l2 * np.sin(theta2_world)

        return (jx, jy), (ex, ey), theta1, elbow_angle

    def reach_toward(
        self,
        base_x: float,
        base_y: float,
        target_x: float,
        target_y: float,
        flip_elbow: bool = False
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Convenience method returning (joint_pos, end_pos)"""
        joint_pos, end_pos, _, _ = self.solve(base_x, base_y, target_x, target_y, flip_elbow=flip_elbow)
        return joint_pos, end_pos

    def draw_debug(
        self,
        surface: pygame.Surface,
        base_pos: Tuple[float, float],
        joint_pos: Tuple[float, float],
        end_pos: Tuple[float, float],
        color: Tuple[int, int, int] = (255, 0, 0),
        width: int = 2
    ):
        """Draw red lines for bone chain when DEBUG_IK=True"""
        p0 = (int(round(base_pos[0])), int(round(base_pos[1])))
        p1 = (int(round(joint_pos[0])), int(round(joint_pos[1])))
        p2 = (int(round(end_pos[0])), int(round(end_pos[1])))

        pygame.draw.line(surface, color, p0, p1, width)
        pygame.draw.line(surface, color, p1, p2, width)
        pygame.draw.circle(surface, (255, 255, 0), p0, 3)
        pygame.draw.circle(surface, (0, 255, 255), p1, 3)
        pygame.draw.circle(surface, (255, 0, 255), p2, 4)
