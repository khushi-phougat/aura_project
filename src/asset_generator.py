"""
Pet Procedural Asset Generator.
Generates rounded pastel purple (#B39DDB) parts with #4A148C outlines,
facial expressions, and exports a manifest.json with pivot points.
"""
import os
import json
import pygame
from pathlib import Path

# Color palette specifications
COLOR_FILL = (179, 157, 219, 255)    # #B39DDB pastel purple
COLOR_OUTLINE = (74, 20, 140, 255)    # #4A148C deep purple outline
COLOR_EYE_DARK = (45, 10, 90, 255)    # Deep purple for pupils/eyes
COLOR_HIGHLIGHT = (255, 255, 255, 255)
COLOR_BLUSH = (255, 138, 168, 180)    # Soft pinkish blush
COLOR_MOUTH = (74, 20, 140, 255)

def ensure_pet_assets(assets_dir: Path) -> dict:
    """
    Checks if pet parts exist in assets/pet_parts.
    If missing, procedurally draws them using Pygame and saves as PNGs
    along with manifest.json containing pivot points.
    Returns the loaded manifest dictionary.
    """
    assets_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = assets_dir / "manifest.json"

    required_keys = [
        "body", "head", "leg_front_left", "leg_front_right",
        "leg_back_left", "leg_back_right", "tail",
        "eyes_happy", "eyes_sad", "eyes_neutral",
        "mouth_happy", "mouth_sad", "mouth_o", "blush"
    ]

    # Verify if all files exist
    all_exist = manifest_path.exists()
    if all_exist:
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            for k in required_keys:
                if k not in manifest or not (assets_dir / manifest[k]["file"]).exists():
                    all_exist = False
                    break
            if all_exist:
                return manifest
        except Exception:
            all_exist = False

    # Need Pygame initialized for surface drawing
    if not pygame.get_init():
        pygame.init()

    manifest = {}

    # 1. Body: 80x60px ellipse
    body_surf = pygame.Surface((80, 60), pygame.SRCALPHA)
    pygame.draw.ellipse(body_surf, COLOR_FILL, (2, 2, 76, 56))
    pygame.draw.ellipse(body_surf, COLOR_OUTLINE, (2, 2, 76, 56), width=3)
    # Subtle body highlight
    pygame.draw.ellipse(body_surf, (220, 205, 245, 160), (12, 8, 40, 16))
    body_file = "body.png"
    pygame.image.save(body_surf, str(assets_dir / body_file))
    manifest["body"] = {
        "file": body_file,
        "width": 80,
        "height": 60,
        "pivot": [40, 30], # Center of body
        "shoulder_pivot": [25, 25],
        "hip_pivot": [60, 25]
    }

    # 2. Head: 50px circle (surface 54x54 for padding)
    head_surf = pygame.Surface((54, 54), pygame.SRCALPHA)
    pygame.draw.circle(head_surf, COLOR_FILL, (27, 27), 24)
    pygame.draw.circle(head_surf, COLOR_OUTLINE, (27, 27), 24, width=3)
    # Ears
    ear_poly_l = [(12, 14), (18, 2), (24, 12)]
    ear_poly_r = [(30, 12), (36, 2), (42, 14)]
    pygame.draw.polygon(head_surf, COLOR_FILL, ear_poly_l)
    pygame.draw.polygon(head_surf, COLOR_OUTLINE, ear_poly_l, width=2)
    pygame.draw.polygon(head_surf, COLOR_FILL, ear_poly_r)
    pygame.draw.polygon(head_surf, COLOR_OUTLINE, ear_poly_r, width=2)
    # Head highlight
    pygame.draw.circle(head_surf, (225, 215, 250, 180), (20, 18), 7)
    head_file = "head.png"
    pygame.image.save(head_surf, str(assets_dir / head_file))
    manifest["head"] = {
        "file": head_file,
        "width": 54,
        "height": 54,
        "pivot": [27, 45] # Base of neck/chin
    }

    # 3. Legs: 15x40px rounded rectangles
    def draw_leg(label: str, outline_w: int = 3, darker: bool = False):
        surf = pygame.Surface((15, 40), pygame.SRCALPHA)
        color = (165, 142, 208, 255) if darker else COLOR_FILL
        rect = pygame.Rect(1, 1, 13, 38)
        pygame.draw.rect(surf, color, rect, border_radius=7)
        pygame.draw.rect(surf, COLOR_OUTLINE, rect, width=outline_w, border_radius=7)
        # Small paw pad detail
        pygame.draw.circle(surf, COLOR_OUTLINE, (7, 34), 2)
        fname = f"{label}.png"
        pygame.image.save(surf, str(assets_dir / fname))
        manifest[label] = {
            "file": fname,
            "width": 15,
            "height": 40,
            "pivot": [7, 6] # Hip / Shoulder joint near top
        }

    draw_leg("leg_front_left", outline_w=3, darker=False)
    draw_leg("leg_front_right", outline_w=3, darker=False)
    draw_leg("leg_back_left", outline_w=2, darker=True)
    draw_leg("leg_back_right", outline_w=2, darker=True)

    # 4. Tail: 30x40px curved fluffy tail
    tail_surf = pygame.Surface((30, 40), pygame.SRCALPHA)
    # Polygon / curved droplet representing tail
    points = [
        (4, 34),   # base attachment
        (10, 20),
        (22, 6),   # tip
        (26, 12),
        (24, 24),
        (12, 38)
    ]
    pygame.draw.polygon(tail_surf, COLOR_FILL, points)
    pygame.draw.polygon(tail_surf, COLOR_OUTLINE, points, width=3)
    # Tail fluff tip highlight
    pygame.draw.circle(tail_surf, (230, 220, 252, 220), (22, 10), 4)
    tail_file = "tail.png"
    pygame.image.save(tail_surf, str(assets_dir / tail_file))
    manifest["tail"] = {
        "file": tail_file,
        "width": 30,
        "height": 40,
        "pivot": [6, 34] # Base connection to rear body
    }

    # 5. Expression overlays: Eyes (40x20px) & Mouths (26x16px) & Blush
    # Eyes Happy (curved upturned arcs ^_^)
    eyes_h = pygame.Surface((40, 20), pygame.SRCALPHA)
    pygame.draw.arc(eyes_h, COLOR_EYE_DARK, (6, 4, 10, 10), 0.2, 2.94, width=3)
    pygame.draw.arc(eyes_h, COLOR_EYE_DARK, (24, 4, 10, 10), 0.2, 2.94, width=3)
    pygame.image.save(eyes_h, str(assets_dir / "eyes_happy.png"))
    manifest["eyes_happy"] = {"file": "eyes_happy.png", "width": 40, "height": 20, "pivot": [20, 10]}

    # Eyes Sad (drooping arcs or downward crescents)
    eyes_s = pygame.Surface((40, 20), pygame.SRCALPHA)
    pygame.draw.arc(eyes_s, COLOR_EYE_DARK, (6, 8, 10, 10), 3.34, 6.08, width=3)
    pygame.draw.arc(eyes_s, COLOR_EYE_DARK, (24, 8, 10, 10), 3.34, 6.08, width=3)
    # Little tear drop on left eye
    pygame.draw.circle(eyes_s, (100, 181, 246, 220), (5, 14), 2)
    pygame.image.save(eyes_s, str(assets_dir / "eyes_sad.png"))
    manifest["eyes_sad"] = {"file": "eyes_sad.png", "width": 40, "height": 20, "pivot": [20, 10]}

    # Eyes Neutral (curious big dots with highlights)
    eyes_n = pygame.Surface((40, 20), pygame.SRCALPHA)
    pygame.draw.circle(eyes_n, COLOR_EYE_DARK, (11, 10), 4)
    pygame.draw.circle(eyes_n, COLOR_HIGHLIGHT, (9, 8), 1.5)
    pygame.draw.circle(eyes_n, COLOR_EYE_DARK, (29, 10), 4)
    pygame.draw.circle(eyes_n, COLOR_HIGHLIGHT, (27, 8), 1.5)
    pygame.image.save(eyes_n, str(assets_dir / "eyes_neutral.png"))
    manifest["eyes_neutral"] = {"file": "eyes_neutral.png", "width": 40, "height": 20, "pivot": [20, 10]}

    # Mouth Happy (smile arc)
    mouth_h = pygame.Surface((26, 16), pygame.SRCALPHA)
    pygame.draw.arc(mouth_h, COLOR_MOUTH, (6, 1, 14, 10), 3.4, 6.0, width=2)
    pygame.image.save(mouth_h, str(assets_dir / "mouth_happy.png"))
    manifest["mouth_happy"] = {"file": "mouth_happy.png", "width": 26, "height": 16, "pivot": [13, 8]}

    # Mouth Sad (frown arc)
    mouth_s = pygame.Surface((26, 16), pygame.SRCALPHA)
    pygame.draw.arc(mouth_s, COLOR_MOUTH, (6, 6, 14, 10), 0.3, 2.84, width=2)
    pygame.image.save(mouth_s, str(assets_dir / "mouth_sad.png"))
    manifest["mouth_sad"] = {"file": "mouth_sad.png", "width": 26, "height": 16, "pivot": [13, 8]}

    # Mouth 'O' (surprise circle)
    mouth_o = pygame.Surface((26, 16), pygame.SRCALPHA)
    pygame.draw.ellipse(mouth_o, COLOR_MOUTH, (9, 3, 8, 10), width=2)
    pygame.image.save(mouth_o, str(assets_dir / "mouth_o.png"))
    manifest["mouth_o"] = {"file": "mouth_o.png", "width": 26, "height": 16, "pivot": [13, 8]}

    # Blush Circles
    blush_surf = pygame.Surface((44, 12), pygame.SRCALPHA)
    pygame.draw.ellipse(blush_surf, COLOR_BLUSH, (2, 2, 10, 6))
    pygame.draw.ellipse(blush_surf, COLOR_BLUSH, (32, 2, 10, 6))
    pygame.image.save(blush_surf, str(assets_dir / "blush.png"))
    manifest["blush"] = {"file": "blush.png", "width": 44, "height": 12, "pivot": [22, 6]}

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest
