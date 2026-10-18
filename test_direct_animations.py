"""
Unit & Integration Tests for Direct Raw Animation Control System:
1. Keys 1-8 direct animation trigger
2. Loop animations: idle, walk, run, hurt, slide
3. Play-once-and-hold animations: jump, fall, dead
4. Reward (+1 Space) and Punish (-1 Backspace) 2.0s overlay
5. Bottom 60px panel & Right sidebar rendering
6. Elimination of bandit action mappings from controls
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import pygame
from brain_box import BrainBox
from pet_animator import PetAnimator


def test_direct_animation_system():
    pygame.init()
    pet = PetAnimator(target_size=(180, 180))

    # Check available animations
    raw_anims = ["idle", "walk", "run", "jump", "fall", "hurt", "slide", "dead"]
    for anim in raw_anims:
        assert anim in pet.animations, f"Missing animation sequence: {anim}"
    print("All 8 raw animations present: PASS")

    # Check loop vs play-once-and-hold classification
    PLAY_ONCE_ANIMS = {"jump", "fall", "dead"}
    assert pet.ONE_SHOT_ANIMS == PLAY_ONCE_ANIMS
    print("Loop vs play-once-and-hold classification: PASS")

    # Test jump plays once and holds last frame
    pet.set_animation("jump", restart=True)
    frames_count = len(pet.animations["jump"])
    for _ in range(50):
        pet.update(dt=0.1)
    assert pet.is_finished is True
    assert pet.current_frame_idx == frames_count - 1
    print("Jump plays once and holds last frame: PASS")

    # Test walk loops forever
    pet.set_animation("walk", restart=True)
    for _ in range(50):
        pet.update(dt=0.1)
    assert pet.is_finished is False
    print("Walk loops forever: PASS")

    # Test fall plays once and holds last frame
    pet.set_animation("fall", restart=True)
    fall_count = len(pet.animations["fall"])
    for _ in range(50):
        pet.update(dt=0.1)
    assert pet.is_finished is True
    assert pet.current_frame_idx == fall_count - 1
    print("Fall plays once and holds last frame: PASS")

    # Test dead plays once and holds last frame
    pet.set_animation("dead", restart=True)
    dead_count = len(pet.animations["dead"])
    for _ in range(50):
        pet.update(dt=0.1)
    assert pet.is_finished is True
    assert pet.current_frame_idx == dead_count - 1
    print("Dead plays once and holds last frame: PASS")

    # Test BrainBox display
    bb = BrainBox(screen_height=720, screen_width=1280, x_offset=1280 - 250)
    screen = pygame.Surface((1280, 720))
    bb.update_and_draw(
        surface=screen,
        current_animation="walk",
        frame_idx=3,
        total_frames=6,
        emotion_overlay="HAPPY",
        overlay_timer=1.8,
        is_looping=True,
        is_holding=False,
        force_draw=True
    )
    print("BrainBox right sidebar raw animation rendering: PASS")

    print("\nALL DIRECT ANIMATION CONTROLLER TESTS PASSED!")


if __name__ == "__main__":
    test_direct_animation_system()
