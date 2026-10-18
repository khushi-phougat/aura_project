"""
Comprehensive Integration & Verification Tests for:
1. Rebuilt Brain Box Two-Layer Sidebar (Decisions + Visual State + History)
2. EmotionDurationSystem:
   - 4.0s duration
   - 1.0s cooldown
   - 0.2s fade-in, 0.5s fade-out
   - Reset timer on repeat emotion
   - Priority rules:
     * Hide overrides all emotions (always slide/idle)
     * Moving (approach/follow) keeps walk/run + emotion tint (no jump while moving)
     * Stationary replaces idle with full emotion animation (jump/fall/hurt)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import pygame
import numpy as np
import config
from brain_box import BrainBox
from emotion_system import EmotionDurationSystem
from mesa_pet_agent import AuraPetModel


def test_emotion_system():
    ems = EmotionDurationSystem(
        emotion_duration=4.0,
        emotion_cooldown=1.0,
        fade_in_time=0.2,
        fade_out_time=0.5
    )

    # 1. Trigger happy
    ems.trigger_emotion("happy")
    assert ems.current_emotion == "happy"
    assert ems.timer == 4.0
    print("Trigger emotion happy: PASS")

    # 2. Update 1.5s
    ems.update(1.5)
    assert abs(ems.timer - 2.5) < 1e-4
    print("Timer countdown: PASS")

    # 3. Same emotion repeated resets timer to 4.0s
    ems.trigger_emotion("happy")
    assert ems.timer == 4.0
    print("Repeat emotion resets to 4.0s: PASS")

    # 4. Different emotion triggered while in cooldown
    # Trigger sad now (starts 1.0s cooldown)
    ems.trigger_emotion("sad")
    assert ems.current_emotion == "sad"
    assert ems.cooldown_timer == 1.0
    # Now immediately try to switch to fearful while cooldown is active (0.2s elapsed)
    ems.update(0.2)
    ems.trigger_emotion("fearful")
    assert ems.pending_emotion == "fearful"
    # Advance beyond remaining cooldown (0.8s)
    ems.update(0.9)
    assert ems.current_emotion == "fearful"
    assert ems.timer == 4.0
    print("Cooldown before switching to different emotion: PASS")

    # 5. Neutral detected fades out
    ems.trigger_emotion("neutral")
    assert ems.fade_state == "out"
    ems.update(0.6)  # beyond fade_out_time (0.5s)
    assert ems.current_emotion == "neutral"
    assert ems.fade_state == "idle"
    print("Neutral fade out to idle: PASS")

    # 6. Priority Rule 1: Hide overrides all emotions
    ems.trigger_emotion("happy")
    ems.update(0.2)  # advance into fade in / active
    final_anim, base_anim, tint, scale = ems.resolve_visual_state(
        bandit_action="hide",
        is_moving=False,
        is_slide_finished=False
    )
    assert final_anim == "slide"
    final_anim_done, _, _, scale_done = ems.resolve_visual_state(
        bandit_action="hide",
        is_moving=False,
        is_slide_finished=True
    )
    assert final_anim_done == "idle"
    assert scale_done == 0.6
    print("Priority Rule 1 (Hide overrides emotions): PASS")

    # 7. Priority Rule 2: Moving (approach/follow) keeps walk/run + color tint
    final_anim_move, base_anim_move, tint_move, _ = ems.resolve_visual_state(
        bandit_action="approach",
        is_moving=True,
        dist_to_target=50.0  # close -> run
    )
    assert final_anim_move == "run"
    assert tint_move != (255, 255, 255)  # Color tint applied!
    print("Priority Rule 2 (Moving keeps walk/run + tint, no jump): PASS")

    # 8. Priority Rule 3: Stationary replaces idle with full emotion animation
    final_anim_stat, _, tint_stat, _ = ems.resolve_visual_state(
        bandit_action="approach",
        is_moving=False
    )
    assert final_anim_stat == "jump"  # happy -> jump!
    print("Priority Rule 3 (Stationary plays full emotion animation): PASS")


def test_brain_box_rebuilt():
    pygame.init()
    bb = BrainBox(screen_height=720, screen_width=1280, x_offset=0)
    assert bb.WIDTH == 250
    model = AuraPetModel(num_agents=1, width=1280, height=720)
    agent = model.agents_list[0]
    ems = EmotionDurationSystem()
    ems.trigger_emotion("happy")
    ems.update(0.8)

    # Render panel test
    bb.render_panel(
        gesture="OPEN_PALM",
        gesture_conf=0.95,
        emotion="happy",
        emotion_conf=0.90,
        agent=agent,
        emotion_system=ems,
        force_render=True
    )

    # Blit test
    surf = pygame.Surface((1280, 720))
    bb.update_and_draw(
        surface=surf,
        gesture="OPEN_PALM",
        gesture_conf=0.95,
        emotion="happy",
        emotion_conf=0.90,
        agent=agent,
        emotion_system=ems,
        force_draw=True
    )
    print("Brain Box two-layer render & blit: PASS")


if __name__ == "__main__":
    test_emotion_system()
    test_brain_box_rebuilt()
    print("\nALL EMOTION DURATION & REBUILT BRAIN BOX TESTS PASSED!")
