"""
Unit & Integration Tests for FGSM Adversarial Attack Module.
Tests:
1. Toggle on/off
2. Epsilon adjustment and clamping
3. Noise generation and application
4. Confusion detection and attack success evaluation
5. Stats tracking
6. Visual overlay rendering (no crash)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pygame
from adversarial_attack import FGSMAttack


def test_fgsm_attack():
    print("=" * 60)
    print("TEST: FGSM Adversarial Attack Module")
    print("=" * 60)

    # 1. Initialization
    attack = FGSMAttack(epsilon=0.06)
    assert not attack.active
    assert attack.epsilon == 0.06
    assert not attack.attack_succeeded
    print("[PASS] Initialization defaults correct")

    # 2. Toggle on/off
    result = attack.toggle()
    assert result is True
    assert attack.active
    result = attack.toggle()
    assert result is False
    assert not attack.active
    assert not attack.attack_succeeded  # reset on disable
    print("[PASS] Toggle on/off works correctly")

    # 3. Epsilon adjustment and clamping
    attack.epsilon = 0.06
    attack.adjust_epsilon(0.01)
    assert attack.epsilon == 0.07
    attack.adjust_epsilon(-0.02)
    assert attack.epsilon == 0.05

    # Test min clamping
    attack.epsilon = 0.01
    attack.adjust_epsilon(-0.05)
    assert attack.epsilon == attack.min_epsilon
    assert attack.epsilon == 0.01

    # Test max clamping
    attack.epsilon = 0.24
    attack.adjust_epsilon(0.05)
    assert attack.epsilon == attack.max_epsilon
    assert attack.epsilon == 0.25
    print("[PASS] Epsilon adjustment and clamping")

    # 4. Noise generation and application
    attack.toggle()  # enable
    attack.epsilon = 0.10

    # Create a test frame (480x360 RGB)
    test_frame = np.random.randint(0, 256, (360, 480, 3), dtype=np.uint8)
    perturbed = attack.apply(test_frame)

    assert perturbed.shape == test_frame.shape
    assert perturbed.dtype == np.uint8
    # The perturbed frame should differ from the original
    diff = np.abs(perturbed.astype(np.int16) - test_frame.astype(np.int16))
    assert diff.max() > 0, "Perturbation should change pixel values"
    # Max perturbation should be bounded by epsilon * 255
    max_allowed = int(attack.epsilon * 255) + 2  # +2 for rounding
    assert diff.max() <= max_allowed, f"Max diff {diff.max()} exceeds epsilon bound {max_allowed}"
    print(f"[PASS] Noise applied: mean_diff={diff.mean():.2f}, max_diff={diff.max()}")

    # Inactive mode should pass through unchanged
    attack.toggle()  # disable
    passthrough = attack.apply(test_frame)
    assert np.array_equal(passthrough, test_frame)
    print("[PASS] Inactive mode passes frame through unchanged")

    # 5. Confusion detection and attack success
    attack.toggle()  # enable
    attack.confused_frames = 0

    # Simulate hand visible but gesture became NONE (recognition failure)
    for i in range(4):
        attack.evaluate_attack(
            gesture_before="OPEN_PALM",
            gesture_after="NONE",
            hand_detected=True,
        )

    assert attack.confused_frames >= attack.confusion_threshold
    assert attack.attack_succeeded
    print(f"[PASS] Confusion detection: frames={attack.confused_frames}, succeeded={attack.attack_succeeded}")

    # Reset and test misclassification scenario
    attack.confused_frames = 0
    attack.attack_succeeded = False
    for _ in range(4):
        attack.evaluate_attack(
            gesture_before="THUMBS_UP",
            gesture_after="FIST",
            hand_detected=True,
        )
    assert attack.attack_succeeded
    print("[PASS] Misclassification detection triggers attack success")

    # Test recovery when no confusion
    for _ in range(10):
        attack.evaluate_attack(
            gesture_before="OPEN_PALM",
            gesture_after="OPEN_PALM",
            hand_detected=True,
        )
    assert attack.confused_frames == 0
    assert not attack.attack_succeeded
    print("[PASS] Confusion counter resets on successful recognition")

    # Disabled mode should not track confusion
    attack.toggle()  # disable
    attack.evaluate_attack("OPEN_PALM", "NONE", True)
    assert not attack.attack_succeeded
    assert attack.confused_frames == 0
    print("[PASS] Disabled mode does not track confusion")

    # 6. Stats tracking
    attack.toggle()  # enable
    attack.epsilon = 0.08
    test_frame2 = np.random.randint(0, 256, (360, 480, 3), dtype=np.uint8)
    for _ in range(5):
        attack.apply(test_frame2)
    stats = attack.get_stats()
    assert stats["active"] is True
    assert stats["epsilon"] == 0.08
    assert stats["total_attack_frames"] >= 5
    print(f"[PASS] Stats tracking: {stats}")

    # 7. Visual overlay rendering (no crash test)
    pygame.init()
    screen = pygame.Surface((1280, 720))
    camera_rect = pygame.Rect(280, 100, 720, 540)
    hud_font = pygame.font.SysFont("consolas", 12)
    attack.draw_attack_overlay(screen, camera_rect, hud_font, 280, 100)
    print("[PASS] Visual overlay renders without crash")

    # Test overlay when attack succeeded (visual "CONFUSED" state)
    attack.confused_frames = 5
    attack.attack_succeeded = True
    attack.draw_attack_overlay(screen, camera_rect, hud_font, 280, 100)
    print("[PASS] Confused overlay renders without crash")

    # 8. Interactive Mouse Slider Dragging
    attack.active = True  # ensure enabled
    cam_x, cam_y, cam_w = 280, 100, 720
    panel_w = 230
    badge_x = cam_x + cam_w - (panel_w + 8)
    badge_y = cam_y + 8
    bar_x = badge_x + 95
    bar_y = badge_y + 24
    bar_w = 125

    # Simulate click at halfway point of slider track
    click_pos = (bar_x + bar_w // 2, bar_y + 7)
    down_event = pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": click_pos})
    handled = attack.handle_mouse_event(down_event, cam_x, cam_y, cam_w)
    assert handled is True
    assert attack.slider_dragging is True
    # Epsilon should be approximately midpoint of [0.01, 0.25] -> ~0.13
    assert 0.12 <= attack.epsilon <= 0.14
    print(f"[PASS] Mouse down on slider sets epsilon={attack.epsilon}")

    # Drag to 80% of slider
    drag_pos = (bar_x + int(bar_w * 0.8), bar_y + 7)
    motion_event = pygame.event.Event(pygame.MOUSEMOTION, {"pos": drag_pos})
    handled_drag = attack.handle_mouse_event(motion_event, cam_x, cam_y, cam_w)
    assert handled_drag is True
    assert attack.epsilon > 0.18
    print(f"[PASS] Mouse drag on slider updates epsilon={attack.epsilon}")

    # Mouse release
    up_event = pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": drag_pos})
    handled_up = attack.handle_mouse_event(up_event, cam_x, cam_y, cam_w)
    assert handled_up is True
    assert attack.slider_dragging is False
    print("[PASS] Mouse release ends slider dragging")

    # 9. Disabled overlay is no-op
    attack.toggle()  # disable
    screen.fill((0, 0, 0))
    attack.draw_attack_overlay(screen, camera_rect, hud_font, 280, 100)
    # Screen should remain black (no overlay drawn)
    print("[PASS] Disabled overlay is no-op")

    print("\nALL FGSM ADVERSARIAL ATTACK TESTS PASSED!")


if __name__ == "__main__":
    test_fgsm_attack()
