"""
Unit & Integration Tests for Temporal Smoothing Defense Module.

Tests:
1. Initialization & defaults (window size = 5, inactive)
2. Inactive pass-through behavior
3. Sliding window voting with noisy/adversarial perturbation flips
4. Performance timing and FPS overhead tracking
5. Comparative benchmarking: Attack-Only vs Attack+Defense accuracy
6. Attacks blocked tracking
7. Brain Box click handling & Defense UI rendering
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import pygame
from temporal_defense import TemporalSmoothingDefense
from brain_box import BrainBox


def test_temporal_defense():
    print("=" * 60)
    print("TEST: Temporal Smoothing Defense Module")
    print("=" * 60)

    # 1. Initialization
    defense = TemporalSmoothingDefense(window_size=5)
    assert not defense.active
    assert defense.window_size == 5
    assert len(defense.history) == 0
    print("[PASS] Defense initialization defaults correct")

    # 2. Inactive pass-through
    raw_g, raw_s = "OPEN_PALM", 0.95
    out_g, out_s = defense.process(raw_g, raw_s, base_fps=30.0)
    assert out_g == raw_g
    assert out_s == raw_s
    assert len(defense.history) == 0
    print("[PASS] Inactive mode acts as zero-overhead passthrough")

    # 3. Toggle and sliding window consensus voting
    defense.toggle()
    assert defense.active

    # Simulate stable clean gesture
    for _ in range(4):
        defense.process("OPEN_PALM", 0.9, base_fps=30.0)

    # Adversarial attack injects 1 transient frame flip to "FIST"
    defended_g, defended_s = defense.process("FIST", 0.7, base_fps=30.0)
    assert defended_g == "OPEN_PALM", f"Expected consensus OPEN_PALM, got {defended_g}"
    print("[PASS] Temporal smoothing successfully filtered transient adversarial flip (FIST -> OPEN_PALM)")

    # 4. Latency and FPS cost computation
    stats = defense.get_comparison_stats()
    assert stats["active"] is True
    assert stats["latency_ms"] >= 0.0
    assert stats["fps_cost"] >= 0.0
    print(f"[PASS] Performance tracking: latency={stats['latency_ms']:.4f}ms, fps_cost={stats['fps_cost']:.3f} FPS")

    # 5. Comparative benchmarking
    defense.reset_stats()

    # Ground truth is OPEN_PALM
    # Case A: Attack fools raw model to "NONE", defense recovers "OPEN_PALM"
    # Seed buffer
    for _ in range(4):
        defense.process("OPEN_PALM", 0.9, base_fps=30.0)
    def_g, _ = defense.process("NONE", 0.3, base_fps=30.0)

    defense.record_comparison(
        clean_gesture="OPEN_PALM",
        raw_attacked_gesture="NONE",
        defended_gesture=def_g
    )

    comp = defense.get_comparison_stats()
    assert comp["attack_only_acc"] == 0.0  # raw model got 0%
    assert comp["defended_acc"] == 100.0   # defended model got 100%
    assert comp["attacks_blocked"] == 1
    assert comp["last_blocked"] is True
    print(f"[PASS] Comparative accuracy: Attack-Only={comp['attack_only_acc']}%, Defended={comp['defended_acc']}%, Blocked={comp['attacks_blocked']}")

    # 6. Brain Box UI Integration & Click Test
    pygame.init()
    screen_surf = pygame.Surface((1280, 720))
    bb = BrainBox(screen_height=720, screen_width=1280)

    # Render with FGSM active & defense stats
    bb.update_and_draw(
        surface=screen_surf,
        current_animation="idle",
        fgsm_active=True,
        defense_stats=defense.get_comparison_stats(),
        force_draw=True
    )
    assert bb.defense_btn_rect is not None, "Defense button should be rendered when FGSM is active"

    # Click on the defense button
    btn_center_screen = (bb.x + bb.defense_btn_rect.centerx, bb.y + bb.defense_btn_rect.centery)
    action = bb.handle_click(btn_center_screen)
    assert action == "TOGGLE_DEFENSE", f"Expected TOGGLE_DEFENSE, got {action}"
    print("[PASS] Brain Box defense button correctly handles mouse clicks")

    # Click outside the button
    outside_screen = (bb.x + 10, bb.y + 10)
    action_outside = bb.handle_click(outside_screen)
    assert action_outside is None
    print("[PASS] Clicks outside defense button are ignored")

    print("\nALL TEMPORAL DEFENSE TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    test_temporal_defense()
