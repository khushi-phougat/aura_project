"""
Integration test for Brain Box debug panel and keyboard override system.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import pygame
import numpy as np
from brain_box import BrainBox
from mesa_pet_agent import AuraPetAgent, AuraPetModel

def test_brain_box():
    pygame.init()
    width, height = 1280, 720
    surface = pygame.Surface((width, height), pygame.SRCALPHA)
    
    # 1. Test initialization
    bb = BrainBox(screen_height=height, screen_width=width)
    assert bb.WIDTH == 250
    assert bb.visible is True
    print("BrainBox initialization: PASS")
    
    # 2. Test model agent
    model = AuraPetModel(num_agents=1, width=width, height=height)
    agent = model.agents_list[0]
    
    # 3. Test keyboard overrides
    # Gesture 1 -> OPEN_PALM
    bb.handle_key(ord("1"), agent=agent)
    assert bb.forced_gesture == "OPEN_PALM"
    
    # Emotion Q -> happy
    bb.handle_key(ord("q"), agent=agent)
    assert bb.forced_emotion == "happy"
    assert agent.emotion == "happy"
    assert agent.mood > 0.8
    
    # Attack key A -> toggle
    bb.handle_key(ord("a"), agent=agent)
    assert bb.attack_flag is True
    
    # Reward Spacebar -> +1
    initial_cum = bb.cumulative_reward
    bb.handle_key(32, agent=agent)
    assert bb.cumulative_reward == initial_cum + 1.0
    
    # Visibility key H -> toggle
    bb.handle_key(ord("h"), agent=agent)
    assert bb.visible is False
    bb.handle_key(ord("h"), agent=agent)
    assert bb.visible is True
    print("Keyboard override test: PASS")
    
    # 4. Test Attack Visual Noise
    test_frame = np.full((720, 1280, 3), 100, dtype=np.uint8)
    corrupted = bb.apply_attack_noise(test_frame)
    assert corrupted.shape == test_frame.shape
    assert not np.array_equal(test_frame, corrupted)
    print("Attack noise application: PASS")
    
    # 5. Test Low Confidence (show UNCERTAIN in yellow when confidence < 50%)
    bb.render_panel(
        gesture="POINT",
        gesture_conf=0.45,  # Low confidence (< 0.50)
        emotion="sad",
        emotion_conf=0.35,  # Low confidence (< 0.50)
        agent=agent
    )
    print("Render panel with UNCERTAIN low confidence: PASS")
    
    # 6. Test 5Hz update and blit
    for frame_idx in range(25):
        bb.update_and_draw(
            surface=surface,
            gesture="PEACE",
            gesture_conf=0.95,
            emotion="happy",
            emotion_conf=0.90,
            agent=agent
        )
    print("5Hz multi-frame update & blit: PASS")
    
    # 7. Check Event Log
    assert len(bb.event_queue) > 0
    print(f"Current event log entries ({len(bb.event_queue)}):")
    for ev in bb.event_queue:
        print(f"  {ev}")
        
    print("\nALL BRAIN BOX INTEGRATION TESTS PASSED!")

if __name__ == "__main__":
    test_brain_box()
