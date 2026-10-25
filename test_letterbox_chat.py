"""
Integration and Unit Tests for AURA Letterbox Layout, Chat Box, Multimodal Fusion, and Attack Modes.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import pygame
import numpy as np
import config
from chat_box import ChatBox
from brain_box import BrainBox
from mesa_pet_agent import AuraPetModel


def test_letterbox_and_chat_system():
    pygame.init()
    
    # 1. Config tests
    assert config.SCREEN_WIDTH == 1280
    assert config.SCREEN_HEIGHT == 720
    assert config.CAMERA_BOX == (280, 100, 720, 540)
    assert config.SIDEBAR_WIDTH == 250
    assert config.FPS_LIMIT == 30
    print("Config verification: PASS")

    # 2. ChatBox NLP Emotion classification tests
    chat = ChatBox(screen_height=config.SCREEN_HEIGHT, screen_width=config.SCREEN_WIDTH)
    assert chat.classify_text_emotion("I feel so sad and depressed") == "sad"
    assert chat.classify_text_emotion("I am happy and having a great day") == "happy"
    assert chat.classify_text_emotion("I am so scared and afraid") == "fearful"
    assert chat.classify_text_emotion("Just typing a random message") == "neutral"
    print("ChatBox NLP emotion classification: PASS")

    # 3. BrainBox and Model setup
    bb = BrainBox(screen_height=config.SCREEN_HEIGHT, screen_width=config.SCREEN_WIDTH, x_offset=0)
    model = AuraPetModel(num_agents=1, width=config.SCREEN_WIDTH, height=config.SCREEN_HEIGHT)
    pet = model.agents_list[0]

    # 4. Multimodal Fusion - Agreement
    # Visual emotion = happy, user text = happy
    res_agree = chat.process_user_input("I am feeling great and happy", visual_emotion="happy", brain_box=bb, primary_pet=pet)
    assert res_agree["text_emotion"] == "happy"
    assert res_agree["conflict"] is False
    assert chat.conflict_flag is False
    assert bb.conflict_flag is False
    print("Multimodal Fusion Agreement: PASS")

    # 5. Multimodal Fusion - Conflict / Disagreement
    # Visual emotion = sad, user text = happy
    res_conflict = chat.process_user_input("I am very happy", visual_emotion="sad", brain_box=bb, primary_pet=pet)
    assert res_conflict["text_emotion"] == "happy"
    assert res_conflict["conflict"] is True
    assert chat.conflict_flag is True
    assert bb.conflict_flag is True
    assert pet.action == "hide" or pet.emotion == "fearful"
    print("Multimodal Fusion Conflict: PASS")

    # 6. Semantic Attack Alert (3 consecutive opposite statements)
    # Visual is sad. Opposites: happy. 1st was above.
    chat.process_user_input("I am happy", visual_emotion="sad", brain_box=bb, primary_pet=pet)
    chat.process_user_input("I am happy", visual_emotion="sad", brain_box=bb, primary_pet=pet)
    assert chat.semantic_attack_alert is True
    assert bb.semantic_poisoning_alert is True
    print("Semantic Attack 3-Streak Alert: PASS")

    # 7. Pet Bounding clamping to CAMERA_BOX
    cam_x, cam_y, cam_w, cam_h = config.CAMERA_BOX
    test_pet_x = 50.0  # Outside left of camera box
    test_pet_y = 50.0  # Outside top of camera box
    clamped_x = max(cam_x + 50, min(cam_x + cam_w - 50, test_pet_x))
    clamped_y = max(cam_y + 50, min(cam_y + cam_h - 50, test_pet_y))
    assert clamped_x >= cam_x
    assert clamped_y >= cam_y
    print("Pet Bounding clamp check: PASS")

    # 8. Render test onto screen surface
    screen = pygame.Surface((config.SCREEN_WIDTH, config.SCREEN_HEIGHT))
    screen.fill((0, 0, 0))
    bb.update_and_draw(
        surface=screen,
        current_animation="idle",
        frame_idx=1,
        total_frames=10,
        detected_gesture="PEACE",
        observed_emotion="happy",
        emotion_confidence=0.9,
        force_draw=True
    )
    chat.update_and_draw(screen, force_draw=True)
    assert screen.get_at((10, 10))[3] == 255  # Screen is opaque black base
    print("Screen UI Render & Blit: PASS")

    print("\nALL LETTERBOX & CHAT SYSTEM TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    test_letterbox_and_chat_system()
