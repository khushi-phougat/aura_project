"""
Benchmark simulation script for RQ4 evaluation.
Runs the complete rendering pipeline with 3 agents for 180 frames (approx 3-5 seconds)
in headless/offscreen mode on CPU.
Measures:
- Average FPS
- Average render time per pet (ms)
- IK solver execution
- Emotion state transitions
- Mood contagion color lerping
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import time
import numpy as np
import pygame
import cv2

from pet_animator import PetAnimator
from mesa_pet_agent import AuraPetModel
from ik_solver import TwoBoneIK

def run_benchmark():
    pygame.init()
    width, height = 1280, 720
    surface = pygame.Surface((width, height), pygame.SRCALPHA)
    model = AuraPetModel(num_agents=3, width=width, height=height)

    # Frame timing
    num_frames = 180
    dt = 1.0 / 60.0

    # Ensure Agent 0 and Agent 1 trigger mood contagion (distance < 100px)
    model.agents_list[0].x = 400.0
    model.agents_list[0].y = 400.0
    model.agents_list[0].mood = 0.20 # Sad
    model.agents_list[1].x = 450.0 # 50px away
    model.agents_list[1].y = 400.0
    model.agents_list[1].mood = 0.80

    # Test perch IK on agent 2
    model.agents_list[2].action = "perch"
    hand_target = (600.0, 380.0)

    print(f"Running benchmark with {model.num_agents} agents across {num_frames} frames on CPU...")
    total_start = time.perf_counter()
    pet_render_durations = []

    for frame in range(num_frames):
        f_start = time.perf_counter()

        # Step Mesa model & mood contagion
        model.step()
        model.update_mood_contagion(dt, distance_threshold=100.0)

        # Clear Pygame surface
        surface.fill((0, 0, 0, 0))

        # Update and draw pets
        for i, agent in enumerate(model.agents_list):
            target = hand_target if agent.action == "perch" else None
            agent.animator.update(dt=dt, emotion=agent.emotion, action=agent.action, hand_pos=target)
            agent.animator.draw(surface, agent.x, agent.y, debug_ik=(frame % 2 == 0))
            pet_render_durations.append(agent.animator.avg_render_time_ms)

        # Frame blend simulation (convert to RGBA numpy buffer)
        if hasattr(pygame.image, "tobytes"):
            raw_bytes = pygame.image.tobytes(surface, "RGBA")
        else:
            raw_bytes = pygame.image.tostring(surface, "RGBA")
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((height, width, 4))
        mask = np_arr[:, :, 3] > 0

    total_time = time.perf_counter() - total_start
    avg_fps = num_frames / total_time
    avg_pet_render_ms = sum(pet_render_durations) / len(pet_render_durations)

    print("\n--- RQ4 Benchmark Results ---")
    print(f"Total time for {num_frames} frames: {total_time:.3f} s")
    print(f"Average FPS (CPU): {avg_fps:.2f} FPS")
    print(f"Average render time per pet: {avg_pet_render_ms:.3f} ms")
    print(f"Agent 1 mood tint after contagion: {model.agents_list[1].current_tint.tolist()}")
    print("-----------------------------\n")
    assert avg_fps >= 30.0, f"FPS {avg_fps} is below requirement 30 FPS"
    print("Benchmark PASSED: Exceeds 30+ FPS requirement with 3 agents on CPU.")

if __name__ == "__main__":
    run_benchmark()
