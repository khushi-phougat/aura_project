"""
Benchmark simulation script for RQ4 evaluation (Real-Time System Overhead).
Runs the current AURA rendering & defense pipeline (Cat + Witch + Temporal Defense + FGSM/PGD)
for 180 frames in headless/offscreen mode on CPU.

Measures:
- Average FPS (must exceed 30 FPS)
- Cat (PetAnimator) & Witch (WitchAnimator) render time (ms)
- TemporalSmoothingDefense + denoise_frame() latency (ms)
- FGSMAttack / PGDAttack frame perturbation latency (ms)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pygame

from src.adversarial_attack import FGSMAttack, PGDAttack
from src.pet_animator import PetAnimator
from src.temporal_defense import TemporalSmoothingDefense
from src.witch_animator import WitchAnimator


def run_benchmark():
    pygame.init()
    width, height = 1280, 720
    surface = pygame.Surface((width, height), pygame.SRCALPHA)

    cat = PetAnimator(target_size=(180, 180))
    witch_dir = Path(__file__).parent.parent / "assets" / "witch"
    witch = WitchAnimator(assets_dir=witch_dir, target_size=(230, 230)) if witch_dir.exists() else None

    defense = TemporalSmoothingDefense(window_size=5)
    defense.active = True
    fgsm = FGSMAttack(epsilon=0.06)
    pgd = PGDAttack(epsilon=0.06, steps=5)

    dummy_frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    num_frames = 180
    dt = 1.0 / 60.0

    cat_times, witch_times, def_times, fgsm_times, pgd_times = [], [], [], [], []

    print(f"Running RQ4 benchmark (Cat + Witch + Defense + FGSM/PGD) across {num_frames} frames on CPU...")
    total_start = time.perf_counter()

    for _ in range(num_frames):
        surface.fill((0, 0, 0, 0))

        t0 = time.perf_counter()
        cat.update(dt=dt, dx=1.0)
        cat.draw(surface, 420.0, 500.0)
        cat_times.append((time.perf_counter() - t0) * 1000.0)

        if witch is not None:
            t0 = time.perf_counter()
            witch.update(dt=dt, dx=1.0)
            witch.draw(surface, 860.0, 500.0)
            witch_times.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = defense.denoise_frame(dummy_frame, method="median", ksize=3)
        defense.process(raw_gesture="POINT_UP", raw_score=0.9, base_fps=60.0)
        def_times.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = fgsm.apply(dummy_frame)
        fgsm_times.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = pgd.apply(dummy_frame)
        pgd_times.append((time.perf_counter() - t0) * 1000.0)

    total_time = time.perf_counter() - total_start
    avg_fps = num_frames / total_time

    print("\n--- RQ4 Benchmark Results ---")
    print(f"Total time ({num_frames} frames): {total_time:.3f} s | Avg FPS: {avg_fps:.2f} FPS")
    print(f"Cat render time:     {np.mean(cat_times):.3f} ms/frame")
    if witch_times:
        print(f"Witch render time:   {np.mean(witch_times):.3f} ms/frame")
    print(f"Defense + denoise:   {np.mean(def_times):.3f} ms/frame")
    print(f"FGSM perturbation:   {np.mean(fgsm_times):.3f} ms/frame")
    print(f"PGD-5 perturbation:  {np.mean(pgd_times):.3f} ms/frame")
    print("-----------------------------\n")

    assert avg_fps >= 30.0, f"FPS {avg_fps:.2f} is below 30 FPS requirement"
    print("Benchmark PASSED: Exceeds 30+ FPS requirement on CPU.")
    pygame.quit()


if __name__ == "__main__":
    run_benchmark()
