"""
Tests for real PyTorch FGSM and PGD adversarial attacks (src/adversarial_attack.py).
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from adversarial_attack import FGSMAttack, PGDAttack, evaluate_rq1


def make_dummy_cnn(num_classes: int = 5) -> nn.Module:
    torch.manual_seed(42)
    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, num_classes),
    ).eval()


def test_noop_without_model_or_inactive():
    frame = np.full((64, 64, 3), 120, dtype=np.uint8)

    # Inactive
    atk = FGSMAttack(epsilon=0.1, model=make_dummy_cnn())
    assert np.array_equal(atk.apply(frame), frame), "Inactive attack should return frame unchanged"

    # Active but no model
    atk_no_model = FGSMAttack(epsilon=0.1, model=None)
    atk_no_model.toggle()
    assert np.array_equal(atk_no_model.apply(frame), frame), "No-model attack should return frame unchanged"


def test_real_fgsm_tensor_and_frame():
    model = make_dummy_cnn()
    eps = 0.08
    atk = FGSMAttack(epsilon=eps, model=model)
    atk.toggle()

    x = torch.rand(2, 3, 64, 64)
    y = torch.tensor([0, 1], dtype=torch.long)
    x_adv = atk._fgsm_tensor(x, y=y, epsilon=eps)

    assert x_adv.shape == x.shape
    assert x_adv.min().item() >= 0.0 and x_adv.max().item() <= 1.0
    linf = (x_adv - x).abs().max().item()
    assert linf <= eps + 1e-6, f"FGSM L-inf {linf} exceeded epsilon {eps}"

    # Frame apply (both 64x64 and larger resolution)
    frame = np.random.randint(30, 220, (120, 160, 3), dtype=np.uint8)
    adv_frame = atk.apply(frame, label=0)
    assert adv_frame.shape == frame.shape
    assert adv_frame.dtype == np.uint8
    assert not np.array_equal(adv_frame, frame), "Active FGSM should perturb the frame"


def test_real_pgd_tensor_and_frame():
    model = make_dummy_cnn()
    eps = 0.1
    pgd = PGDAttack(epsilon=eps, steps=5, model=model)
    pgd.toggle()

    x = torch.rand(2, 3, 64, 64)
    y = torch.tensor([2, 3], dtype=torch.long)
    x_adv = pgd._pgd_tensor(x, y=y, epsilon=eps)

    assert x_adv.shape == x.shape
    assert x_adv.min().item() >= 0.0 and x_adv.max().item() <= 1.0
    linf = (x_adv - x).abs().max().item()
    assert linf <= eps + 1e-5, f"PGD L-inf {linf} exceeded epsilon {eps}"

    frame = np.random.randint(30, 220, (64, 64, 3), dtype=np.uint8)
    adv_frame = pgd.apply(frame, label=2)
    assert adv_frame.shape == frame.shape
    assert adv_frame.dtype == np.uint8
    assert not np.array_equal(adv_frame, frame), "Active PGD should perturb the frame"


def test_controls_and_stats():
    atk = FGSMAttack(epsilon=0.06, min_epsilon=0.01, max_epsilon=0.25, model=make_dummy_cnn())
    assert atk.toggle() is True
    atk.adjust_epsilon(0.05)
    assert atk.epsilon == 0.11
    atk.set_epsilon(1.0)
    assert atk.epsilon == 0.25

    atk.evaluate_attack("OPEN_PALM", "NONE", hand_detected=True)
    stats = atk.get_stats()
    assert "epsilon" in stats and "active" in stats


def test_evaluate_rq1_helper():
    model = make_dummy_cnn()
    images = torch.rand(6, 3, 64, 64)
    labels = torch.randint(0, 5, (6,))
    epsilons = [0.01, 0.05, 0.1]

    res = evaluate_rq1(model, images, labels, epsilons=epsilons, pgd_steps=5)
    assert "clean" in res and "fgsm" in res and "pgd" in res
    assert set(res["fgsm"].keys()) == set(epsilons)
    assert set(res["pgd"].keys()) == set(epsilons)


if __name__ == "__main__":
    test_noop_without_model_or_inactive()
    test_real_fgsm_tensor_and_frame()
    test_real_pgd_tensor_and_frame()
    test_controls_and_stats()
    test_evaluate_rq1_helper()
    print("All real FGSM/PGD tests passed!")
