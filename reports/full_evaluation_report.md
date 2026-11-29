# AURA: Full Adversarial Robustness & System Evaluation Report
**Generated on**: 2026-11-28 22:30:36  
**Classes Evaluated (5)**: `closed_fist, open_palm, thumbs_down, thumbs_up, whatareyoudoing` (1123 total images, evaluated on 120 samples on CPU)

---

## 1. Executive Summary
- **Clean Gesture CNN Accuracy**: **72.5%**
- **RQ1 (FGSM vs. PGD at ε = 0.10)**: FGSM drops accuracy to **5.0%**, while 7-step PGD drops accuracy to **0.0%**.
- **RQ2 (Temporal Defense Recovery)**: 5-frame consensus smoothing recovers FGSM accuracy to **13.0%** and PGD accuracy to **6.8%**.
- **RQ4 (Real-Time Overhead)**: Mean defense latency is **`0.0025 ms`** per frame (`< 5.0 ms` real-time budget).

---

## 2. RQ1: Attack Effectiveness (Clean vs. FGSM vs. PGD)

| Epsilon (ε) | Clean Accuracy | FGSM (Goodfellow 2015) | PGD-7 (Madry 2018) |
| :---: | :---: | :---: | :---: |
| `0.01` | 72.5% | 55.8% | 52.5% |
| `0.03` | 72.5% | 37.5% | 21.7% |
| `0.05` | 72.5% | 21.7% | 3.3% |
| `0.10` | 72.5% | 5.0% | 0.0% |
| `0.15` | 72.5% | 5.0% | 0.0% |
| `0.20` | 72.5% | 6.7% | 0.0% |
| `0.25` | 72.5% | 7.5% | 0.0% |

![RQ1 Accuracy vs Epsilon](figures/rq1_accuracy_vs_epsilon.png)

---

## 3. RQ2: Temporal Consensus Defense Recovery

| Attack (ε = 0.10) | Attack-Only | Attack + Temporal Defense (N=5) |
| :--- | :---: | :---: |
| **FGSM** | 5.0% | **13.0%** |
| **PGD-7** | 0.0% | **6.8%** |

![RQ2 Temporal Defense Recovery](figures/rq2_defense_recovery.png)

---

## 4. RQ3: Contextual Bandit Learned Policy

![RQ3 Contextual Bandit Q-Values](figures/rq3_bandit_qvalues.png)

---

## 5. Natural Perturbations Sweep (Severity 1–5)

| Severity | Gaussian Noise | Gaussian Blur | Brightness Shift |
| :---: | :---: | :---: | :---: |
| Level 1 | 72.5% | 71.7% | 68.3% |
| Level 2 | 71.7% | 71.7% | 55.8% |
| Level 3 | 61.7% | 71.7% | 40.8% |
| Level 4 | 44.2% | 70.0% | 32.5% |
| Level 5 | 28.3% | 69.2% | 28.3% |

![Natural Perturbations Sweep](figures/natural_perturbations_sweep.png)

---

## 6. RQ4: Computational Overhead
- **Mean Defense Latency**: `0.0025 ms`
- **Memory Footprint**: 5-frame prediction deque (`< 1 KB`)
- **Execution Device**: CPU (`torch.device("cpu")`)
