# AURA Adversarial Robustness & Current Run Report
**Generated on**: 2026-12-03 22:08:05 | **Session Start**: 2026-12-03 22:07:15 | **Live FPS**: `16.3` | **Speech**: `Local`

---

## 1. Experimental Parameters (Current Run)

| Parameter | Configuration | Notes |
| :--- | :--- | :--- |
| **Attack Mode / Budget ($\epsilon$)** | `None` (`ε = 0.06`) | Active: `False` |
| **Real-World Env Perturbation (`[N]`)** | `GAUSSIAN_NOISE` | Low-Light / Blur / Gaussian Noise |
| **Defense Mechanism** | Recency-Weighted 5-Frame Consensus | Active: `False` |
| **Target Perception Model** | MediaPipe + Custom 11-Class CNN | Cat & Witch Dual-Companion |
| **Downscale Frame Dimensions** | 320 $\times$ 240 (RGB) | Low-latency edge inference |

---

## 2. Empirical Robustness Results (Current Run)

| Metric | Attack-Only (No Defense) | Attack + Temporal Defense | Empirical Difference ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Gesture Recognition Accuracy** | **0.0%** | **0.0%** | **+0.0%** |
| **Sampled Attack Frames Tested** | 0 frames | 0 frames | — |
| **Correct Classifications** | 0 frames | 0 frames | +0 frames |
| **Adversarial Exploitations Blocked** | — | **0 attacks** | Recovered true user intention |

---

## 3. Computational Overhead & Real-Time Viability

| Performance Metric | Measured Value | Real-Time Feasibility Threshold |
| :--- | :---: | :---: |
| **Mean Defense Latency** | `0.0000 ms` | `< 5.0 ms` (Real-time feasible) |
| **Effective Frame-Rate Cost** | `~0.000 FPS` (at 30 FPS baseline) | Main loop remains locked at 30 FPS |
| **Memory Footprint** | `5 x prediction tuples` (`< 1 KB`) | Negligible edge RAM footprint |

---

## 4. Learned Policies (Current Run)

- **Bandit Decisions / Rewards**: Cat=`9 / 3` | Witch=`0 / 0`

![RQ3 Contextual Bandit Q-Values](figures/20261203_220805/rq3_bandit_qvalues.png)


---

## 5. User-Reported Incidents (This Run)

_No incidents reported in this run._
