# AURA Adversarial Robustness & Current Run Report
**Generated on**: 2026-12-03 21:55:57 | **Session Start**: 2026-12-03 21:51:49 | **Live FPS**: `28.6` | **Speech**: `Online`

---

## 1. Experimental Parameters (Current Run)

| Parameter | Configuration | Notes |
| :--- | :--- | :--- |
| **Attack Mode / Budget ($\epsilon$)** | `FGSM` (`ε = 0.25`) | Active: `True` |
| **Defense Mechanism** | Recency-Weighted 5-Frame Consensus | Active: `False` |
| **Target Perception Model** | MediaPipe + Custom 11-Class CNN | Cat & Witch Dual-Companion |
| **Downscale Frame Dimensions** | 320 $\times$ 240 (RGB) | Low-latency edge inference |

---

## 2. Empirical Robustness Results (Current Run)

| Metric | Attack-Only (No Defense) | Attack + Temporal Defense | Empirical Difference ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Gesture Recognition Accuracy** | **98.3%** | **87.3%** | **-11.0%** |
| **Sampled Attack Frames Tested** | 0 frames | 0 frames | — |
| **Correct Classifications** | 0 frames | 0 frames | +0 frames |
| **Adversarial Exploitations Blocked** | — | **2 attacks** | Recovered true user intention |

---

## 3. Computational Overhead & Real-Time Viability

| Performance Metric | Measured Value | Real-Time Feasibility Threshold |
| :--- | :---: | :---: |
| **Mean Defense Latency** | `0.0128 ms` | `< 5.0 ms` (Real-time feasible) |
| **Effective Frame-Rate Cost** | `~0.000 FPS` (at 30 FPS baseline) | Main loop remains locked at 30 FPS |
| **Memory Footprint** | `5 x prediction tuples` (`< 1 KB`) | Negligible edge RAM footprint |

---

## 4. Learned Policies (Current Run)

- **Bandit Decisions / Rewards**: Cat=`67 / 17` | Witch=`0 / 0`

![RQ3 Contextual Bandit Q-Values](figures/20261203_215557/rq3_bandit_qvalues.png)


---

## 5. User-Reported Incidents (This Run)

_No incidents reported in this run._
