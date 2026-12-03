# AURA Adversarial Robustness & Current Run Report
**Generated on**: 2026-12-03 10:05:49 | **Session Start**: 2026-12-03 10:03:08 | **Live FPS**: `27.2` | **Speech**: `Online`

---

## 1. Experimental Parameters (Current Run)

| Parameter | Configuration | Notes |
| :--- | :--- | :--- |
| **Attack Mode / Budget ($\epsilon$)** | `PGD` (`ε = 0.187`) | Active: `True` |
| **Defense Mechanism** | Recency-Weighted 5-Frame Consensus | Active: `True` |
| **Target Perception Model** | MediaPipe + Custom 11-Class CNN | Cat & Witch Dual-Companion |
| **Downscale Frame Dimensions** | 320 $\times$ 240 (RGB) | Low-latency edge inference |

---

## 2. Empirical Robustness Results (Current Run)

| Metric | Attack-Only (No Defense) | Attack + Temporal Defense | Empirical Difference ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Gesture Recognition Accuracy** | **98.0%** | **81.5%** | **-16.5%** |
| **Sampled Attack Frames Tested** | 0 frames | 0 frames | — |
| **Correct Classifications** | 0 frames | 0 frames | +0 frames |
| **Adversarial Exploitations Blocked** | — | **3 attacks** | Recovered true user intention |

---

## 3. Computational Overhead & Real-Time Viability

| Performance Metric | Measured Value | Real-Time Feasibility Threshold |
| :--- | :---: | :---: |
| **Mean Defense Latency** | `0.0139 ms` | `< 5.0 ms` (Real-time feasible) |
| **Effective Frame-Rate Cost** | `~0.000 FPS` (at 30 FPS baseline) | Main loop remains locked at 30 FPS |
| **Memory Footprint** | `5 x prediction tuples` (`< 1 KB`) | Negligible edge RAM footprint |

---

## 4. Learned Policies (Current Run)

- **Bandit Decisions / Rewards**: Cat=`39 / 4` | Witch=`34 / 4`

### Cat Learned Policy
![RQ3 Cat Contextual Bandit Q-Values](figures/20261203_100549/rq3_bandit_qvalues.png)

### Witch Learned Policy
![RQ3 Witch Contextual Bandit Q-Values](figures/20261203_100549/rq3_witch_bandit_qvalues.png)


---

## 5. User-Reported Incidents (This Run)

_No incidents reported in this run._
