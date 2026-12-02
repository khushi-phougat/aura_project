# AURA: Full Adversarial Robustness & System Evaluation Report
**Generated on**: 2026-12-02 21:59:43  
**Classes Evaluated (11)**: `closed_fist, open_palm, point_back, point_down, point_front, point_left, point_right, point_up, thumbs_down, thumbs_up, whatareyoudoing` (2334 total images, evaluated on 120 samples on CPU)

---

## 1. Executive Summary (Offline Dataset Benchmark + Live Logs)
- **Clean Gesture CNN Accuracy**: **97.5%**
- **RQ1 (FGSM vs. PGD at ε = 0.10)**: FGSM drops accuracy to **2.5%**, while 7-step PGD drops accuracy to **0.0%**.
- **RQ2 (Temporal Defense Recovery)**: 5-frame consensus smoothing recovers FGSM accuracy to **4.0%** and PGD accuracy to **1.3%**.
- **RQ4 (Real-Time Overhead)**: Mean defense latency is **`0.0035 ms`** per frame (`< 5.0 ms` real-time budget).

---

## 2. RQ1: Attack Effectiveness (Clean vs. FGSM vs. PGD)

| Epsilon (ε) | Clean Accuracy | FGSM (Goodfellow 2015) | PGD-7 (Madry 2018) |
| :---: | :---: | :---: | :---: |
| `0.01` | 97.5% | 80.8% | 78.3% |
| `0.03` | 97.5% | 16.7% | 2.5% |
| `0.05` | 97.5% | 5.0% | 0.0% |
| `0.10` | 97.5% | 2.5% | 0.0% |
| `0.15` | 97.5% | 1.7% | 0.0% |
| `0.20` | 97.5% | 0.0% | 0.0% |
| `0.25` | 97.5% | 0.0% | 0.0% |

![RQ1 Accuracy vs Epsilon](figures/rq1_accuracy_vs_epsilon.png)

---

## 3. RQ2: Temporal Consensus Defense Recovery

| Attack (ε = 0.10) | Attack-Only | Attack + Temporal Defense (N=5) |
| :--- | :---: | :---: |
| **FGSM** | 2.5% | **4.0%** |
| **PGD-7** | 0.0% | **1.3%** |

![RQ2 Temporal Defense Recovery](figures/rq2_defense_recovery.png)

---

## 4. RQ3: Contextual Bandit Learned Policy

### Cat Learned Policy
![RQ3 Cat Contextual Bandit Q-Values](figures/rq3_bandit_qvalues.png)

### Witch Learned Policy
![RQ3 Witch Contextual Bandit Q-Values](figures/rq3_witch_bandit_qvalues.png)


---

## 5. Multi-Agent Mood & Learning Contagion (Cat ↔ Witch)

When one companion receives feedback on its half of the screen, a coupling factor $\alpha = 0.25$ transfers dampened mood/reward spillover to the other companion's bandit policy:

| Condition | Witch $\Delta Q$ (50 Cat Rewards) | Final Witch $Q$ |
| :--- | :---: | :---: |
| **Isolated ($\alpha = 0.0$)** | `+0.000` | `0.200` |
| **Contagion ($\alpha = 0.25$)** | **`+0.050`** | **`0.250`** |

![Multi-Agent Mood Contagion](figures/mood_contagion.png)

---

## 5. Natural Perturbations Sweep (Severity 1–5)

| Severity | Gaussian Noise | Gaussian Blur | Brightness Shift |
| :---: | :---: | :---: | :---: |
| Level 1 | 95.0% | 87.5% | 82.5% |
| Level 2 | 90.0% | 85.0% | 45.0% |
| Level 3 | 81.7% | 79.2% | 8.3% |
| Level 4 | 60.8% | 75.0% | 3.3% |
| Level 5 | 50.0% | 70.8% | 3.3% |

![Natural Perturbations Sweep](figures/natural_perturbations_sweep.png)

---

## 6. RQ4: Computational Overhead
- **Mean Defense Latency**: `0.0035 ms`
- **Memory Footprint**: 5-frame prediction deque (`< 1 KB`)
- **Execution Device**: CPU (`torch.device("cpu")`)

---

## Live Session Telemetry (Current Run)

- **Session Snapshot**: 2026-12-02 21:59:33 | **FPS**: `19.8`
- **Attack**: `PGD` (Active: `True`, ε=`0.06`)
- **Temporal Defense**: Active=`False` | Attacked Acc=`0.0%` | Defended Acc=`0.0%` | Blocked=`0`
- **Bandit Decisions / Rewards**: Cat=`41 / 12` | Witch=`39 / 12`
- **Speech Mode**: `Online`

---

## User-Reported Incidents & Failure Log

| Timestamp | Mode | Category & Issue | Expected vs Actual | Note |
| :--- | :--- | :--- | :--- | :--- |
| 2026-11-30 21:12:08 | Normal (None ε=0.0) | - -> - | `-` vs `-` | wrong gesture detected |
| 2026-11-30 21:12:28 | Normal (None ε=0.0) | - -> - | `-` vs `-` | mood contagion |
| 2026-11-30 21:12:54 | Normal (None ε=0.0) | - -> - | `-` vs `-` | wrong gesture |
| 2026-11-30 21:19:18 | Normal (None ε=0.0) | Gesture Recognition -> Misclassified | `-` vs `-` | (no note) |
| 2026-12-02 21:59:07 | Attack Only (PGD ε=0.06) | Gesture Recognition -> Misclassified | `move down` vs `NONE` | missclassified as thumbs down |

![User-Reported Failure Breakdown](figures/incident_breakdown.png)

---

## 8. Summary of All Evaluation Runs

| Timestamp | Report File | Clean | FGSM (ε=0.10) | PGD-7 (ε=0.10) | Defense (FGSM / PGD) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 2026-12-02 21:59:43 | **Session Start**: 2026-12-02 21:57:21 | **Live FPS**: `19.8` | **Speech**: `Online` | [aura_robustness_report_20261202_215943.md](aura_robustness_report_20261202_215943.md) | - | - | - | - / - |
| 2026-12-02 21:42:34 | [aura_robustness_report_20261202_214234.md](aura_robustness_report_20261202_214234.md) | - | - | - | - / - |
| 2026-12-02 21:38:10 | [aura_robustness_report_20261202_213810.md](aura_robustness_report_20261202_213810.md) | 97.5% | 2.5% | 0.0% | 4.0% / 1.3% |
| 2026-12-02 21:34:30 | [aura_robustness_report_20261202_213430.md](aura_robustness_report_20261202_213430.md) | 97.5% | 2.5% | 0.0% | 4.0% / 1.3% |
| 2026-12-02 21:32:26 | [aura_robustness_report_20261202_213227.md](aura_robustness_report_20261202_213227.md) | 97.5% | 2.5% | 0.0% | 4.0% / 1.3% |
| 2026-11-30 21:13:09 | [aura_robustness_report_20261130_211309.md](aura_robustness_report_20261130_211309.md) | 97.5% | 2.5% | 0.0% | 4.0% / 1.3% |
| 2026-11-30 20:45:09 | [aura_robustness_report_20261130_204509.md](aura_robustness_report_20261130_204509.md) | 97.5% | 2.5% | 0.0% | 4.0% / 1.3% |
