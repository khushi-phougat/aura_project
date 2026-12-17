# Adversarial Robustness Analysis of User-Responsive Agents

**Author:** Khushi Phougat

---

## Abstract
Most computer-vision models are trained and tested on clean, well-lit datasets, but real-world webcam feeds look very different—lighting drops, cameras blur, and sensor noise creeps in. In this paper, we present **AURA**, a real-time desktop companion agent that adapts to live webcam input instead of relying on fixed, hard-coded rules. The agent uses MediaPipe facial blendshapes and a live NumPy CNN to perceive the user. An $\epsilon$-greedy Contextual Multi-Armed Bandit then learns which actions the user prefers based on their emotional state and hand gestures. To test how well this holds up outside ideal conditions, AURA lets us inject both real-world camera degradations (low light, blur, Gaussian noise) and gradient-based transfer attacks (FGSM and PGD crafted on a PyTorch surrogate CNN, since the live NumPy CNN has no gradients) live on the video stream, paired with a 5-frame temporal consensus filter and spatial median denoising. In our offline white-box evaluation on the PyTorch surrogate CNN alone, adversarial perturbations severely degrade single-frame gesture accuracy (97.5% [95% Wilson CI: 92.9–99.1%] in-distribution clean accuracy → 2.5% [0.9–7.1%] under FGSM at $\epsilon = 0.10$). In a simulated 30% frame-jitter test, our 5-frame temporal consensus filter cuts transient prediction flips by 75.3% (158 → 39 flips over 300 frames) with 0.0053 ms voting overhead (0.054 ms including median denoising). The filter adds negligible overhead; the full live pipeline runs at ~20–30 FPS on an Intel Core i5-12450HX CPU with 16 GB RAM.

---

## I. Introduction
Interactive vision-based agents—such as desktop companions, assistive tools, and social robots—depend on live webcam input to read user expressions and hand gestures. While modern neural networks perform well on clean benchmarks, they often struggle in everyday environments with dim lighting, motion blur, sensor noise, or adversarial perturbations.

We built **AURA**, a real-time desktop companion testbed that combines MediaPipe perception, a live NumPy CNN, and an $\epsilon$-greedy Contextual Multi-Armed Bandit so the agent can adapt to a user on the fly. Instead of testing robustness only on static image folders, AURA lets us toggle gradient-based attacks (**FGSM** and **PGD**) and real-world camera conditions (`LOW_LIGHT`, `BLUR`, `GAUSSIAN_NOISE`) directly on the live feed, alongside a **5-frame temporal consensus filter** with median denoising.

In this work, we focus on four research questions:
- **RQ1 (Surrogate Adversarial Vulnerability):** How much do white-box single-step (**FGSM**) and iterative (**PGD-7**) $L_\infty$ perturbations reduce gesture recognition accuracy on the PyTorch surrogate CNN across $\epsilon \in [0.01, 0.25]$?
- **RQ2 (Jitter Suppression):** Can a **5-frame temporal consensus filter** with spatial median denoising reduce transient frame-to-frame prediction jitter under simulated frame-level jitter?
- **RQ3 (Feedback Sensitivity):** How sensitive is an $\epsilon$-greedy **Contextual Multi-Armed Bandit** to corrupted `+1` / `-1` user feedback?
- **RQ4 (Defense Overhead & Frame Rate):** What is the computational latency of the temporal defense and the overall frame rate on standard CPU hardware?

---

## II. Related Work

### A. Adversarial Attacks on Visual Perception
Neural networks are known to be sensitive to small, carefully crafted pixel changes that cause wrong predictions. Goodfellow et al. (2015) introduced the **Fast Gradient Sign Method (FGSM)**, which perturbs pixels in a single step along the sign of the loss gradient. Madry et al. (2018) extended this to **Projected Gradient Descent (PGD)**, taking multiple smaller steps and projecting back into an $\epsilon$-ball to create a stronger adversary. Most studies test these attacks on static image datasets; here, we also observe how they behave inside a live webcam loop.

### B. Lightweight & Temporal Defenses
Heavier defenses like adversarial training or randomized smoothing are often computationally costly for real-time CPU apps (Madry et al., 2018; Cohen et al., 2019). In live video, however, adversarial noise often causes predictions to flicker from frame to frame. Combining simple spatial denoising (median filtering—used here for denoising rather than detection, unlike feature squeezing by Xu et al., 2018) with temporal consensus voting over a short window gives a fast, training-free way to smooth out those glitches.

### C. Adaptive User-Responsive Agents
Many interactive agents use **MediaPipe** (Lugaresi et al., 2019) to extract hand landmarks and facial blendshapes in real time. Instead of writing rigid `if/else` behavior rules, **Contextual Multi-Armed Bandits** (Li et al., 2010) let an agent learn which actions a user prefers in different emotional states using simple `+1` / `-1` feedback.

---

## III. System Architecture & Methodology
AURA runs on live `640×480` webcam frames (downscaled to `320×240` for fast tracking) and renders a **Pygame** interface with a Brain Box telemetry panel and a Chat Box.

### A. Multimodal Perception (Gestures & Facial Expressions)
- **Hand Gesture Recognition:** MediaPipe `HandLandmarker` detects 21 hand keypoints per frame. We crop the hand region from the full `640×480` RGB frame, resize it to `64×64`, and classify it with a custom **2-layer NumPy CNN** (`Conv(8, 3×3) + ReLU + MaxPool` → `Conv(16, 3×3) + ReLU + MaxPool` → `Dense`), using MediaPipe's `GestureRecognizer` and geometric rules as fallbacks for core commands (`OPEN_PALM`, `FIST`, `THUMBS_UP`, `THUMBS_DOWN`).
- **Facial Emotion Recognition:** MediaPipe `FaceLandmarker` extracts 52 facial blendshapes to score `happy`, `sad`, `surprised`, and `fearful` against a `0.30` threshold (falling back to `neutral`).

### B. Contextual Multi-Armed Bandit
Every `3.2` seconds, the Cat agent reads the user's current emotion $c \in \{\text{happy, sad, surprised, fearful, neutral}\}$ and picks an action $a \in \{\text{idle, walk, run, jump\_fall, slide}\}$ using an $\epsilon$-greedy policy ($\epsilon = 0.15$). User feedback (`THUMBS_UP` = `+1`, `THUMBS_DOWN` = `-1`) updates the Q-table via a $1/N$ sample-average rule with an initial pseudo-count prior $N_0 = 2$ (at $Q_0 = 0.200$), $Q(c,a) \leftarrow Q(c,a) + \frac{1}{N(c,a)}(r - Q(c,a))$, and persists the learned policy across sessions.

### C. Adversarial & Environmental Perturbation Engine
- **Adversarial Attacks (PyTorch Surrogate):** Since our live two-conv-layer NumPy CNN does not support automatic differentiation, we use a three-conv-layer PyTorch CNN (`16 → 32 → 64` filters, `3×3` kernels, `64×64` RGB input) trained on the same gesture dataset (using identical `64×64` crops, `[0, 1]` normalization, and 11-class label set) as a surrogate model to compute pixel gradients. **FGSM** (`[F]`) operates on `[0, 1]`-normalized `64×64` RGB inputs (so $\epsilon = 0.03$ corresponds to $\approx 7.65 / 255$ in `uint8` pixel units) and applies $x_{\text{adv}} = \text{clamp}(x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L}), 0, 1)$ in one step; **PGD** (`[P]`) runs 5 steps ($\alpha = \epsilon / 3$, untargeted, single random start in $[-\epsilon, +\epsilon]$) with $L_\infty$ projection (`clamp(x_adv - x, -ε, +ε)`) and 4-frame caching in the live loop to keep the UI responsive, and 7 uncached steps (`PGD-7`, same $\alpha$ and random start) for offline worst-case testing.
- **Real-World Environmental Perturbations (`[N]`):** Toggles `LOW_LIGHT` (`0.4×` brightness), `BLUR` (`9×9` Gaussian blur), and `GAUSSIAN_NOISE` ($\sigma = 22$) directly on the live feed.

### D. Temporal Consensus Filter (`[D]`) & Incident Logging (`[B]`)
When enabled, perturbed frames pass through a `3×3` **median denoiser** (`denoise_frame()`) and a **5-frame temporal consensus filter** (`TemporalSmoothingDefense`) to suppress transient prediction flips. A 4-step incident logger (`[B]`) lets us record real-world failures (`Normal`, `Attack Only`, `Attack + Defense`) during live sessions.

---

## IV. Experimental Setup & Results
Offline evaluations were run on CPU using our three-conv-layer PyTorch surrogate CNN on 120 images randomly sampled from our single-user 2,334-image dataset (overlapping with training, so clean accuracy reflects in-distribution performance).

### A. RQ1: Adversarial Vulnerability (FGSM vs. PGD-7)
Across $\epsilon \in [0.01, 0.25]$ ($n = 120$, 95% Wilson CIs), clean accuracy is **97.5%** `[92.9–99.1%]`. Under white-box **FGSM**, accuracy drops from **80.8%** `[72.9–86.9%]` at $\epsilon = 0.01$ to **16.7%** `[11.1–24.3%]` at $\epsilon = 0.03$, **2.5%** `[0.9–7.1%]` at $\epsilon = 0.10$, and **0.0%** `[0.0–3.1%]` for $\epsilon \ge 0.20$. Under **PGD-7**, accuracy falls to **2.5%** `[0.9–7.1%]` at $\epsilon = 0.03$ and **0.0%** `[0.0–3.1%]` for all $\epsilon \ge 0.05$ (Fig. 1).

![Fig. 1: White-box FGSM vs. PGD-7 accuracy on the 11-class PyTorch surrogate CNN (n = 120, ε ∈ [0.01, 0.25]); both attacks collapse accuracy below 3% by ε = 0.10.](figures/rq1_accuracy_vs_epsilon.png)

### B. RQ2: Temporal Consensus Jitter Suppression
At $\epsilon = 0.10$, the **5-frame temporal consensus filter** (`N = 5`) achieves a voted accuracy of **4.0% (6/150)** under FGSM and **1.3% (2/150)** under PGD-7 over `n = 150` simulated rolling 5-frame windows, which illustrates the static-case limitation: temporal voting cannot rescue an image that is misclassified identically on every frame. Our main finding for RQ2 is **prediction flip-rate reduction** in continuous streams under simulated 30% frame-level jitter across 300 frames, where we compared window sizes $N \in \{3, 5, 7\}$: raw predictions flipped **158 times** (`52.7 / 100 frames`), while $N=3$ cut flips to **79** (`26.3 / 100f`, 2-frame switch delay), $N=5$ cut flips to **39** (`13.0 / 100f`, 3-frame switch delay, ~100–150 ms at 20–30 FPS—a **75.3% jitter reduction**), and $N=7$ cut flips to **19** (`6.3 / 100f`, 4-frame switch delay). Overall, $N=5$ gave the best trade-off between stability and responsiveness.

### C. Natural Perturbations Sweep
Sweeping Gaussian noise ($\sigma \in \{0.02, 0.05, 0.08, 0.12, 0.18\}$ on `[0, 1]`-normalized pixels), Gaussian blur (kernel $k \in \{3, 5, 7, 9, 11\}$), and additive brightening shifts ($+\Delta$, $\Delta \in \{0.05, 0.10, 0.18, 0.25, 0.35\}$ clipped to `[0, 1]`, distinct from the live `0.4×` multiplicative `LOW_LIGHT` darkening) across 5 severity levels (`n = 120` images on the 11-class PyTorch surrogate CNN, Fig. 2) shows varying degrees of degradation as severity grows, with extreme brightness shifts causing the sharpest decline:

| Severity | Gaussian Noise | Gaussian Blur | Brightness Shift |
| :--- | :---: | :---: | :---: |
| Level 1 | 95.0% [89.5–97.7%] | 87.5% [80.4–92.3%] | 82.5% [74.7–88.3%] |
| Level 5 | 52.5% [43.6–61.2%] | 70.8% [62.2–78.2%] | 3.3% [1.3–8.3%] |

Even at Level 1, the brightness shift already alters global pixel intensity enough to drop accuracy to 82.5% (from 97.5% clean), and at Level 5 (`3.3%`, `4/120`) it falls below 11-class random chance (~9.1%), indicating that extreme brightening (`+0.35`) collapses predictions onto a single class. Note that this offline CNN sweep differs from our live webcam behavior (Section V, item 3), where MediaPipe's hand-landmark cropping and fallbacks helped distinct gestures survive blur and noise while similar gestures and facial expressions still degraded.

![Fig. 2: Natural perturbation sweep on the 11-class PyTorch surrogate CNN (n = 120) across 5 severity levels of Gaussian noise, blur, and additive brightening; extreme brightening (+0.35) causes single-class collapse (3.3%).](figures/natural_perturbations_sweep.png)

### D. RQ3: Contextual Bandit Feedback Sensitivity
Live `+1` / `-1` feedback updates the Cat's Q-table, learning clear emotion-based preferences—for example, in our saved live session policy, `happy` moves toward `jump_fall` ($Q = +0.80$), while `sad` moves toward `idle` ($Q = +0.50$). In an exploratory check across **20 random seeds** of 30 updates starting from an initial Q-value of `0.200`, deterministic clean `+1.0` feedback yields `0.950 ± 0.000`, whereas **20% corrupted feedback** (simulating `THUMBS_UP → -1` flips) reduces `Q(happy, jump_fall)` to **`0.581 ± 0.152`** due to the `1/N` sample-average update over a short 30-update horizon—still above the `0.200` initial baseline, but noticeably attenuated.

### E. RQ4: Defense Overhead & Frame Rate
The 5-frame voting filter alone adds **`0.0053 ms`** per frame, and combined with `3×3` median denoising (`denoise_frame()` on `320×240` RGB frames) adds **`0.054 ms`** per frame (well under a `5.0 ms` real-time budget), keeping the full live webcam pipeline interactive at ~20–30 FPS on an Intel Core i5-12450HX CPU with 16 GB RAM (occasionally dipping to ~15–16 FPS under full-frame Gaussian blur). Notably, without 4-frame perturbation caching (which trades fresh per-frame gradient optimality for UI responsiveness), live PGD-5 initially dropped the loop to 4–5 FPS before caching restored interactive speed.

---

## V. Failure Modes in Unconstrained Environments & Discussion
Live testing uncovered several practical failure modes that do not show up in clean offline benchmarks:

1. **Low-Light Landmark Topology Errors:** Under dark or `LOW_LIGHT` conditions, MediaPipe's `HandLandmarker` often still detects a hand box, but the 21-keypoint skeleton frequently mixes up which part of the hand is which (e.g., swapping finger joints), leading to wrong gesture predictions even when the hand is found.
2. **Background Texture & Clothing False Positives:** In real rooms, the custom CNN can be fooled by **folds in clothing, shawls, or embossed fabric patterns** that look like finger contours when they fall inside the hand crop.
3. **Similar-Gesture Confusion & Facial Expression Sensitivity under Blur/Noise:** During live `[N]` `BLUR` and `GAUSSIAN_NOISE`, distinct gestures (like `OPEN_PALM`) mostly held up, but **visually similar gestures** (`FIST` vs. `THUMBS_UP`/`THUMBS_DOWN`) still got confused, and **facial expression detection** degraded noticeably because subtle blendshape cues wash out more easily than hand silhouettes.
4. **Transferability & Post-Hoc Defense Limits:** Because live inference uses a NumPy CNN while gradients come from a PyTorch surrogate, live attacks act as black-box transfer attacks, which are expected to be weaker than the white-box surrogate drops in RQ1 (not directly measured end-to-end here).

---

## VI. Conclusion & Future Work
We built **AURA**, a real-time desktop companion testbed for studying how user-responsive agents behave under adversarial and real-world camera noise on a standard CPU. Combining MediaPipe perception, a live NumPy CNN, an $\epsilon$-greedy Contextual Bandit, live FGSM/PGD and environmental perturbations, and a 5-frame temporal consensus filter, our results show where single-frame vision models break and how lightweight temporal filtering helps stabilize live streams in simulation. Because our evaluation uses a single-user, in-distribution dataset overlapping with training, broader cross-user generalization remains to be tested.

In future work, we plan to evaluate on held-out multi-user/session splits with class-balanced sampling and confusion matrices, and to build an always-on, screen-resident agent that is resilient to all of the failure modes identified here—combining **adversarial training**, **background-augmented crops** (including clothing/fabric distractors), and low-light histogram equalization—so that real-world deployments in **personal companionship, elderly care, and assistive interfaces** can run reliably without perception failures. We also plan to explore web-based deployment via WebRTC/FastAPI.

---

## References
1. I. J. Goodfellow, J. Shlens, and C. Szegedy, "Explaining and Harnessing Adversarial Examples," *International Conference on Learning Representations (ICLR)*, 2015.
2. A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu, "Towards Deep Learning Models Resistant to Adversarial Attacks," *International Conference on Learning Representations (ICLR)*, 2018.
3. C. Lugaresi et al., "MediaPipe: A Framework for Building Perception Pipelines," *arXiv preprint arXiv:1906.08172*, 2019.
4. L. Li, W. Chu, J. Langford, and R. E. Schapire, "A Contextual-Bandit Approach to Personalized News Article Recommendation," *Proceedings of the 19th International Conference on World Wide Web (WWW)*, 2010.
5. J. M. Cohen, E. Rosenfeld, and J. Z. Kolter, "Certified Adversarial Robustness via Randomized Smoothing," *International Conference on Machine Learning (ICML)*, 2019.
6. W. Xu, D. Evans, and Y. Qi, "Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks," *Network and Distributed System Security Symposium (NDSS)*, 2018.
