# AURA: Autonomous Companion Pet System
*(Adversarial Robustness Analysis of User-Responsive Agents)*

**AURA** is an interactive, vision-driven autonomous desktop companion pet. It unifies real-time computer vision, affective computing, reinforcement learning, and adversarial machine learning into a 30 FPS closed-loop interactive desktop experience.

The system studies how live perception models (hand tracking, gesture recognition, facial expression analysis) behave when subjected to adversarial perturbations (FGSM) in real time, how those perturbations degrade autonomous decision-making policies, and how lightweight temporal smoothing defenses can restore stability and autonomy.

---

## 🌟 Key Features

### 1. Vision & Gesture Recognition
- **Hand Tracking & Gesture Controls (MediaPipe)**:
  - ✋ **Open Palm**: Summons / spawns the pet into the scene.
  - ✊ **Closed Fist**: Dismisses the pet (plays dead, then gracefully fades out).
  - 👍 **Thumbs Up**: Positive reinforcement (`+1` reward) triggering a happy celebration bounce.
  - 👎 **Thumbs Down**: Negative reinforcement (`-1` penalty) triggering a hurt reaction.
  - 😕 **What Are You Doing (`whatareyoudoing`)**: Triggers a confused reaction (`itch` animation + purple tint).
- **Custom Self-Trained Gesture CNN (`scripts/collect_gesture_data.py`, `scripts/train_gesture_cnn.py`)**:
  - Auto-crops hand regions via MediaPipe `HandLandmarker`, collects 5-FPS labeled samples into `data/gestures/`, and trains a 2-layer NumPy CNN (`models/gesture_cnn.npz`).
- **Facial Emotion Recognition (MediaPipe FaceLandmarker with Blendshapes)**:
  - Continuously monitors facial muscle blendshapes in real time, classifying affect into `happy`, `sad`, `fearful`, `neutral`, and `surprised`.

### 2. Autonomous Cognition & Learning
- **Contextual Multi-Armed Bandit**:
  - Dynamically selects companion behaviors (`idle`, `walk`, `run`, `jump_fall`, `slide`) conditioned on the user's detected facial emotion context.
  - Employs an $\epsilon$-greedy exploration-exploitation strategy with incremental sample-average Q-learning updates.
  - Persists learned Q-value weights across sessions in `data/bandit_policy.json`.
- **Emotion State Machine & Priority System**:
  - Enforces a 4.0-second emotion duration, cooldown periods, and smooth fade transitions.
  - Coordinates action-priority rules: moving actions maintain trajectory with emotive color tints (yellow = happy, blue = sad, red = fearful), while stationary states execute full reactive sprite animations.
- **Mesa Agent-Based Architecture**:
  - Structured on Mesa 3.x (`AuraPetAgent`) for agent lifecycle management and multi-agent extensibility.

### 3. Adversarial Robustness & Temporal Defense
- **Real-Time FGSM & PGD Adversarial Injection (`src/adversarial_attack.py`)**:
  - Injects live Fast Gradient Sign Method (`[F]`) or 5-step Projected Gradient Descent (`[P]`) noise directly into camera frames before gesture inference.
  - Interactive $\epsilon$ noise level adjustment ($0.01$ to $0.25$) via `[+]` / `[-]` or the on-screen slider.
  - Viewport pulses red and pet displays confusion/hurt animations when perception fails under attack.
- **Temporal Smoothing Consensus Defense (`src/temporal_defense.py`)**:
  - Implements a sliding-window consensus voting filter ($N = 5$) over recent frame predictions to reject transient adversarial flips.
  - Tracks defense metrics: latency overhead (sub-millisecond), FPS cost, and total attacks blocked.

### 4. Multimodal Dialogue & Letterbox HUD (1280×720)
- **Left Sidebar (240px - Chat Box & CatSpeechAI)**:
  - Threaded, non-blocking local speech engine that verbalizes the pet's rationale for decisions based on user emotion.
  - Multimodal conflict detection: compares typed sentiment with facial expression; flags semantic poisoning attempts if modalities contradict.
- **Center Viewport (720×540)**:
  - Camera feed with face bounding brackets, emotion tags, adversarial overlay borders, and 100×100 animated pet sprites.
  - **Live Cat Mind Thought Bubble (`💭`)**: Animated thought bubble floating directly above the cat sprite revealing its inner monologue, bandit reasoning, and attack/defense thoughts in real time.
- **Right Sidebar (250px - Brain Box Telemetry)**:
  - Displays real-time facial expression confidence, chosen bandit action, exploit vs. explore tag, live Q-value chart, defense toggle status, and timestamped event history.
- **Bottom Status Bar (60px)**:
  - Displays system status, FPS, attack/defense telemetry, and interaction guides.

---

## 📁 Project Structure

```text
aura_project/
├── assets/                 # Sprite sheets (idle, walk, run, jump, fall, hurt, slide, dead)
├── configs/                # Configuration YAML files
├── data/                   # Persisted bandit policies & runtime data
│   └── bandit_policy.json
├── models/                 # MediaPipe task models (gesture_recognizer, face_landmarker)
├── reports/                # Exported academic robustness evaluation reports
├── scripts/
│   ├── benchmark_rq4.py    # Latency, FPS, and perception benchmarks
│   ├── collect_gesture_data.py # Live webcam hand-crop gesture dataset collector
│   └── train_gesture_cnn.py    # Pure NumPy 2-layer CNN trainer
├── src/
│   ├── starter_pet.py      # Main application entry point & real-time loop
│   ├── adversarial_attack.py# Real-time FGSM adversarial perturbation module
│   ├── temporal_defense.py # Sliding-window temporal consensus defense
│   ├── brain_box.py        # Brain Box telemetry & explainability HUD
│   ├── chat_box.py         # Multimodal chat interface & conflict detector
│   ├── cat_speech_ai.py    # Threaded lightweight contextual dialogue generator
│   ├── cat_mind_llm.py     # Async Gemini/Groq + local template thought & speech engine
│   ├── contextual_bandit.py# Contextual Multi-Armed Bandit RL engine
│   ├── emotion_system.py   # Emotion duration state machine & priority system
│   ├── face_expression.py  # Face blendshape & emotion recognizer
│   ├── mesa_pet_agent.py   # Mesa 3.x companion agent model
│   ├── pet_animator.py     # Frame-by-frame Cat sprite animator pipeline
│   ├── witch_animator.py   # 8-way directional Witch sprite animator pipeline
│   └── config.py           # Resolution, camera, and runtime settings
├── config.py               # Global root configuration
├── requirements.txt        # Python package dependencies
└── README.md
```

---

## 🚀 Getting Started

### 1. Prerequisites & Virtual Environment

Ensure you have Python 3.10+ installed.

```powershell
# Navigate into the project directory:
cd aura_project

# Activate the virtual environment:
.\.venv\Scripts\Activate.ps1

# Verify dependencies:
pip install -r requirements.txt
```

### 2. Run the Main Application

Launch the full interactive pet system:

```powershell
python src/starter_pet.py
```

### 3. Online Speech Setup (Optional)

Copy `.env.example` to `.env` and set either `GEMINI_API_KEY` or `GROQ_API_KEY`:
- **Green dot** in the Brain Box = online LLM speech active (with 5-response cache).
- **Yellow dot** = automatic offline fallback to local templates.

---

## 🎮 Controls & Interactions

### Hand Gestures (Webcam)
| Gesture | Action / Effect |
|---|---|
| ✋ **Open Palm** | Summon / spawn pet into scene |
| ✊ **Closed Fist** | Dismiss pet (pet plays dead then disappears) |
| 👍 **Thumbs Up** | Positive reinforcement (`+1` reward) & happy bounce |
| 👎 **Thumbs Down** | Negative reinforcement (`-1` penalty) & hurt reaction |

### Keyboard & HUD Controls
| Key / Input | Action / Purpose |
|---|---|
| `F` | Toggle FGSM adversarial attack ON / OFF |
| `D` | Toggle Temporal Smoothing Defense ON / OFF |
| `+` / `-` | Increase / decrease adversarial perturbation strength ($\epsilon$) |
| `T` | Open / close text Chat Box |
| `H` | Toggle Brain Box sidebar visibility |
| `R` | Reset learned Contextual Bandit policy |
| `E` | Export academic robustness evaluation report to `reports/` |
| `Space` / `Backspace` | Manual backup reward (`+1`) / punish (`-1`) |
| `Mouse Click` | Toggle defense button & drag $\epsilon$ slider directly on HUD |
| `Q` / `Esc` | Quit application |

---

## 🧪 Testing & Validation

Run isolated component test suites:

```powershell
# Test Brain Box telemetry rendering
python test_brain_box.py

# Test Chat Box & multimodal text interface
python test_letterbox_chat.py

# Test emotion duration state machine & priority transitions
python test_emotion_system.py

# Test sprite animation playback & frame cycling
python test_direct_animations.py

# Test CatSpeechAI response generator
python test_speech_ai.py

# Test FGSM attack generation
python test_adversarial.py

# Test temporal smoothing defense
python test_temporal_defense.py

# Run benchmark evaluation script (latency, throughput, FPS)
python scripts/benchmark_rq4.py
```

---

## 🔧 Troubleshooting

- **No Camera / Black Viewport**:
  - Update `CAMERA_INDEX` in [src/config.py](file:///c:/Users/Khushi/Code/aura_project/src/config.py) (e.g., switch between `0` and `1`).
  - Ensure other applications (Teams, Discord, Zoom) are not holding exclusive webcam locks.
- **Low FPS / Stuttering**:
  - MediaPipe runs on downscaled frames (`PROCESS_WIDTH = 480`) to guarantee $\ge$ 30 FPS.
  - If necessary, close heavy background apps or adjust `SMOOTHING` in [src/config.py](file:///c:/Users/Khushi/Code/aura_project/src/config.py).
