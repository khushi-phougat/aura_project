# AURA: Autonomous Companion Pet System

**AURA** is an interactive, vision-driven autonomous desktop companion pet. It blends real-time computer vision, affective computing, and reinforcement learning to perceive user gestures and facial emotions, autonomously decide how to react, and learn user preferences over time.

---

## 🌟 Key Features

### 1. Vision & Gesture Recognition
- **Hand Tracking & Gesture Controls (MediaPipe)**:
  - ✋ **Open Palm**: Summons / spawns the pet into the scene.
  - ✊ **Closed Fist**: Dismisses the pet (plays dead, then gracefully fades out).
  - 👍 **Thumbs Up**: Positive reinforcement (`+1` reward) triggering a happy celebration bounce.
  - 👎 **Thumbs Down**: Negative reinforcement (`-1` penalty) triggering a hurt reaction.
- **Facial Emotion Recognition (MediaPipe FaceLandmarker & Blendshapes)**:
  - Continuously monitors facial expressions in real-time, categorizing user affect into states such as `happy`, `sad`, `fearful`, `neutral`, and `surprised`.

### 2. Autonomous Cognition & Learning
- **Contextual Bandit Policy**:
  - Dynamically selects pet actions (`idle`, `walk`, `run`, `jump_fall`, `slide`, `perch`, `hide`) conditioned on the detected facial context.
  - Uses an $\epsilon$-greedy exploration-exploitation strategy.
  - Persists learned Q-value weights across sessions in `data/bandit_policy.json`.
- **Emotion State Machine & Duration System**:
  - Handles 4.0-second emotion display duration, cooldown periods, and smooth fade transitions.
  - Coordinates action-priority rules: moving locomotion preserves trajectory with emotive color tints (yellow = happy, blue = sad, red = fearful), while stationary states show full reactive animations.
- **Mesa Agent-Based Architecture**:
  - Multi-agent foundation modeling state updates, environmental constraints, and interaction loops.

### 3. Rich Multimodal Head-Up Display (HUD)
- **Cinematic Letterbox Layout (1280x720)**:
  - **Left Sidebar (250px)**: Multimodal Chat Box displaying speech history, dialog bubbles, and user input.
  - **Center Viewport**: Real-time camera feed with face tracking brackets, emotion overlays, and animated sprite rendering.
  - **Right Sidebar (250px)**: Brain Box telemetry inspector visualizing current facial expressions, bandit action choices, and real-time Q-value charts.
  - **Bottom Status Bar**: System state, FPS, feedback triggers, and autonomous mode status.

---

## 📁 Project Structure

```text
aura_project/
├── assets/                 # Sprite sheets, audio, and visual assets
├── configs/                # Configuration YAML files
├── data/                   # Persisted bandit policies & runtime data
│   └── bandit_policy.json
├── models/                 # MediaPipe task models (gestures, face landmarker)
├── scripts/
│   └── benchmark_rq4.py    # Latency, FPS, and perception benchmarks
├── src/
│   ├── starter_pet.py      # Main application entry point & run loop
│   ├── brain_box.py        # Brain HUD telemetry component
│   ├── chat_box.py         # Multimodal conversation & chat interface
│   ├── contextual_bandit.py# Contextual Bandit RL engine
│   ├── emotion_system.py   # Emotion duration state machine & priority system
│   ├── face_expression.py  # Face blendshape & emotion recognizer
│   ├── mesa_pet_agent.py   # Mesa-based autonomous pet agent
│   └── pet_animator.py     # Sprite sheet animation & rendering pipeline
├── config.py               # Global display & capture settings
├── requirements.txt        # Python package dependencies
└── README.md
```

---

## 🚀 Getting Started

### 1. Prerequisites & Virtual Environment

Ensure you have Python 3.10+ installed.

```powershell
# Clone the repository and navigate into the project directory:
cd aura_project

# Activate the virtual environment:
.\.venv\Scripts\Activate.ps1

# (Optional) Install / verify dependencies:
pip install -r requirements.txt
```

### 2. Run the Main Application

Launch the full interactive pet system:

```powershell
python src/starter_pet.py
```

### 3. Controls & Interactions

| Input | Action / Purpose |
|---|---|
| ✋ **Open Palm** | Summon / spawn pet onto wrist/screen |
| ✊ **Closed Fist** | Dismiss pet (pet plays dead and disappears) |
| 👍 **Thumbs Up** | Positive reinforcement (`+1` reward) |
| 👎 **Thumbs Down** | Negative reinforcement (`-1` penalty) |
| `Space` / `Backspace` | Backup keyboard reward (`+1`) / punish (`-1`) |
| `q` | Quit application |

---

## 🧪 Testing & Benchmarks

Run individual test suites to test isolated components:

```powershell
# Test Brain Box telemetry rendering
python test_brain_box.py

# Test Chat Box interface
python test_letterbox_chat.py

# Test emotion durations & state transitions
python test_emotion_system.py

# Test sprite animations & frame transitions
python test_direct_animations.py

# Run benchmark evaluation
python scripts/benchmark_rq4.py
```

---

## 🔧 Troubleshooting

- **No Camera / Black Viewport**:
  - Update `CAMERA_INDEX` in [config.py](file:///c:/Users/Khushi/Code/aura_project/config.py) (e.g., toggle between `0` and `1`).
  - Verify other apps (Zoom, Teams, Discord) aren't locking your webcam.
- **Low FPS / Stuttering**:
  - Perception resolution is downscaled by default (`PROCESS_WIDTH = 480`) to ensure 30+ FPS.
  - Close intensive background applications or adjust `SMOOTHING` in [config.py](file:///c:/Users/Khushi/Code/aura_project/config.py).
