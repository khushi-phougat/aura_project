# AURA - Starter Kit (Week 1 Milestone)

Run with the virtual environment where all dependencies are installed:
```powershell
# Option 1: Directly using the virtual environment python:
.\.venv\Scripts\python.exe src/starter_pet.py

# Option 2: Activate the virtual environment first:
.\.venv\Scripts\Activate.ps1
python src/starter_pet.py
```

Controls:
    q  - quit

What you should see:
    - your webcam feed
    - a hand skeleton when your hand is visible
    - a pet creature sitting on your wrist, gliding smoothly
    - FPS in the corner

Week-1 exercise (do this yourself, no help):
    The script currently prints OPEN PALM / FIST based on curled fingers.
    Modify it so the pet only appears when you show an OPEN PALM,
    and disappears when you make a FIST. (Hint: an `if` around the pet draw.)

Troubleshooting:
    - Black window / no camera  -> change camera_index in configs/config.yaml to 1
    - Slow FPS                 -> already running at reduced resolution; close other apps
    - Webcam light on but black -> another app (Zoom/Teams) is holding the camera
