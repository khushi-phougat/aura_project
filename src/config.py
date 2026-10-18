"""
AURA Configuration Parameters.
Letterbox/cinematic layout and performance configuration.
"""

# Screen Dimensions
SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720

# Sidebars & Camera Box
# Left sidebar: 0 to 250 (Brain Box)
# Center area: x=250 to 1030 (width=780). 4:3 box inside center: 720x540 centered at x=280, y=90 or y=100
# User spec: CAMERA_BOX = (280, 100, 720, 540) # x, y, w, h
CAMERA_BOX = (280, 100, 720, 540)
SIDEBAR_WIDTH = 250
FPS_LIMIT = 30

# Webcam Capture & Perception Limits (low-res capture/processing for performance)
CAP_WIDTH = 640
CAP_HEIGHT = 480
PROCESS_WIDTH = 480
PROCESS_HEIGHT = 360

# Camera index
CAMERA_INDEX = 0

# Multi-Agent settings
NUM_AGENTS = 1
SMOOTHING = 0.35
SHOW_LANDMARKS = True
PET_SCALE = 0.22
