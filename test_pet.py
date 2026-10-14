"""
Interactive test script for AURA Frame-by-Frame Cat Pet Animation System.

Features demonstrated:
1. Automatic frame sequence loading (idle, walk, run, jump, fall, hurt, slide, dead).
2. Proper playback speed per animation (idle=2fps, walk=8fps, run=12fps, jump=10fps, etc.).
3. Emotion mapping: happy=jump, neutral=idle, sad=fall, fearful=hurt.
4. Action mapping: approach=run, perch=jump, hide=slide, follow=walk.
5. Facing direction: pet automatically flips horizontally when moving left vs right.
6. Cat sprite scaled cleanly to 100x100px.
7. Auto-cycles through all animations or allows manual keyboard switching.
"""

import os
import sys
import time

# Ensure project root & src are on path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(project_root, "src"))

import pygame
from pet_animator import PetAnimator


def main():
    pygame.init()
    width, height = 800, 500
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("AURA - Cat Pet Frame-by-Frame Animation System")
    clock = pygame.time.Clock()

    # Font setup
    font = pygame.font.SysFont("Arial", 16)
    font_bold = pygame.font.SysFont("Arial", 20, bold=True)
    font_small = pygame.font.SysFont("Arial", 13)

    # Instantiate PetAnimator (will automatically scan assets/png/cat and scale to 100x100)
    pet = PetAnimator(target_size=(100, 100))

    available_anims = list(pet.animations.keys())
    if not available_anims:
        print("Error: No animations found to display.")
        return

    # Pet movement and position state
    pet_x = width // 2
    pet_y = height // 2 + 30
    move_speed = 120.0  # px per second
    patrol_direction = 1.0  # +1.0 = right, -1.0 = left
    facing_right = True

    # Mode: auto-cycle or manual
    auto_cycle = True
    cycle_index = 0
    cycle_timer = 0.0
    cycle_duration = 2.5  # seconds per animation in auto-cycle

    pet.set_animation(available_anims[cycle_index])

    print("=" * 60)
    print("AURA Animated Cat Pet Test")
    print(f"Loaded animations: {', '.join(available_anims)}")
    print("Controls:")
    print("  [SPACE]     Toggle Auto-Cycle / Manual mode")
    print("  [LEFT/RIGHT] Move pet & observe facing direction flip")
    print("  [1-4]       Test Emotions: 1=Happy, 2=Neutral, 3=Sad, 4=Fearful")
    print("  [A, P, H, F] Test Actions: A=Approach, P=Perch, H=Hide, F=Follow")
    print("  [N]         Next animation manually")
    print("  [Q/ESC]     Quit")
    print("=" * 60)

    running = True
    prev_time = time.time()

    while running:
        current_time = time.time()
        dt = current_time - prev_time
        prev_time = current_time
        dt = min(dt, 0.1)  # Cap dt to prevent frame spikes

        dx = 0.0

        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    auto_cycle = not auto_cycle
                elif event.key == pygame.K_n:
                    auto_cycle = False
                    cycle_index = (cycle_index + 1) % len(available_anims)
                    pet.set_animation(available_anims[cycle_index])
                # Emotion keys
                elif event.key == pygame.K_1:
                    auto_cycle = False
                    pet.set_emotion("happy")
                elif event.key == pygame.K_2:
                    auto_cycle = False
                    pet.set_emotion("neutral")
                elif event.key == pygame.K_3:
                    auto_cycle = False
                    pet.set_emotion("sad")
                elif event.key == pygame.K_4:
                    auto_cycle = False
                    pet.set_emotion("fearful")
                # Action keys
                elif event.key == pygame.K_a:
                    auto_cycle = False
                    pet.set_action("approach")
                elif event.key == pygame.K_p:
                    auto_cycle = False
                    pet.set_action("perch")
                elif event.key == pygame.K_h:
                    auto_cycle = False
                    pet.set_action("hide")
                elif event.key == pygame.K_f:
                    auto_cycle = False
                    pet.set_action("follow")

        # Handle keyboard continuous movement
        # Handle keyboard continuous movement
        keys = pygame.key.get_pressed()
        manual_moving = False
        if keys[pygame.K_LEFT]:
            dx -= move_speed * dt
            patrol_direction = -1.0
            manual_moving = True
        if keys[pygame.K_RIGHT]:
            dx += move_speed * dt
            patrol_direction = 1.0
            manual_moving = True

        # Autonomous movement during walk, run, and slide
        if not manual_moving:
            if pet.current_animation == "run":
                dx = patrol_direction * (move_speed * 1.5) * dt
            elif pet.current_animation == "walk":
                dx = patrol_direction * (move_speed * 0.7) * dt
            elif pet.current_animation == "slide":
                # Sliding momentum: move forward in facing direction with slide glide
                dx = patrol_direction * (move_speed * 1.1) * dt

        # Apply movement
        pet_x += dx

        # Bounce at screen edges and reverse patrol direction
        if pet_x >= width - 80:
            pet_x = width - 80
            patrol_direction = -1.0
        elif pet_x <= 80:
            pet_x = 80
            patrol_direction = 1.0

        # Update facing direction on the pet
        if manual_moving:
            pet.facing_right = dx > 0
        elif pet.current_animation in ("walk", "run", "slide"):
            pet.facing_right = patrol_direction > 0

        # Auto-cycling logic
        if auto_cycle:
            cycle_timer += dt
            if cycle_timer >= cycle_duration:
                cycle_timer = 0.0
                cycle_index = (cycle_index + 1) % len(available_anims)
                pet.set_animation(available_anims[cycle_index])

        # If user is manually moving left/right without overriding animation, adapt animation
        if manual_moving and not auto_cycle and pet.current_animation in ("idle", "walk", "run"):
            pet.set_animation("run" if keys[pygame.K_LSHIFT] else "walk")

        # Update PetAnimator
        pet.update(dt=dt, dx=dx)

        # ----------------- Drawing -----------------
        # Background: dark modern gradient aesthetic
        screen.fill((28, 30, 38))

        # Ground platform
        ground_y = height // 2 + 80
        pygame.draw.line(screen, (50, 54, 70), (40, ground_y), (width - 40, ground_y), 2)
        pygame.draw.ellipse(screen, (20, 22, 28), (pet_x - 35, ground_y - 6, 70, 16))

        # Draw pet (centered at pet_x, ground_y - 45)
        drawn_rect = pet.draw(screen, x=pet_x, y=ground_y - 45)

        # Draw bounding box indicator (subtle glass border)
        pygame.draw.rect(screen, (80, 120, 180), drawn_rect, width=1, border_radius=4)

        # ----------------- HUD / UI Info -----------------
        # Title banner
        title_surf = font_bold.render("AURA Frame-by-Frame Cat Sprite System", True, (240, 240, 255))
        screen.blit(title_surf, (25, 20))

        # State info panel
        fps_val = pet.DEFAULT_FPS.get(pet.current_animation, 8.0)
        mode_str = "Auto-Cycle [SPACE to pause]" if auto_cycle else "Manual Mode [SPACE to cycle]"
        status_texts = [
            f"Mode: {mode_str}",
            f"Animation: {pet.current_animation.upper()} ({len(pet.animations.get(pet.current_animation, []))} frames @ {fps_val} fps)",
            f"Frame Index: {pet.current_frame_idx + 1} / {len(pet.animations.get(pet.current_animation, []))}",
            f"Facing: {'RIGHT ->' if pet.facing_right else '<- LEFT (Flipped)'}",
            f"Sprite Size: {pet.target_size[0]}x{pet.target_size[1]}px | Render Time: {pet.avg_render_time_ms:.2f} ms",
        ]

        for i, text in enumerate(status_texts):
            color = (180, 220, 100) if i == 1 else (200, 205, 220)
            txt_surf = font.render(text, True, color)
            screen.blit(txt_surf, (25, 55 + i * 22))

        # Controls reference panel
        controls_panel = [
            "Hotkeys:",
            "  1: Happy (jump)",
            "  2: Neutral (idle)",
            "  3: Sad (fall)",
            "  4: Fearful (hurt)",
            "  A: Approach (run)",
            "  P: Perch (jump)",
            "  H: Hide (slide)",
            "  F: Follow (walk)",
            "  Left/Right: Walk & Flip",
            "  N: Next Sequence",
        ]
        for i, line in enumerate(controls_panel):
            color = (255, 200, 100) if i == 0 else (140, 150, 170)
            c_surf = font_small.render(line, True, color)
            screen.blit(c_surf, (width - 200, 25 + i * 18))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
