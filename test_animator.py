import pygame
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pet_animator import PetAnimator

pygame.init()
screen = pygame.display.set_mode((400, 300))
clock = pygame.time.Clock()

# Initialize pet
pet = PetAnimator()

# Movement variables
pet_x = 50
moving_right = True

# Find which position attribute exists
position_attr = None
if hasattr(pet, 'x'):
    position_attr = 'x_y'
elif hasattr(pet, 'pos_x'):
    position_attr = 'pos_x_y'
elif hasattr(pet, 'position'):
    position_attr = 'position_tuple'

print(f"Using position mode: {position_attr}")

def set_pet_position(x, y):
    """Set pet position using whichever attribute it has"""
    if position_attr == 'x_y':
        pet.x = x
        pet.y = y
    elif position_attr == 'pos_x_y':
        pet.pos_x = x
        pet.pos_y = y
    elif position_attr == 'position_tuple':
        pet.position = (x, y)

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
    
    screen.fill((30, 30, 30))
    
    # Move back and forth
    if moving_right:
        pet_x += 2
        if pet_x > 350:
            moving_right = False
    else:
        pet_x -= 2
        if pet_x < 50:
            moving_right = True
    
    # Update position
    set_pet_position(pet_x, 150)
    
    # Update animation (try different signatures)
    try:
        pet.update(1/60, emotion="happy", action="approach")
    except TypeError:
        try:
            pet.update(dt=1/60)
        except:
            pet.update()
    
    # Draw (try different signatures)
    try:
        pet.draw(screen)
    except TypeError:
        try:
            pet.draw(screen, pet_x, 150)
        except:
            pass
    
    pygame.display.set_caption(f"FPS: {clock.get_fps():.1f} | X: {pet_x}")
    pygame.display.flip()
    clock.tick(60)

pygame.quit()
sys.exit()