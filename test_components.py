import sys
sys.path.insert(0, "src")
from mesa_pet_agent import AuraPetModel
from pet_animator import PetAnimator

print("Testing PetAnimator...")
anim = PetAnimator()
anim.set_emotion("happy")
anim.set_action("approach")
anim.update(0.016)
print(f"PetAnimator update success! Current animation: {anim.current_animation}, frames: {len(anim.get_current_frame().get_size())}")

print("Testing MesaPetModel...")
m = AuraPetModel(num_agents=3)
m.step()
m.update_mood_contagion(0.016)
print("AuraPetModel step & contagion success!")
