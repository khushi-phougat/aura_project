import sys
sys.path.insert(0, "src")
from mesa_pet_agent import AuraPetModel
from ik_solver import TwoBoneIK
from pet_animator import PetAnimator

print("Testing IK...")
ik = TwoBoneIK(25, 20)
j, e, th1, el = ik.solve(100, 100, 120, 130)
print(f"IK solved: joint={j}, end={e}")

print("Testing PetAnimator...")
anim = PetAnimator()
anim.set_emotion("happy")
anim.set_action("approach")
anim.update(0.016)
print("PetAnimator update success!")

print("Testing MesaPetModel...")
m = AuraPetModel(num_agents=3)
m.step()
m.update_mood_contagion(0.016)
print("AuraPetModel step & contagion success!")
