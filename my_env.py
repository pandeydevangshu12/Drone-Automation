import avoid_env
from avoid_env import AvoidEnv

def make_env():            # level 4 = hardest, 10-14 obstacles
    return AvoidEnv(level=4, auto_curriculum=False)

def make_env_l0(): return AvoidEnv(level=0, auto_curriculum=False)
def make_env_l1(): return AvoidEnv(level=1, auto_curriculum=False)
def make_env_l2(): return AvoidEnv(level=2, auto_curriculum=False)
def make_env_l3(): return AvoidEnv(level=3, auto_curriculum=False)

def make_env_hard():
    avoid_env.LEVELS[4] = (15, 20)   # more obstacles than it ever saw
    return AvoidEnv(level=4, auto_curriculum=False)