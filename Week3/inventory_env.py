import numpy as np
import gymnasium as gym
from gymnasium import spaces
from inventory_config import *


class InventoryEnv(gym.Env):
    """Single-item inventory control. State = stock on the shelf, action = items to order."""

    def __init__(self, cap=CAP, lam=LAMBDA, horizon=HORIZON):
        super().__init__()
        self.cap, self.lam, self.horizon = cap, lam, horizon
        # TODO: define self.observation_space and self.action_space (both Discrete(cap + 1))
        self.observation_space=spaces.Discrete(CAP+1)
        self.action_space=spaces.Discrete(CAP+1)
        self.stock = START_STOCK     # keep the shelf stock in self.stock
        self.t = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)     # this seeds self.np_random
        # TODO: put the shelf back to START_STOCK, reset the day counter,
        # and return (observation, info)
        self.stock = START_STOCK
        self.t = 0
        return (START_STOCK,{})

    def step(self, action):
        # TODO: follow the day's sequence from the problem statement above and return
        # (observation, reward, terminated, truncated, info) with info = {"demand": demand}
        # Draw demand with self.np_random.poisson(self.lam) so that seeding works.
        self.t += 1
        d=self.np_random.poisson(self.lam)
        truncated = False 
        terminated = False
        info = {"demand": d} 
        if self.t == self.horizon:
            truncated =True
        units = np.minimum(action , self.cap- self.stock)
        self.stock = self.stock + units 
        sales = np.minimum(self.stock,d)
        unmet = d - sales 
        left = self.stock - sales 
        reward = PRICE*sales - COST*units -HOLD*left - STOCKOUT *unmet
        self.stock = left 
        return (int(self.stock),float(reward),terminated, truncated, info)
