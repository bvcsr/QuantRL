"""Shared constants for the QuantRL Week 3 inventory problem. Do not edit."""
CAP = 10            # shelf capacity (stock levels 0..CAP)
LAMBDA = 3.0        # mean of the Poisson daily demand
HORIZON = 50        # days per episode
PRICE = 5.0         # revenue per item sold
COST = 2.0          # purchase cost per item ordered
HOLD = 0.5          # holding cost per unsold item left at end of day
STOCKOUT = 1.0      # penalty per unit of unmet demand
GAMMA = 0.95        # discount factor used by the learning algorithms
START_STOCK = 5     # stock at the start of every episode
