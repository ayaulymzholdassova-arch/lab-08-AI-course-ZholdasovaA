"""The training loop of run_q_learning, split so that it can stop and continue."""

from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update


@dataclass(frozen=True)
class Settings:
    """What must stay the same over all sessions of one run."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2


@dataclass
class Learner:
    """Everything the next day of training depends on."""

    settings: Settings
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    rng: np.random.Generator
    days: int = 0


def shop(fee):
    """The shop with the given delivery fee."""
    return ShopParams(order_fixed_cost=fee)


def new_learner(settings):
    """A learner that has not seen a single day, seeded as in run_q_learning."""
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    params = shop(settings.fee)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    visits = np.zeros(mask.shape, dtype=np.int64)
    return Learner(settings, q, visits, env, np.random.default_rng(agent_seed))


def train(learner, days):
    """Train for `days` more days, changing `learner` in place."""
    s = learner.settings
    mask = legal_mask(shop(s.fee))
    state = learner.env.get_state()["stock"]
    for _ in range(days):
        action = int(epsilon_greedy(learner.q, state, s.epsilon, mask, learner.rng))
        next_state, reward, terminated, truncated, _ = learner.env.step(action)
        step = s.alpha / (1.0 + learner.visits[state, action] / s.half_life)
        learner.visits[state, action] += 1
        q_update(learner.q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = learner.env.reset()  # keeps the demand stream going
        learner.days += 1
