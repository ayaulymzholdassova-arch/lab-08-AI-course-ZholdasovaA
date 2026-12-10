"""The three functions written in Lab 07."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]."""
    expected_future = np.einsum("asj,j->sa", p_next, v)
    q = reward + gamma * expected_future
    return q


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon return a random order that fits, else the best one."""
    legal_actions = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return rng.choice(legal_actions)
    return legal_actions[np.argmax(q[state, legal_actions])]


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update q[state, action] in place with one Q-learning step."""
    legal_actions = np.flatnonzero(mask[next_state])
    best_next = np.max(q[next_state, legal_actions])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
