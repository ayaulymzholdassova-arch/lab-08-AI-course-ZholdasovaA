"""The answers of `evaluate` and `compare`."""

import hashlib

import numpy as np

from lab08_core import (compare_strategies, greedy_policy, legal_mask,
                        run_value_iteration, score_policy)
from shoplearn import GAMMA
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import shop


def evaluate(learner):
    """How good is the greedy policy of the saved table?"""
    params = shop(learner.settings.fee)
    policy = greedy_policy(learner.q, legal_mask(params))
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    table = np.ascontiguousarray(learner.q, dtype="<f8")
    return {
        "days_trained": learner.days,
        "fee": learner.settings.fee,
        "seed": learner.settings.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(order) for order in policy.probs.argmax(axis=1)],
        "q_sha256": hashlib.sha256(table.tobytes()).hexdigest(),
    }


def compare(fee, days, n_seeds):
    """Run the three routes of Lab 07 on the same shop."""
    result = compare_strategies(shop(fee), GAMMA, backup=bellman_backup,
                                choose_action=epsilon_greedy, update=q_update,
                                q_steps=days, seeds=tuple(range(n_seeds)))
    # the run time differs between runs, so it is left out of the output
    routes = [{k: v for k, v in row.items() if k != "seconds_per_run"}
              for row in result.rows()]
    return {"fee": fee, "days": days, "n_seeds": n_seeds,
            "optimum": result.optimum, "routes": routes}
