import numpy as np
import pytest

from lab08_core import run_q_learning
from shoplearn.cli import main
from shoplearn.checkpoint import load
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import shop


def train_cli(out, days, *extra):
    return main(["train", "--fee", "200", "--seed", "3", "--days", str(days),
                 "--out", str(out), *extra])


@pytest.mark.parametrize("days", [1, 100, 357])
def test_same_policy_as_the_lab_loop(tmp_path, days):
    assert train_cli(tmp_path / "a.ckpt", days) == 0
    learner = load(tmp_path / "a.ckpt")
    expected = run_q_learning(shop(200), 0.95, days, 3, epsilon_greedy, q_update)
    assert np.array_equal(learner.q.argmax(axis=1), expected.policy.probs.argmax(axis=1))
    assert learner.days == days
    assert learner.visits.sum() == days


def test_same_table_bit_for_bit(tmp_path):
    seen = {}

    def spy(q, *args):
        seen["q"] = q  # the table run_q_learning builds
        q_update(q, *args)

    run_q_learning(shop(200), 0.95, 357, 3, epsilon_greedy, spy)
    train_cli(tmp_path / "a.ckpt", 357)
    assert load(tmp_path / "a.ckpt").q.tobytes() == seen["q"].tobytes()
