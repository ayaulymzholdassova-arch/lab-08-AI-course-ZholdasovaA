import numpy as np
import pytest

from shoplearn.checkpoint import load
from tests.test_training import train_cli


# the splits fall before, on and after the end of a 100-day episode
@pytest.mark.parametrize("first, second", [(1, 299), (99, 101), (100, 100), (250, 1)])
def test_two_sessions_equal_one(tmp_path, first, second):
    once, parts = tmp_path / "once.ckpt", tmp_path / "parts.ckpt"
    assert train_cli(once, first + second) == 0
    assert train_cli(parts, first) == 0
    assert train_cli(parts, second, "--resume", str(parts)) == 0
    a, b = load(once), load(parts)
    assert a.q.tobytes() == b.q.tobytes()
    assert np.array_equal(a.visits, b.visits)
    assert a.env.get_state() == b.env.get_state()
    assert a.rng.bit_generator.state == b.rng.bit_generator.state


def test_infinite_half_life_survives_a_resume(tmp_path):
    path = tmp_path / "a.ckpt"
    assert train_cli(path, 5, "--half-life", "inf") == 0
    assert train_cli(path, 5, "--resume", str(path)) == 0
    assert load(path).settings.half_life == float("inf")
