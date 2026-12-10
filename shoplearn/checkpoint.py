"""Save a learner to a JSON file and load it back."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from lab08_core import InventoryEnv, legal_mask
from shoplearn.training import Learner, Settings, shop

FORMAT_VERSION = 1


class CheckpointError(Exception):
    """The checkpoint cannot be read or written."""


def _digest(data):
    text = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save(learner, path):
    """Write the learner to `path`. The old file survives if writing fails."""
    mask = legal_mask(shop(learner.settings.fee))
    if not np.isfinite(learner.q[mask]).all():
        raise CheckpointError("the Q table is no longer finite; nothing was saved")
    s = learner.settings
    data = {
        "settings": {
            "fee": s.fee,
            "seed": s.seed,
            "alpha": s.alpha,
            # JSON has no infinity, so it is written as a string
            "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
            "epsilon": s.epsilon,
        },
        "days": learner.days,
        # orders that do not fit hold -inf in memory and null in the file
        "q": [[float(x) if ok else None for x, ok in zip(row, legal)]
              for row, legal in zip(learner.q, mask)],
        "visits": learner.visits.tolist(),
        "env": learner.env.get_state(),
        "rng": learner.rng.bit_generator.state,
    }
    document = {"version": FORMAT_VERSION, "sha256": _digest(data), "data": data}

    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         delete=False, suffix=".tmp") as handle:
            temporary = handle.name
            json.dump(document, handle)
        os.replace(temporary, path)  # all or nothing
    except OSError as error:
        if temporary and os.path.exists(temporary):
            os.remove(temporary)
        raise CheckpointError(f"cannot write {path}: {error.strerror}") from error


def load(path):
    """Read a learner from `path`, or raise CheckpointError."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as error:
        raise CheckpointError(f"cannot read {path}: {error.strerror}") from error
    except (ValueError, RecursionError) as error:
        raise CheckpointError(f"{path} is damaged (not a checkpoint)") from error

    if not isinstance(document, dict) or "version" not in document:
        raise CheckpointError(f"{path} is damaged (not a checkpoint)")
    if document["version"] != FORMAT_VERSION:
        raise CheckpointError(f"{path} has format version {document['version']!r}, "
                              f"this program reads version {FORMAT_VERSION}")
    try:
        data = document["data"]
        if _digest(data) != document["sha256"]:
            raise CheckpointError(f"{path} is damaged (checksum does not match)")
        return _build(data)
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as error:
        raise CheckpointError(f"{path} is damaged (unexpected content)") from error


def _build(data):
    saved = data["settings"]
    settings = Settings(fee=int(saved["fee"]), seed=int(saved["seed"]),
                        alpha=float(saved["alpha"]), half_life=float(saved["half_life"]),
                        epsilon=float(saved["epsilon"]))
    params = shop(settings.fee)
    mask = legal_mask(params)
    q = np.array([[-np.inf if x is None else x for x in row] for row in data["q"]],
                 dtype=float)
    visits = np.array(data["visits"], dtype=np.int64)
    if q.shape != mask.shape or visits.shape != mask.shape:
        raise ValueError("wrong table shape")
    if not np.isfinite(q[mask]).all():
        raise ValueError("Q table is not finite")
    env = InventoryEnv(params)
    env.set_state(data["env"])
    state = env.get_state()
    if state["stock"] is None or state["rng"] is None or state["day"] >= params.horizon:
        raise ValueError("the saved shop cannot continue")
    rng = np.random.default_rng(0)
    rng.bit_generator.state = data["rng"]
    return Learner(settings, q, visits, env, rng, int(data["days"]))
