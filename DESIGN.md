# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed | Why |
|---|---|---|
| Q table | saved | it is what was learned |
| Visit counts | saved | the step size of the next update depends on them |
| Shop stock and day of the episode | saved | the next day starts from them, and the day decides when the episode is cut |
| Demand generator state | saved | the next demands must be the same as in one long run |
| Exploration generator state | saved | the next random choices must be the same |
| Fee, seed, alpha, half-life, epsilon | saved | a resume must use the same settings |
| Days trained | saved | `evaluate` reports it |
| Mask of legal orders | recomputed | it follows from the shop |
| Greedy policy, score, optimum, regret, hash | recomputed | they follow from the Q table and the fee |

The program is deterministic, so saving only the fee, the seed, the other settings and the number of days
would be enough to replay a run. I do not do this. Replaying costs time that grows with every session,
and the assignment requires that resuming does not replay. A replay would also silently give a different
table if the training code, the three functions, the shop or NumPy's random generators changed.

## 2. Tools and storage

| Topic | Chosen | Alternative | Why |
|---|---|---|---|
| Checkpoint format | JSON with a format version and a SHA-256 checksum, written to a temporary file and then renamed | `pickle` | JSON is readable and loading it cannot run code. Python writes floats so that they read back exactly. JSON has no infinity, so illegal orders are stored as `null` and an infinite half-life as `"inf"` |
| Command line library | `argparse` | `click` | it is in the standard library and already exits with a short message on a bad argument |
| Test tool | `pytest` | `unittest` | parametrized tests make it short to try many split points and many bad inputs |
| Dependency pinning | `requirements.txt` with `==` versions | `uv` with `uv.lock` | the project has few dependencies and needs only `pip` |
| CI | GitHub Actions on Python 3.12 | GitLab CI | the repository is on GitHub, and 3.12 is the version used for checking |

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint is missing | message, exit code 1 | `test_missing_checkpoint` |
| Checkpoint is truncated, edited or not a checkpoint | message, exit code 1 | `test_damaged_checkpoint` |
| Unknown format version | message, exit code 1 | `test_damaged_checkpoint` |
| Argument missing or out of range | usage message, exit code 2 | `test_bad_argument` |
| Resume settings differ from the checkpoint | message, `--out` not written | `test_resume_mismatch` |
| `--out` cannot be written | message, exit code 1 | `test_unwritable_output` |

One failure that is not handled: two `train` runs that use the same checkpoint at the same time. Both finish,
and the one that saves last replaces the other, so some training days are lost without a message.
Handling it would need a lock file that the second run checks before it starts.

## 4. AI-use declaration

I used Claude (Anthropic). It wrote the package apart from the three functions, the tests, the CI workflow,
`requirements.txt`, `README.md` and the draft of this file, and it guided me through git and the setup.
The three functions in `shoplearn/learners.py` come from my Lab 07 notebook; Claude shortened their
docstrings and removed an unreachable line.
