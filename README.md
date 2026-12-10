# shoplearn

A Q-learning agent that learns how much stock a small shop should order each day.
It saves what it learned to a checkpoint file and continues later exactly where it stopped.

## Setup

You need Python 3.12 and git.

```
git clone https://github.com/ayaulymzholdassova-arch/lab-08-AI-course-ZholdasovaA.git
cd lab-08-AI-course-ZholdasovaA
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows (PowerShell) replace the last three lines with:

```
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

and type `.\.venv\Scripts\python.exe` instead of `python` below.

## Train and evaluate

```
python -m shoplearn train --fee 200 --days 50000 --seed 0 --out shop.ckpt
python -m shoplearn train --fee 200 --days 50000 --seed 0 --out shop.ckpt --resume shop.ckpt
python -m shoplearn evaluate shop.ckpt
```

The second command continues for 50000 more days. The result is the same table as one run of 100000 days.

| option | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee | integer, 0 or more | required |
| `--days` | days to train in this run | integer, 1 or more | required |
| `--seed` | seed of the run | integer, 0 or more | required |
| `--out` | checkpoint to write | file path | required |
| `--resume` | checkpoint to continue from | file path | none |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | above 0, or `inf` | 50 |
| `--epsilon` | exploration | [0, 1] | 0.2 |

When resuming, `--fee` and `--seed` must match the checkpoint. The other settings may be left out.

## Compare the three routes

```
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## Tests

```
python -m pytest
```

GitHub Actions runs the same tests on every push.

## Layout

| path | content |
|---|---|
| `shoplearn/learners.py` | the three functions from Lab 07 |
| `shoplearn/training.py` | the training loop |
| `shoplearn/checkpoint.py` | saving and loading |
| `shoplearn/reports.py` | `evaluate` and `compare` |
| `shoplearn/cli.py` | arguments and error messages |
| `lab08_core.py` | supplied by the course, unchanged |
