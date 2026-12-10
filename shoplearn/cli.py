"""The command line: python -m shoplearn."""

import argparse
import json
import sys

from shoplearn.checkpoint import CheckpointError, load, save
from shoplearn.reports import compare, evaluate
from shoplearn.training import Settings, new_learner, train


def _integer(minimum):
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return value
    return parse


def _number(allowed, description):
    def parse(text):
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
        if not allowed(value):  # nan fails every comparison, so it is rejected
            raise argparse.ArgumentTypeError(f"must be {description}")
        return value
    return parse


def _given_settings(args):
    """The optional settings that were typed on the command line."""
    names = ("alpha", "half_life", "epsilon")
    return {n: getattr(args, n) for n in names if getattr(args, n) is not None}


def _resume(args):
    """Load a checkpoint and make sure the command line agrees with it."""
    learner = load(args.resume)
    typed = {"fee": args.fee, "seed": args.seed, **_given_settings(args)}
    for name, value in typed.items():
        saved = getattr(learner.settings, name)
        if value != saved:
            option = name.replace("_", "-")
            raise CheckpointError(f"--{option} {value} does not match the checkpoint ({saved})")
    return learner


def _train(args):
    if args.resume is None:
        learner = new_learner(Settings(args.fee, args.seed, **_given_settings(args)))
    else:
        learner = _resume(args)
    train(learner, args.days)
    save(learner, args.out)
    print(f"trained {learner.days} days in total, saved {args.out}")


def _evaluate(args):
    print(json.dumps(evaluate(load(args.file))))


def _compare(args):
    print(json.dumps(compare(args.fee, args.days, args.n_seeds)))


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m shoplearn", allow_abbrev=False)
    commands = parser.add_subparsers(required=True, metavar="command")

    train_cmd = commands.add_parser("train", help="train and save a checkpoint")
    train_cmd.add_argument("--fee", type=_integer(0), required=True)
    train_cmd.add_argument("--days", type=_integer(1), required=True)
    train_cmd.add_argument("--seed", type=_integer(0), required=True)
    train_cmd.add_argument("--out", required=True)
    train_cmd.add_argument("--resume")
    train_cmd.add_argument("--alpha", type=_number(lambda x: 0 < x <= 1, "in (0, 1]"))
    train_cmd.add_argument("--half-life", type=_number(lambda x: x > 0, "above 0"))
    train_cmd.add_argument("--epsilon", type=_number(lambda x: 0 <= x <= 1, "in [0, 1]"))
    train_cmd.set_defaults(run=_train)

    evaluate_cmd = commands.add_parser("evaluate", help="report how good a policy is")
    evaluate_cmd.add_argument("file")
    evaluate_cmd.set_defaults(run=_evaluate)

    compare_cmd = commands.add_parser("compare", help="compare the three routes")
    compare_cmd.add_argument("--fee", type=_integer(0), required=True)
    compare_cmd.add_argument("--days", type=_integer(1), required=True)
    compare_cmd.add_argument("--n-seeds", type=_integer(2), required=True)
    compare_cmd.set_defaults(run=_compare)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)  # exits with code 2 on a bad argument
    try:
        args.run(args)
    except CheckpointError as error:
        return _fail(str(error))
    except (OverflowError, MemoryError, ValueError):
        return _fail("a value is too large to compute with")
    except KeyboardInterrupt:
        return _fail("interrupted, nothing was saved")
    return 0


def _fail(message):
    print(f"error: {message}", file=sys.stderr)
    return 1
