import json

import pytest

from shoplearn.cli import main
from tests.test_training import train_cli


@pytest.fixture
def saved(tmp_path):
    path = tmp_path / "a.ckpt"
    train_cli(path, 20)
    return path


def check_failure(capsys, argv):
    capsys.readouterr()
    try:
        code = main(argv)
    except SystemExit as stop:  # argparse exits by itself
        code = stop.code
    assert code != 0
    message = capsys.readouterr().err
    assert message and "Traceback" not in message


def other_version(text):
    document = json.loads(text)
    document["version"] = 99
    return json.dumps(document)


@pytest.mark.parametrize("damage", [
    lambda text: text[: len(text) // 2],
    lambda text: "",
    lambda text: "[1, 2]",
    lambda text: text.replace('"days": 20', '"days": 21'),
    other_version,
])
def test_damaged_checkpoint(saved, capsys, damage):
    saved.write_text(damage(saved.read_text()))
    check_failure(capsys, ["evaluate", str(saved)])


def test_missing_checkpoint(tmp_path, capsys):
    check_failure(capsys, ["evaluate", str(tmp_path / "nothing.ckpt")])


@pytest.mark.parametrize("option, value", [
    ("--fee", "-1"), ("--fee", "2.5"), ("--days", "0"), ("--seed", "-1"),
    ("--alpha", "0"), ("--alpha", "nan"), ("--half-life", "0"), ("--epsilon", "1.1"),
])
def test_bad_argument(tmp_path, capsys, option, value):
    out = tmp_path / "out.ckpt"
    argv = ["train", "--fee", "200", "--days", "5", "--seed", "3", "--out", str(out),
            option, value]
    check_failure(capsys, argv)
    assert not out.exists()


@pytest.mark.parametrize("option, value", [
    ("--fee", "100"), ("--seed", "4"), ("--alpha", "0.4"),
    ("--half-life", "inf"), ("--epsilon", "0.1"),
])
def test_resume_mismatch(saved, tmp_path, capsys, option, value):
    out = tmp_path / "out.ckpt"
    argv = ["train", "--fee", "200", "--days", "5", "--seed", "3", "--out", str(out),
            "--resume", str(saved), option, value]
    check_failure(capsys, argv)
    assert not out.exists()


def test_unwritable_output(tmp_path, capsys):
    check_failure(capsys, ["train", "--fee", "200", "--days", "5", "--seed", "3",
                           "--out", str(tmp_path / "no_such_folder" / "a.ckpt")])
