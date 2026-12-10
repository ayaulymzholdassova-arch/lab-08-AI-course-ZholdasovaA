import json

from shoplearn.cli import main
from tests.test_training import train_cli


def test_evaluate_prints_one_json_object(tmp_path, capsys):
    path = tmp_path / "a.ckpt"
    train_cli(path, 200)
    capsys.readouterr()
    assert main(["evaluate", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["days_trained"] == 200
    assert len(report["policy"]) == 11
    assert report["regret"] == report["optimum"] - report["score"]
    assert len(report["q_sha256"]) == 64


def test_compare_lists_three_routes(capsys):
    assert main(["compare", "--fee", "200", "--days", "100", "--n-seeds", "2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [r["route"] for r in report["routes"]] == [
        "order-up-to sweep", "value iteration", "Q-learning"]
