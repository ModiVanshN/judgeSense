"""Offline converter regressions, including actual DeepEval-exported fixtures."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from deepeval_to_judge_csv import case_id, convert, main  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "deepeval"
METRIC = "Minimum words"


def case(q="q", a="a", *, success=True, **extra):
    return {"name": "test_case_0", "input": q, "actualOutput": a,
            "metricsData": [{"name": METRIC, "success": success, **extra}]}


def save(tmp_path, name, cases):
    p = tmp_path / name
    p.write_text(json.dumps({"testCases": cases}), encoding="utf-8")
    return p


def test_actual_exports_reordered():
    rows, diagnostics = convert({
        "decision_a": FIXTURES / "arm_a.json",
        "decision_b": FIXTURES / "arm_b.json",
    }, METRIC)
    assert len(rows) == 2
    assert { (r["decision_a"], r["decision_b"]) for r in rows } == {
        ("pass", "pass"), ("pass", "fail")}
    assert sum("metric error" in d for d in diagnostics) == 2


def test_select_requested_metric(tmp_path):
    a = case(success=True)
    a["success"] = False
    a["metricsData"].append({"name": "other", "success": False})
    p = save(tmp_path, "a.json", [a])
    q = save(tmp_path, "b.json", [a])
    rows, _ = convert({"decision_a": p, "decision_b": q}, "other")
    assert [(r["decision_a"], r["decision_b"]) for r in rows] == [("fail", "fail")]
    rows, _ = convert({"decision_a": p, "decision_b": q}, METRIC)
    assert rows[0]["decision_a"] == "pass"


def test_partial_match_with_repeat(tmp_path):
    common, only_a, extra_repeat = case(), case("only a"), case("repeat only")
    a = save(tmp_path, "a.json", [common, only_a])
    b = save(tmp_path, "b.json", [common])
    repe = save(tmp_path, "repeat.json", [extra_repeat])
    rows, diagnostics = convert({
        "decision_a": a, "decision_b": b, "decision_a_repeat": repe,
    }, METRIC)
    assert len(rows) == 1
    assert rows[0]["decision_a_repeat"] == ""
    assert any("unmatched repeat" in d and case_id(common) in d for d in diagnostics)
    assert any("unmatched case" in d and case_id(only_a) in d for d in diagnostics)
    assert any("unmatched case" in d and case_id(extra_repeat) in d for d in diagnostics)


def test_repeat_verdicts(tmp_path):
    a = save(tmp_path, "a.json", [case()])
    b = save(tmp_path, "b.json", [case(success=False)])
    repeat = save(tmp_path, "repeat.json", [case(success=True)])
    rows, issues = convert({"decision_a": a, "decision_b": b, "decision_b_repeat": repeat}, METRIC)
    assert rows[0]["decision_b_repeat"] == "pass"
    assert not issues


def test_ambiguous_duplicate_rejected(tmp_path):
    a = save(tmp_path, "a.json", [case(), case(success=False)])
    b = save(tmp_path, "b.json", [case()])
    with pytest.raises(ValueError, match="duplicate"):
        convert({"decision_a": a, "decision_b": b}, METRIC)


@pytest.mark.parametrize("invalid", [
    case(error="failed", success=False),
    case(success="false"),
    {"input": "q", "actualOutput": "a", "metricsData": []},
    {"input": "q", "actualOutput": "a", "metricsData": None},
])
def test_unusable_metrics(tmp_path, invalid):
    a = save(tmp_path, "a.json", [invalid])
    b = save(tmp_path, "b.json", [case()])
    rows, diagnostics = convert({"decision_a": a, "decision_b": b}, METRIC)
    assert not rows
    assert diagnostics


def test_cli_no_match_does_not_write_file(tmp_path, capsys):
    a = save(tmp_path, "a.json", [case()])
    b = save(tmp_path, "b.json", [case("different")])
    output = tmp_path / "out.csv"
    assert main([str(a), str(b), "--metric", METRIC, "--output", str(output)]) == 1
    assert "no test cases" in capsys.readouterr().err
    assert not output.exists()


def test_cli_csv_consumed_by_checker(tmp_path):
    output = tmp_path / "out.csv"
    args = [str(FIXTURES / "arm_a.json"), str(FIXTURES / "arm_b.json"),
            "--metric", METRIC, "--output", str(output)]
    assert main(args) == 0
    with output.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/check_my_judge.py"),
                           str(output)], check=True, capture_output=True, text=True)
    assert "Wording agreement (JSS): 50.0%" in proc.stdout


def test_output_cannot_overwrite_input(tmp_path):
    a = save(tmp_path, "a.json", [case()])
    b = save(tmp_path, "b.json", [case()])
    with pytest.raises(SystemExit):
        main([str(a), str(b), "--metric", METRIC, "--output", str(a)])
    assert json.loads(a.read_text())["testCases"]
