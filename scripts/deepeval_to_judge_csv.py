"""Convert saved DeepEval single-turn evaluations to check_my_judge CSV."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys


def case_id(case: dict) -> str:
    # DeepEval's default names and order fields change when cases are reordered.
    # JSON encoding the pair avoids ambiguous concatenation.
    question, answer = case.get("input"), case.get("actualOutput")
    if not isinstance(question, str) or not isinstance(answer, str):
        raise ValueError("expected string input and actualOutput")
    key = json.dumps([question, answer], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(key.encode("ascii")).hexdigest()


def load_run(path: Path, metric: str, arm: str):
    """Return all identifiable cases, with None for unusable verdicts."""
    try:
        run = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{arm}: cannot read saved JSON ({type(exc).__name__})") from None
    if not isinstance(run, dict) or not isinstance(run.get("testCases"), list):
        raise ValueError(f"{arm}: expected a DeepEval JSON object with testCases")
    if run.get("conversationalTestCases"):
        raise ValueError(f"{arm}: conversational test cases are not supported")
    values = {}
    issues = []
    for i, case in enumerate(run["testCases"], start=1):
        if not isinstance(case, dict):
            issues.append(f"{arm}: case #{i}: expected an object")
            continue
        try:
            key = case_id(case)
        except ValueError as exc:
            issues.append(f"{arm}: case #{i}: {exc}")
            continue
        if key in values:
            raise ValueError(f"{arm}: duplicate input/actualOutput identity {key}")
        values[key] = None
        metrics = case.get("metricsData")
        if not isinstance(metrics, list):
            issues.append(f"{arm}: {key}: missing metricsData")
            continue
        matching = [m for m in metrics if isinstance(m, dict) and m.get("name") == metric]
        if len(matching) != 1:
            issues.append(f"{arm}: {key}: expected exactly one {metric!r} metric, found {len(matching)}")
            continue
        selected = matching[0]
        if selected.get("error") not in (None, ""):
            issues.append(f"{arm}: {key}: metric error (excluded)")
            continue
        success = selected.get("success")
        if type(success) is not bool:
            issues.append(f"{arm}: {key}: metric success is not a boolean")
            continue
        values[key] = "pass" if success else "fail"
    return values, issues


def convert(paths: dict[str, Path], metric: str):
    """Join primary verdicts by input/output identity; report every excluded case."""
    runs, issues = {}, []
    for arm, path in paths.items():
        runs[arm], run_issues = load_run(path, metric, arm)
        issues.extend(run_issues)
    rows = []
    keys = set().union(*(run.keys() for run in runs.values()))
    for key in sorted(keys):
        for arm in ("decision_a", "decision_b"):
            if key not in runs[arm]:
                issues.append(f"{arm}: {key}: unmatched case")
        if any(runs[arm].get(key) is None for arm in ("decision_a", "decision_b")):
            issues.append(f"{key}: excluded (no usable verdict in both primary runs)")
            continue
        row = {"item_id": key}
        for arm, values in runs.items():
            row[arm] = values.get(key) or ""
            if arm.endswith("_repeat") and key not in values:
                issues.append(f"{arm}: {key}: unmatched repeat (left blank)")
        rows.append(row)
    return rows, issues


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument("--metric", required=True, help="Exact DeepEval metric name")
    parser.add_argument("--repeat-a", type=Path)
    parser.add_argument("--repeat-b", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    paths = {"decision_a": args.run_a, "decision_b": args.run_b}
    if args.repeat_a is not None:
        paths["decision_a_repeat"] = args.repeat_a
    if args.repeat_b is not None:
        paths["decision_b_repeat"] = args.repeat_b
    if args.output.resolve() in {path.resolve() for path in paths.values()}:
        parser.error("output must not overwrite an input file")
    try:
        rows, issues = convert(paths, args.metric)
        for issue in issues:
            print(issue, file=sys.stderr)
        if not rows:
            raise ValueError("no test cases have usable verdicts in both primary runs")
        with args.output.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["item_id", *paths])
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {len(rows)} matched cases; {len(issues)} diagnostics on stderr.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
