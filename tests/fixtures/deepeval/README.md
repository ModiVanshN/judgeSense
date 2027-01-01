# Real DeepEval export fixtures

`arm_a.json` and `arm_b.json` are unmodified JSON exports produced by DeepEval
4.3.7 via its `evaluate()` API and local JSON store. The inputs and answers are
synthetic; a local word-count metric was used with two thresholds and an
intentional local metric error. Run B reverses input order. No LLM or external
judge was used; these are format/adapter fixtures, not research results.

To reproduce in a disposable working directory, install `deepeval==4.3.7`,
copy `generate.py`, and run (POSIX shell):

```bash
mkdir -p a b
DEEPEVAL_TELEMETRY_OPT_OUT=1 DEEPEVAL_RESULTS_FOLDER="$PWD/a" python generate.py a
DEEPEVAL_TELEMETRY_OPT_OUT=1 DEEPEVAL_RESULTS_FOLDER="$PWD/b" python generate.py b
```

Export filenames and run durations vary. The two valid pairs yield pass/pass
and pass/fail; the metric-error case must be excluded.
