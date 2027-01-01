"""Generate synthetic data through DeepEval's actual evaluate/export path."""
import os
import sys
from deepeval import evaluate
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig, ErrorConfig, CacheConfig

class WordCount(BaseMetric):
    def __init__(self, minimum):
        self.minimum = minimum
        self.threshold = 1.0
        self.async_mode = False
    @property
    def __name__(self):
        return "Minimum words"
    def measure(self, test_case, *args, **kwargs):
        if test_case.input == "error demonstration":
            raise RuntimeError("synthetic local metric error")
        self.score = float(len(test_case.actual_output.split()) >= self.minimum)
        self.success = self.score >= self.threshold
        return self.score
    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case, *args, **kwargs)

cases = [
    LLMTestCase(input="greet", actual_output="hello world"),
    LLMTestCase(input="goodbye", actual_output="bye"),
    LLMTestCase(input="error demonstration", actual_output="safe synthetic text"),
]
arm = sys.argv[1]
if arm == "b":
    cases.reverse()
evaluate(cases, [WordCount(1 if arm == "a" else 2)],
         async_config=AsyncConfig(run_async=False),
         display_config=DisplayConfig(show_indicator=False, print_results=False),
         cache_config=CacheConfig(use_cache=False, write_cache=False),
         error_config=ErrorConfig(ignore_errors=True))
