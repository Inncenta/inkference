"""Golden comparison against Ollama 0.40.17 (slow: whole model, ~3 minutes). Run with: pytest -m slow -s"""
import json
from pathlib import Path

import pytest

from compare_golden import TARGETS, case_line, evaluate_case, summarize

GOLDEN = Path(__file__).resolve().parents[1] / "golden/ollama-0.40.17"


@pytest.mark.slow
def test_golden_targets(model):
    cases = [evaluate_case(model, json.loads(p.read_text())) for p in sorted(GOLDEN.glob("*.json"))]
    for c in cases:
        print(case_line(c))
    agg = summarize(cases)
    print({k: v for k, v in agg.items() if k != "pass"})
    failed = {k: agg[k] for k, ok in agg["pass"].items() if not ok}
    assert not failed, f"missed targets {failed} (targets {TARGETS})"
