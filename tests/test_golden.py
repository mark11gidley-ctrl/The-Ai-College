"""Golden-file test: redaction output must match the reviewed golden file exactly."""
import json
from pathlib import Path

from aistudio.data import Record
from aistudio.data.clean import redact

GOLDEN = Path(__file__).with_name("golden") / "redaction.json"


def test_redaction_matches_golden_file():
    for case in json.loads(GOLDEN.read_text(encoding="utf-8")):
        out, counts = redact([Record(text=case["input"], label="x")])
        assert out[0].text == case["output"], case["input"]
        assert {k: v for k, v in counts.items() if v} == case["counts"], case["input"]
