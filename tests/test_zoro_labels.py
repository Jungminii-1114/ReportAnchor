import csv
import json
import tempfile
from pathlib import Path
from unittest import TestCase

from scripts import zoro_labels as z

INFOS = ("increase_reason", "essential_floor", "reducible_items")


def write_run(out: Path, labels: dict[str, list[tuple[str, str]]], picks: list[str]) -> str:
    """Five 3-candidate model cases (A,B,C = INFOS); labels: name -> [(allowed, best)]; picks: model action per case."""
    cases = [{"case_id": f"c{i}", "kind": "model", "focus": "freeze", "letters": dict(zip("ABC", INFOS))}
             for i in range(len(picks))]
    (out / "cases.json").write_text(json.dumps({"cases": cases}), encoding="utf-8")
    (out / "model_choices.json").write_text(json.dumps({"results": {
        f"c{i}": {"action": pick, "probabilities": {pick: 0.9}, "low_confidence": False, "violation": False}
        for i, pick in enumerate(picks)}}), encoding="utf-8")
    paths = []
    for name, rows in labels.items():
        path = out / f"{name}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["case_id", *z.LABEL_COLUMNS])
            for i, (allowed, best) in enumerate(rows):
                writer.writerow([f"c{i}", allowed, best, "보통", "이유", "", ""])
        paths.append(path)
    z.score(out, paths, None)
    return (out / "score.md").read_text(encoding="utf-8")


class TestPassBar(TestCase):
    def run_case(self, labels, picks):
        with tempfile.TemporaryDirectory() as tmp:
            return write_run(Path(tmp), labels, picks)

    def test_narrow_agreeing_labels_pass_at_the_fixed_80_percent(self):
        # 두 라벨러가 같은 하나만 허용 → 상호 적중 100%. 예전 식이면 합격선이 100%가 돼 4/5로 미달이었다.
        labels = {"a": [("B", "B")] * 5, "b": [("B", "B")] * 5}
        report = self.run_case(labels, ["essential_floor"] * 4 + ["increase_reason"])
        self.assertIn("4/5 (80%) · 합격선 80% → **통과**", report)
        self.assertIn("무작위로 골랐을 때 기대 적중: 33%", report)

    def test_below_80_percent_fails(self):
        labels = {"a": [("B", "B")] * 5, "b": [("B", "B")] * 5}
        report = self.run_case(labels, ["essential_floor"] * 3 + ["increase_reason"] * 2)
        self.assertIn("→ **미달**", report)

    def test_labels_that_allow_everything_are_undecidable_and_flagged(self):
        labels = {"wide_a": [("A,B,C", "B")] * 5, "wide_b": [("A,B,C", "A")] * 5}
        report = self.run_case(labels, ["reducible_items"] * 5)
        self.assertIn("**판정 불가** (허용 범위가 넓어 무작위로 골라도 100% 적중)", report)
        self.assertIn("모든 후보를 허용한 사례: wide_a.csv 5/5, wide_b.csv 5/5", report)
        self.assertIn("⚠ wide_a.csv의 허용 범위가 넓어요", report)

    def test_violation_fails_even_with_every_hit(self):
        labels = {"a": [("B", "B")] * 5, "b": [("B", "B")] * 5}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_run(out, labels, ["essential_floor"] * 5)
            choices = json.loads((out / "model_choices.json").read_text())
            choices["results"]["c0"]["violation"] = True
            (out / "model_choices.json").write_text(json.dumps(choices))
            z.score(out, [out / "a.csv", out / "b.csv"], None)
            self.assertIn("**미달** (제약 위반)", (out / "score.md").read_text(encoding="utf-8"))

    def test_rule_baseline_follows_the_stated_reason(self):
        case = {"letters": dict(zip("ABC", INFOS))}
        self.assertEqual(z.rule_pick({**case, "reason": {"text": "증액"}}), "essential_floor")
        self.assertEqual(z.rule_pick(case), "increase_reason")
        self.assertEqual(z.rule_pick({"letters": {"A": "reducible_items", "B": "essential_floor"}}), "essential_floor")
