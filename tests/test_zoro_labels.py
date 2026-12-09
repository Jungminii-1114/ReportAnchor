import csv
import json
import tempfile
from pathlib import Path
from unittest import TestCase

from scripts import zoro_labels as z

INFOS = ("increase_reason", "essential_floor", "reducible_items")


def write_run(out: Path, labels: dict[str, list[tuple[str, str]]], picks: list[str], score: bool = True) -> str:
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
    if not score:
        return ""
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


class TestBestPickAndRuns(TestCase):
    def test_best_pick_metric_with_chance_and_rule(self):
        # 라벨러 둘 다 최선 B(essential_floor). 모델은 5건 중 4건에서 B를 고름.
        labels = {"a": [("A,B", "B")] * 5, "b": [("B,C", "B")] * 5}
        with tempfile.TemporaryDirectory() as tmp:
            report = write_run(Path(tmp), labels, ["essential_floor"] * 4 + ["reducible_items"])
        self.assertIn("- 모델 1순위 = 라벨러 최선: 4/5 (80%)", report)
        self.assertIn("- 무작위로 골랐을 때 기대: 33% (모델 +47%p)", report)
        self.assertIn("- 참고: 단순 규칙: 0/5 (0%)", report)  # 사유가 없으면 규칙은 increase_reason(A)

    def test_runs_of_one_labeler_combine_to_stable_labels(self):
        first = {"c0": {"allowed": {"x", "y"}, "best": "x"}, "c1": {"allowed": {"x"}, "best": "x"},
                 "r0": {"rule_agree": True}}
        second = {"c0": {"allowed": {"x"}, "best": "x"}, "c1": {"allowed": {"x", "y"}, "best": "y"},
                  "r0": {"rule_agree": False}}
        combined, stats = z.combine_runs([first, second])
        self.assertEqual(combined["c0"], {"allowed": {"x"}, "best": "x"})  # 허용은 교집합
        self.assertEqual(combined["c1"], {"allowed": {"x"}, "best": None})  # 최선이 바뀌면 최선 없음
        self.assertNotIn("r0", combined)  # 규칙 동의가 바뀌면 빼고 센다
        self.assertEqual(stats, {"model": 2, "best_same": 1, "allowed_same": 0, "rule": 1, "rule_same": 0})

    def test_plus_joined_runs_are_scored_as_one_labeler(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_run(out, {"a1": [("A,B", "B")] * 5, "a2": [("B", "B")] * 4 + [("A", "A")],
                            "b": [("B", "B")] * 5}, ["essential_floor"] * 5, score=False)
            z.score(out, [f"{out / 'a1.csv'}+{out / 'a2.csv'}", str(out / "b.csv")], None)
            report = (out / "score.md").read_text(encoding="utf-8")
        self.assertIn("- a1.csv+a2.csv 회차 간 일치: 최선 4/5, 허용 0/5", report)
        self.assertIn("- 모델 1순위 = 라벨러 최선: 4/4 (100%)", report)  # 최선이 바뀐 1건은 제외
        # 바뀐 1건은 허용도 교집합이 b와 겹치지 않아 허용 범위 없음으로 빠진다
        self.assertIn("- 애매·허용 범위 없음으로 제외: 1건", report)



class HeldoutSetTest(TestCase):
    def test_new_items_and_bounds_around_the_rule_threshold(self):
        dev = {(c["metric"], c["earlier"], c["bound"]) for c in z.build_cases(20261209)}
        held = z.build_cases(20261211, "heldout")
        self.assertEqual((len(held), sum(c["kind"] == "model" for c in held)), (77, 55))
        self.assertFalse(dev & {(c["metric"], c["earlier"], c["bound"]) for c in held})
        self.assertEqual({c.get("unit", z.UNIT) for c in held}, {"백만원", "억원"})
        below = above = 0
        for case in held:
            options = z.options_for(case)
            if case["kind"] == "model" and options.focus in ("freeze", "cut"):
                share = options.gap / abs(options.change)
                below += 0.4 < share < 0.5
                above += 0.5 < share < 0.6
        self.assertEqual((below, above), (6, 13))  # 기준(0.5배) 바로 아래 0.45배는 동결안 구간 6건, 위 0.55배는 동결안·절감 13건
