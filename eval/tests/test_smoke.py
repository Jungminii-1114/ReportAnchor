"""하니스 전체 경로 확인: 합성 PDF → 자료함 추출 → 검색 추적·앱 질의(모의 모델) → 채점 보고서.

실제 모델 서버에는 연결하지 않는다(백엔드 테스트의 FakeOllama). 실행: python -m unittest discover -s eval/tests
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

EVAL = Path(__file__).resolve().parents[1]
REPO = EVAL.parent
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(REPO / "prototype" / "backend" / "tests"))
sys.path.insert(0, str(REPO / "prototype" / "backend"))
sys.path.insert(0, str(REPO))

import httpx  # noqa: E402
from ollama_fake import SUPPORTED_CLAIM, FakeOllama, make_pdf  # noqa: E402

import run_eval  # noqa: E402
import score  # noqa: E402
from harness.common import read_jsonl  # noqa: E402


class SmokeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "pdfs").mkdir()
        (self.tmp / "pdfs" / "d1.pdf").write_bytes(make_pdf())
        (self.tmp / "docs.json").write_text(json.dumps({"D1": {"file": "pdfs/d1.pdf", "split": "dev"}}), encoding="utf-8")
        questions = [
            {"qid": "q1", "doc_ids": ["D1"], "split": "dev", "task": "T-01", "evidence_type": "table", "answerable": "yes",
             "question": "2024년 경상운영비는 얼마인가?", "gold": {"key_facts": [["4,532"]]},
             "evidence": [{"page": 1, "terms": [["경상운영비"], ["4,532"]]}]},
            {"qid": "q2", "doc_ids": ["D1"], "split": "dev", "task": "T-01", "evidence_type": "table", "answerable": "yes",
             "question": "작년 기관 운영 예산은?", "paraphrase_of": "q1", "gold": {"key_facts": [["4,532"]]},
             "evidence": [{"page": 1, "terms": [["경상운영비"], ["4,532"]]}]},
        ]
        (self.tmp / "q.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions), encoding="utf-8")
        self.common = ["--docs", str(self.tmp / "docs.json"), "--questions", str(self.tmp / "q.jsonl"),
                       "--library", str(self.tmp / "lib"), "--extractor", "pymupdf", "--run-id", "smoke"]
        self.run_dir = EVAL / "runs" / "smoke"
        self.addCleanup(lambda: __import__("shutil").rmtree(self.run_dir, ignore_errors=True))
        env = {k: v for k, v in os.environ.items() if not k.startswith(("REPORTANCHOR_", "OLLAMA_"))}
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_end_to_end(self):
        self.assertEqual(run_eval.main(self.common + ["check"]), 0)
        self.assertEqual(run_eval.main(self.common + ["retrieval"]), 0)
        trace = read_jsonl(self.run_dir / "exp02_retrieval__trace.jsonl")
        self.assertEqual(len(trace), 2)
        self.assertTrue(trace[0]["trace"]["original"]["candidates"])

        fake = FakeOllama()
        args = run_eval.parser().parse_args(self.common + ["--provider", "local", "--model", "mock", "agent", "--arm", "no-n03"])
        args.transport = httpx.MockTransport(fake)
        fake.claims = [(SUPPORTED_CLAIM, True), ("2024년 경상운영비는 9,999백만원이다.", True)]
        fake.verdicts = {"2024년 경상운영비는 9,999백만원이다.": ("contradicted", "값이 다름")}
        self.assertEqual(args.func(args), 0)
        runs = read_jsonl(self.run_dir / "exp04_agent__no-n03.jsonl")
        self.assertEqual({r["qid"] for r in runs}, {"q1", "q2"})
        published = [c["claim_text"] for r in runs for c in r["result"]["verified_claims"]]
        self.assertIn("2024년 경상운영비는 9,999백만원이다.", published)  # N-03을 끄면 반박될 주장도 공개된다
        self.assertEqual(fake.kinds().count("N-03"), 0)

        # 같은 명령을 다시 실행하면 이미 끝난 질문은 건너뛴다
        self.assertEqual(args.func(args), 0)
        self.assertEqual(len(read_jsonl(self.run_dir / "exp04_agent__no-n03.jsonl")), 2)

        argv = ["--questions", str(self.tmp / "q.jsonl"), "--claims", str(self.tmp / "none"), "--cells", str(self.tmp / "none")]
        self.assertEqual(score.main(["claim-sheet", str(self.run_dir)] + argv), 0)
        sheet = (self.run_dir / score.SHEET).read_text(encoding="utf-8-sig")
        self.assertIn("9,999", sheet)
        self.assertEqual(score.main(["all", str(self.run_dir)] + argv), 0)
        report = (self.run_dir / "report.md").read_text(encoding="utf-8")
        self.assertIn("실험 02", report)
        self.assertIn("실험 04", report)


if __name__ == "__main__":
    unittest.main()
