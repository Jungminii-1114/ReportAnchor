"""문서 팩 경로, 자료함 재사용, 오프라인 통합 채점 회귀 검사."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.parse import urlsplit

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))

import run_eval
import score
from harness.common import LABEL_FILES, check_run_identity, manifest_entries, read_jsonl, validate_questions, write_jsonl
from harness.engine import Engine
from harness.visuals import score_visuals, visual_blocks, visual_targets

PACKS = EVAL / "packs"
DIVERSE = PACKS / "diverse_h1_h6"
HELDOUT = PACKS / "heldout_u2_u8"


class PackManifestTests(unittest.TestCase):
    def test_public_documents(self):
        for pack, keys in [(DIVERSE, {"H1", "H2", "H3", "H4", "H5", "H6"}),
                           (HELDOUT, {"U2", "U3", "U7", "U8"})]:
            docs = manifest_entries(pack / "docs.json")
            self.assertEqual(set(docs), keys)
            for key, doc in docs.items():
                with self.subTest(key=key):
                    self.assertTrue({"file", "split", "title", "org", "domain", "pages", "sha256", "url"} <= doc.keys())
                    self.assertEqual(doc["split"], "heldout")
                    self.assertRegex(doc["file"], r"^pdfs/[^/\\]+\.pdf$")
                    self.assertRegex(doc["sha256"], r"^[a-fA-F0-9]{64}$")
                    if pack == HELDOUT:
                        self.assertTrue({"source_url", "visual_type_pages", "scan_pages"} <= doc.keys())
                    for field in ("url", "source_url"):
                        if field in doc:
                            url = urlsplit(doc[field])
                            self.assertEqual(url.scheme, "https")
                            self.assertTrue(url.hostname)

    def test_diverse_labels_reference_manifest(self):
        docs = manifest_entries(DIVERSE / "docs.json")
        labels = DIVERSE / "labels"
        questions = read_jsonl(labels / "questions.jsonl")
        self.assertEqual(len(questions), 37)
        self.assertEqual(validate_questions(questions, docs), [])
        for file, count in [("claims.jsonl", 20), ("table_cells.jsonl", 24)]:
            rows = read_jsonl(labels / file)
            self.assertEqual(len(rows), count)
            self.assertTrue(all(row["doc"] in docs for row in rows))

    def test_heldout_never_has_labels(self):
        self.assertFalse((HELDOUT / "labels").exists())
        self.assertEqual({file.name for file in HELDOUT.iterdir() if file.name != "pdfs"}, {"docs.json", "README.md"})
        self.assertFalse(list(HELDOUT.rglob("*.jsonl")))
        self.assertEqual(len(visual_targets(manifest_entries(HELDOUT / "docs.json"), [])), 19)

    def test_check_without_local_pdfs(self):
        with mock.patch.object(run_eval, "load_manifest", return_value={}), redirect_stdout(io.StringIO()):
            for pack in (DIVERSE, HELDOUT):
                self.assertEqual(run_eval.main(["--pack", str(pack), "check"]), 0)


class PackScoringTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pack = self.root / "pack"
        self.pack.mkdir()
        self.run = self.root / "run"
        self.run.mkdir()
        self.flags = ["--pack", str(self.pack), "--run-id", str(self.run), "--extractor", "pymupdf"]
        self.docs = {"A": dict(file="a.pdf", split="test", sha256="a" * 64, scan_pages=[2],
                               visual_type_pages={"chart": [1, 3], "table": [4]}),
                     "B": dict(file="b.pdf", split="test", sha256="b" * 64)}
        (self.pack / "docs.json").write_text(json.dumps(self.docs), encoding="utf-8")
        self.stdout = io.StringIO()
        self.enterContext(redirect_stdout(self.stdout))
        self.stderr = io.StringIO()
        self.enterContext(redirect_stderr(self.stderr))

    def test_parser_defaults_and_explicit_overrides(self):
        for base, flags in [(EVAL, []), (self.pack, self.flags)]:
            args = run_eval.parser().parse_args([*flags, "check"])
            self.assertEqual(Path(args.docs), base / "docs.json")
            for name, filename in LABEL_FILES.items():
                self.assertEqual(Path(getattr(args, name)), base / "labels" / filename)
        overrides = []
        for key in ("docs", *LABEL_FILES):
            overrides.extend([f"--{key}", f"custom-{key}"])
        for flags in (overrides + self.flags + ["check"], self.flags + ["check"] + overrides,
                      ["check", "--pack", str(self.pack)] + overrides):
            args = run_eval.parser().parse_args(flags)
            for key in ("docs", *LABEL_FILES):
                self.assertEqual(getattr(args, key), f"custom-{key}")

    def test_legacy_run_without_identity_scores_with_warning(self):
        cells = self.root / "cells.jsonl"
        write_jsonl(cells, [dict(cid="c", doc="A", page=1, value="12")])
        write_jsonl(self.run / "exp01_tables__ours.jsonl", [dict(doc="A", page_text={"1": "12"}, cells=[])])
        flags = ["tables", str(self.run), "--cells", str(cells)]
        self.assertEqual(score.main(flags), 0)
        self.assertIn("pack_identity.json", self.stderr.getvalue())
        with self.assertRaisesRegex(SystemExit, "pack_identity.json"):
            score.main(flags + ["--pack", str(self.pack)])
        legacy = json.loads((self.run / "scores.json").read_text(encoding="utf-8"))
        self.assertEqual(set(legacy), {"tables", "scorer_version"})
        self.assertFalse((self.run / "summary.json").exists())
        self.assertEqual(legacy["tables"]["ours"]["by_kind"], {"native": 1})

    def test_legacy_table_denominator_includes_missing_page_in_present_doc(self):
        cells = self.root / "cells.jsonl"
        write_jsonl(cells, [dict(cid="first", doc="A", page=1, value="12"),
                            dict(cid="second", doc="A", page=2, value="34"),
                            dict(cid="absent", doc="B", page=1, value="56")])
        write_jsonl(self.run / "exp01_tables__ours.jsonl", [
            dict(doc="A", page_text={"1": "12"}, cells=[dict(page=1, value="12")])])
        self.assertEqual(score.main(["tables", str(self.run), "--cells", str(cells)]), 0)
        data = json.loads((self.run / "scores.json").read_text(encoding="utf-8"))
        self.assertEqual(data["tables"]["ours"], dict(n=2, by_kind={"native": 0.5}, review_required_accuracy=None))

    def test_no_pack_custom_docs_then_legacy_claim_sheet_and_all(self):
        questions = self.root / "q.jsonl"
        write_jsonl(questions, [dict(qid="q1", doc_ids=["A"], task="T-01", question="값은?")])
        flags = ["--docs", str(self.pack / "docs.json"), "--questions", str(questions),
                 "--run-id", str(self.run), "--model", "mock", "agent", "--arm", "no-n03"]
        with mock.patch.object(run_eval, "load_manifest", return_value=self.docs), \
                mock.patch.object(run_eval, "_engine") as factory, mock.patch("harness.engine.git_commit", return_value="abc"):
            engine = factory.return_value.__enter__.return_value
            engine.settings = SimpleNamespace(pdf_extractor="pymupdf")
            engine.model_info.return_value = {}
            engine.ensure_documents.return_value = {"A": "doc_a"}
            engine.ask.return_value = dict(status="completed", wall_ms=10, result=dict(
                route="T-01", thread_status="complete", verified_claims=[dict(claim_text="9,999")]))
            self.assertEqual(run_eval.main(flags), 0)
            self.docs["A"]["sha256"] = "c" * 64
            (self.pack / "docs.json").write_text(json.dumps(self.docs), encoding="utf-8")
            self.assertEqual(run_eval.main(flags), 0)
            engine.ask.assert_called_once()
        identity = json.loads((self.run / "pack_identity.json").read_text(encoding="utf-8"))
        self.assertFalse(identity["uses_pack"])
        argv = ["--questions", str(questions), "--claims", str(self.root / "none"), "--cells", str(self.root / "none")]
        self.assertEqual(score.main(["claim-sheet", str(self.run)] + argv), 0)
        self.assertIn("9,999", (self.run / score.SHEET).read_text(encoding="utf-8-sig"))
        self.assertEqual(score.main(["all", str(self.run)] + argv), 0)
        self.assertIn("실험 04", (self.run / "report.md").read_text(encoding="utf-8"))
        with self.assertRaisesRegex(SystemExit, "SHA-256"):
            score.main(["all", str(self.run), "--pack", str(self.pack)])

    def test_no_pack_rejected_for_pack_run_without_identity_file(self):
        # pack_identity.json이 없어도 meta.json에 팩 기록이 있으면 팩 없이 이어 쓰거나 채점하지 않는다.
        self.run.mkdir(parents=True, exist_ok=True)
        (self.run / "meta.json").write_text(json.dumps({"runs": [dict(experiment="exp01_tables", pack_name="diverse_h1_h6")]}),
                                            encoding="utf-8")
        write_jsonl(self.run / "exp01_tables__ours.jsonl", [dict(doc="H2", page_text={}, cells=[])])
        with self.assertRaisesRegex(SystemExit, "diverse_h1_h6"):
            check_run_identity(self.run, None, self.pack / "docs.json", start=True)
        with self.assertRaisesRegex(SystemExit, "diverse_h1_h6"):
            check_run_identity(self.run, None, self.pack / "docs.json")
        self.assertEqual(read_jsonl(self.run / "exp01_tables__ours.jsonl")[0]["doc"], "H2")

    def test_score_path_overrides(self):
        docs = self.root / "override.json"
        docs.write_text(json.dumps({"A": {"file": "a.pdf", "sha256": "a" * 64}}), encoding="utf-8")
        check_run_identity(self.run, self.pack, docs, start=True)
        cells = self.root / "cells.jsonl"
        write_jsonl(cells, [dict(cid="c", doc="A", page=1, value="12")])
        write_jsonl(self.run / "exp01_tables__ours.jsonl", [dict(doc="A", page_text={"1": "12"}, cells=[])])
        flags = ["tables", str(self.run), "--cells", str(cells)]
        figures = self.root / "figures.jsonl"
        write_jsonl(figures, [dict(doc="A", page=1, keywords=["12"])])
        self.assertEqual(score.main(flags + ["--pack", str(self.pack), "--docs", str(docs), "--figures", str(figures)]), 0)
        data = json.loads((self.run / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(data["doc_ids"], ["A"])
        self.assertEqual(data["tables"]["ours"]["cell_lenient"], 0)
        self.assertEqual(data["figures"]["ours"]["keyword_coverage"], 0)
        self.assertEqual(data["figures"]["ours"]["n"], 1)

    def test_unlabeled_pack_scores_metadata_without_default_labels(self):
        check_run_identity(self.run, self.pack, self.pack / "docs.json", start=True)
        dump = dict(doc="A", visual_blocks=[dict(page=2, kind="ocr", text="본문")])
        write_jsonl(self.run / "exp01_tables__ours.jsonl", [dump])
        self.assertEqual(score.main(["all", str(self.run), "--pack", str(self.pack)]), 0)
        data = json.loads((self.run / "summary.json").read_text(encoding="utf-8"))
        self.assertNotIn("tables", data)
        figures = data["figures"]["ours"]
        self.assertEqual(data["doc_ids"], ["A"])
        self.assertEqual(figures["block_coverage"], 1)
        self.assertEqual(figures["missing_count"], 3)
        self.assertIsNone(figures["keyword_coverage"])
        self.assertEqual(figures["by_type"]["scan"]["block_coverage"], 1)

    def test_region_page_scope_and_empty_blocks(self):
        demo = SimpleNamespace(chunks=[], blocks={
            "p": dict(pdf_page=1, kind="text", text="native"),
            "r": dict(pdf_page=2, kind="region", text="단계 1"),
            "e": dict(pdf_page=3, kind="table", text=" | | "),
        })
        targets = visual_targets(self.docs, [dict(doc="A", page=2, keywords=["단계", "native"])])
        result = score_visuals(targets, {"A": dict(visual_blocks=visual_blocks(demo), result_pages=[1, 2, 3, 4]),
                                        "B": dict(visual_blocks=[dict(page=1, kind="figure", text="native")])})
        self.assertEqual(result["keyword_coverage"], 0.5)
        self.assertEqual(result["failure_rate"], 0.75)

    def test_mismatched_pack_rejected_before_resume_or_score(self):
        check_run_identity(self.run, DIVERSE, DIVERSE / "docs.json", start=True)
        path = self.run / "exp01_tables__ours.jsonl"
        write_jsonl(path, [dict(doc="H1", page_text={"1": "내용"})])
        before = path.read_bytes()
        flags = ["--pack", str(HELDOUT)]
        with self.assertRaisesRegex(SystemExit, "diverse_h1_h6.*heldout_u2_u8"):
            score.main(["all", str(self.run), *flags])
        with self.assertRaisesRegex(SystemExit, "diverse_h1_h6.*heldout_u2_u8"):
            run_eval.main([*flags, "--run-id", str(self.run), "tables", "--arm", "ours"])
        with self.assertRaisesRegex(SystemExit, "SHA-256"):
            score.main(["claim-sheet", str(self.run)])
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse((self.run / "summary.json").exists())
        self.assertFalse((self.run / score.SHEET).exists())

    def test_changed_sha_rejected_with_same_keys_and_pack(self):
        check_run_identity(self.run, self.pack, self.pack / "docs.json", start=True)
        self.docs["B"]["sha256"] = "f" * 64
        override = self.root / "other.json"
        override.write_text(json.dumps(self.docs), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "SHA-256"):
            score.main(["all", str(self.run), "--pack", str(self.pack), "--docs", str(override)])
        with self.assertRaisesRegex(SystemExit, "SHA-256"):
            run_eval.main([*self.flags, "--docs", str(override), "retrieval"])

    def test_partial_heldout_run_counts_only_returned_pages(self):
        docs = manifest_entries(HELDOUT / "docs.json")
        flags = ["--pack", str(HELDOUT), "--run-id", str(self.run), "--only", "U2"]
        engine = mock.MagicMock()
        engine.settings.pdf_extractor = "pymupdf"
        engine.ensure_documents.return_value = {"U2": "doc2"}
        engine.demo.return_value = SimpleNamespace(chunks=[], blocks={
            str(page): dict(pdf_page=page, kind="region", text="내용") for page in [5, 16, 48]})
        with mock.patch.object(run_eval, "load_manifest", return_value=docs), \
                mock.patch.object(run_eval, "_engine") as factory, mock.patch("harness.engine.git_commit", return_value="abc"):
            factory.return_value.__enter__.return_value = engine
            self.assertEqual(run_eval.main([*flags, "tables", "--arm", "ours"]), 0)
        engine.ensure_documents.assert_called_once_with({"U2": docs["U2"]})
        identity = json.loads((self.run / "pack_identity.json").read_text(encoding="utf-8"))
        self.assertEqual(identity["doc_ids"], sorted(docs))
        self.assertEqual(identity["doc_sha256"], {key: doc["sha256"] for key, doc in docs.items()})
        self.assertEqual(identity["pack_dir"], "eval/packs/heldout_u2_u8")
        self.assertEqual(score.main(["all", str(self.run), "--pack", str(HELDOUT)]), 0)
        data = json.loads((self.run / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(data["doc_ids"], ["U2"])
        figures = data["figures"]["ours"]
        self.assertEqual(figures["missing_doc_ids"], ["U3", "U7", "U8"])
        self.assertEqual((figures["n"], figures["missing_count"], figures["failure_count"]), (3, 16, 0))
        self.assertEqual(figures["failure_rate"], 0)

    def test_missing_table_cells_and_visual_pages_are_excluded(self):
        check_run_identity(self.run, self.pack, self.pack / "docs.json", start=True)
        write_jsonl(self.pack / "labels" / "table_cells.jsonl", [
            dict(cid=str(i), doc=doc, page=page, value="12") for i, (doc, page) in
            enumerate([("A", 1), ("A", 2), ("A", 3), ("B", 1)])])
        write_jsonl(self.run / "exp01_tables__ours.jsonl", [
            dict(doc="A", cells=[dict(page=1, value="12")], page_text={"1": "12", "2": ""})])
        self.assertEqual(score.main(["all", str(self.run), "--pack", str(self.pack)]), 0)
        data = json.loads((self.run / "summary.json").read_text(encoding="utf-8"))
        for section in ("tables", "figures"):
            arm = data[section]["ours"]
            self.assertEqual((arm["n"], arm["missing_count"], arm["failure_count"]), (2, 2, 1))
        self.assertEqual(data["tables"]["ours"]["value_recall_cells"], 0.5)
        self.assertEqual(data["figures"]["ours"]["failure_rate"], 0.5)

    def test_shared_cache_and_offline_scoring(self):
        labels = self.pack / "labels"
        question = dict(qid="q", task="T-01", question="값은?", doc_ids=["A"], gold={"key_facts": ["12"]},
                        evidence=[dict(page=4, terms=["12"])])
        write_jsonl(labels / "questions.jsonl", [question])
        write_jsonl(labels / "table_cells.jsonl", [dict(cid="c", doc="A", page=4, row=["가"], col=["나"], value="12")])
        write_jsonl(labels / "figures.jsonl", [dict(doc="A", page=1, keywords=[["추이", "현황"], "누락"],
                                                  entities=["서울"])])
        demo = SimpleNamespace(blocks={"ocr": dict(pdf_page=2, kind="text", extraction_method="easyocr", text="누락")},
                               chunks=[
            dict(chunk_id="f", pdf_pages=[1], text="[그림 메타데이터]",
                 figure_context=dict(observations=[dict(text="서울")], description=dict(text="현황"))),
            dict(chunk_id="blank", pdf_pages=[3], text="[그림 메타데이터]", figure_context=dict(kind="chart")),
            dict(chunk_id="t", pdf_pages=[4], text="가 12", table_context={"cells": [
                dict(value="12", row_header_path=["가"], column_header_path=["나"])]}),
        ])
        engine = mock.MagicMock()
        engine.__enter__.return_value = engine
        engine.settings = SimpleNamespace(pdf_extractor="pymupdf")
        engine.workspace = SimpleNamespace(retrieval_mode="bm25")
        engine.demo.return_value = demo
        engine.client.get.return_value.json.return_value = {"documents": [
            dict(document_version=entry["sha256"], document_id=key) for key, entry in self.docs.items()]}
        engine.ensure_documents.side_effect = lambda docs: Engine.ensure_documents(engine, docs)
        wrong_doc = dict(chunk_id="doc_" + "b" * 16 + ":1", pages=[4], text="12")
        results = dict(candidates=[wrong_doc], context=[wrong_doc])
        trace = dict(original=results, expansion=dict(triggered=False, result=results))
        with mock.patch("harness.engine.Engine", return_value=engine) as factory, \
                mock.patch("harness.engine.git_commit", return_value="abc"), \
                mock.patch("harness.tracing.retrieval_trace", return_value=trace), \
                mock.patch.object(run_eval, "load_manifest", return_value=self.docs):
            self.assertEqual(run_eval.main(self.flags + ["tables", "--arm", "ours"]), 0)
            self.assertEqual(run_eval.main(self.flags + ["retrieval"]), 0)
            self.assertEqual([call.args[1] for call in factory.call_args_list], [EVAL / ".library" / "pymupdf"] * 2)
            engine.client.post.assert_not_called()

        answer = dict(blocks=[dict(type="paragraph", segments=[dict(text="12", cite=[1])])],
                      citations=[dict(document_id="doc", page=4, quote="12")])
        write_jsonl(self.run / "exp04_agent__full.jsonl", [
            dict(qid="q", status="completed", documents={"doc": "A"},
                 result=dict(route="T-01", thread_status="complete", answer=answer))])
        self.assertEqual(score.main(["--pack", str(self.pack), "all", str(self.run)]), 0)
        summary = (self.run / "summary.json").read_text(encoding="utf-8")
        self.assertEqual((self.run / "scores.json").read_text(encoding="utf-8"), summary)
        data = json.loads(summary)
        self.assertEqual((data["pack_name"], data["pack_dir"], data["doc_ids"]), ("pack", "pack", ["A", "B"]))
        self.assertNotIn(self.root.name, summary)
        self.assertIn("pack_dir: pack", self.stdout.getvalue())
        self.assertEqual(data["tables"]["ours"]["cell_strict"], 1)
        figures = data["figures"]["ours"]
        self.assertEqual(figures["n"], 4)
        self.assertEqual(figures["failed_pages"], [dict(doc="A", page=3)])
        self.assertEqual(figures["entity_coverage"], 1)
        self.assertEqual(figures["keyword_coverage"], 0.5)
        self.assertEqual(data["retrieval"]["trace"]["baseline"]["hit@1"], 0)
        self.assertEqual(data["agent"]["full"]["citation_recall"], 1)
        self.assertEqual(data["agent"]["full"]["Task Success Rate"]["value"], 1)
