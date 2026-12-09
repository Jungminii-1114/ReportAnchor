import base64
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from eval.table_vlm_proto import kdtc, kopub, runner, synth
from eval.table_vlm_proto.extract_docling import DoclingSettings
from eval.table_vlm_proto.figures import VlmFigureAnalyzer
from eval.table_vlm_proto.path_b import VlmImageTableReader
from eval.table_vlm_proto.scorers import e2e_layer
from eval.table_vlm_proto.scorers.image_layer import score_image_tables
from eval.table_vlm_proto.table_build import make_cell
from eval.table_vlm_proto.vlm_client import CallStats, MockVlmClient, VlmResponseError


BBOX = [10, 10, 30, 30]


def _table(value, page=1):
    table_id = f"p{page:04d}_t01"
    cell = make_cell(table_id, 0, 0, value, bbox=BBOX, word_ids=[f"p{page:04d}_w0001"])
    return {"table_id": table_id, "page": page, "bbox": BBOX, "cells": [cell],
            "unit": {"text": "명", "bbox": BBOX}, "source_path": "pdf_text"}


def _record(table):
    page = table["page"]
    return {"pages": [page], "tables": [table], "master_tables": [table], "figures": [], "regions": [],
            "words_by_page": {str(page): [{"id": f"p{page:04d}_w0001", "text": table["cells"][0]["text"], "bbox": BBOX}]},
            "counts": {"table_regions": 1, "table_regions_with_vlm": 1},
            "errors": [], "schema_errors": [], "seconds": {"docling": 2, "pipeline": 1}}


def test_synthetic_manifest_paths_are_relative_to_its_directory(tmp_path, monkeypatch):
    corpus = tmp_path / "synth"
    corpus.mkdir()
    for filename in ("tables.pdf", "image_tables.pdf", "chart.png"):
        (corpus / filename).write_bytes(filename.encode())
    chart_gold = {"title": "이용 현황", "legend": [], "categories": [], "unit": "명", "printed_values": []}
    table = _table("100")
    gold = {"page": 1, "table_bbox": BBOX, "cells": table["cells"]}
    items = [{"id": "native", "kind": "table_pdf", "path": "tables.pdf", "gold": [gold]},
             {"id": "raster", "kind": "image_table_pdf", "path": "image_tables.pdf", "gold": [gold]},
             {"id": "chart", "kind": "chart_png", "path": "chart.png", "gold": chart_gold}]
    pdfs = []

    def process_pdf(ctx, pdf, pages, doc_id):
        assert pdf.parent == corpus
        assert pdf.read_bytes() == pdf.name.encode()
        assert pages == [1]
        pdfs.append(pdf.name)
        return _record(table)

    def rasterize(pdf, page, bbox, *, dpi):
        assert (pdf, page, bbox, dpi) == (corpus / "image_tables.pdf", 1, BBOX, 150)
        return pdf.read_bytes()

    def read_table(image, **kwargs):
        assert image == b"image_tables.pdf"
        return {"cells": table["cells"], "review": {}}

    def analyze(image, **kwargs):
        assert image == b"chart.png"
        return {"observations": [], "kind": "bar_chart", "review": {}, "description": None}

    monkeypatch.setattr(runner, "process_unit", process_pdf)
    monkeypatch.setattr(synth, "rasterize_region", rasterize)
    ctx = {"ck": runner.Checkpoints(tmp_path / "units"), "log": lambda _: None,
           "synth": {"dir": corpus, "items": items}, "image_reader": SimpleNamespace(read=read_table),
           "figure_analyzer": SimpleNamespace(analyze=analyze)}
    l1 = runner.layer1(ctx, [], tmp_path)
    l2 = runner.layer2(ctx, l1, tmp_path)
    assert pdfs == ["tables.pdf", "image_tables.pdf"]
    assert l1["unit_errors"] == l2["unit_errors"] == []
    assert l1["synth"]["summary"]["table_pdf"]["planb"]["value_match_rate"] == 1
    assert l2["image_tables"]["overall"]["numeric_exact"]["rate"] == 1
    assert l2["synthetic_charts"]["scores"]["count"] == 1


def test_checkpoints_isolate_errors_retry_and_replace_atomically(tmp_path, monkeypatch):
    original_replace = Path.replace
    replacements = []

    def replace(src, dst):
        assert src.parent == dst.parent
        assert src.suffix == ".tmp"
        new = json.loads(src.read_text(encoding="utf-8"))
        old = json.loads(dst.read_text(encoding="utf-8")) if dst.exists() else None
        replacements.append((dst.stem, old and old["status"], new["status"]))
        return original_replace(src, dst)

    def fail():
        raise ValueError("unit failed")

    def unexpected_compute():
        pytest.fail("a saved unit was recomputed")

    monkeypatch.setattr(Path, "replace", replace)
    ck = runner.Checkpoints(tmp_path, settings={"mode": "mock"})
    assert ck("layer/bad", fail)["error"] == "ValueError: unit failed"
    assert ck("layer/good", lambda: {"value": 3}, inputs=[1, 3])["value"] == 3
    assert ck.stats == {"computed": 2, "reused": 0, "errors": 1}

    ck = runner.Checkpoints(tmp_path, settings={"mode": "mock"})
    assert ck("layer/bad", unexpected_compute)["status"] == "error"
    assert ck("layer/good", unexpected_compute, inputs=[1, 3])["value"] == 3
    assert ck.stats == {"computed": 0, "reused": 2, "errors": 0}

    ck = runner.Checkpoints(tmp_path, retry_errors=True, settings={"mode": "mock"})
    assert ck("layer/good", unexpected_compute, inputs=[1, 3])["value"] == 3
    assert ck("layer/bad", lambda: {"value": 4})["value"] == 4
    assert ck.stats == {"computed": 1, "reused": 1, "errors": 0}
    assert replacements == [("bad", None, "error"), ("good", None, "ok"), ("bad", "error", "ok")]
    assert not list(tmp_path.rglob("*.tmp"))

    assert ck("layer/good", lambda: {"value": 5}, inputs=[1, 2, 3])["value"] == 5
    ck = runner.Checkpoints(tmp_path, settings={"mode": "live"})
    assert ck("layer/good", lambda: {"value": 6}, inputs=[1, 2, 3])["value"] == 6
    report_only = runner.Checkpoints(tmp_path, read_only=True, settings={"mode": "live"})
    assert report_only("layer/good", unexpected_compute, inputs=[1, 2, 3])["value"] == 6
    assert report_only("layer/good", unexpected_compute, inputs=[1, 2])["status"] == "fingerprint_mismatch"
    assert report_only("layer/missing", unexpected_compute)["status"] == "missing_checkpoint"


def test_kdoc_runner_keeps_original_page_number(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    for name in ("a.pdf", "b.pdf"):
        (pdf_dir / name).touch()

    def process_pdf(ctx, pdf, pages, doc_id):
        assert (pdf.parent, pages, doc_id) == (pdf_dir, [1], pdf.stem)
        return _record(_table("100" if doc_id == "a" else "200"))

    monkeypatch.setattr(runner, "process_unit", process_pdf)
    ctx = {"ck": runner.Checkpoints(tmp_path / "units"), "log": lambda _: None,
           "kdoc": {"dir": tmp_path, "pdfs": ["a.pdf", "b.pdf"], "tests": [
               {"pdf": "a.pdf", "page": 1, "cell": "100"},
               {"pdf": "b.pdf", "page": 1, "cell": "200"},
               {"pdf": "b.pdf", "page": 1, "cell": "100"},
               {"pdf": "a.pdf", "page": 2, "cell": "100"}]}}
    result = runner.layer1(ctx, [], tmp_path)
    assert result["unit_errors"] == []
    for side in ("planb", "master_emulation"):
        assert result["kdoc"][side]["tests"] == 4
        assert result["kdoc"][side]["passed"] == 2
        assert result["kdoc"][side]["cell_not_found"] == 2


def test_document_units_keep_word_evidence_separate_and_only_retain_totals():
    first, second = _table("100"), _table("200")
    rec_a, rec_b = _record(first), _record(second)
    rec_a["counts"]["vlm_target_regions"] = 3
    agg = runner._table_aggregate()
    runner._accumulate(agg, rec_a)
    runner._accumulate(agg, rec_b)
    pair = runner._layer_pair(agg)
    result = pair["planb"]
    assert result["cell_links"]["linked"] == 2
    assert result["cell_links"]["value_grounded"] == 2
    assert result["hard_gate"]["mixed_header_violations"] == 0
    assert first["table_id"] == second["table_id"] == "p0001_t01"
    assert "words" not in agg and "table_id" not in json.dumps(agg)
    assert pair["planb"]["table_regions"] == 2
    assert pair["planb"]["vlm_target_regions"] == 4
    assert pair["planb"]["vlm_call_ratio"] == 0.5
    assert pair["master_emulation"]["seconds_per_page"] is None


def test_report_displays_actual_layer1_and_layer2_scores(tmp_path):
    table = _table("100")
    agg = runner._table_aggregate()
    runner._accumulate(agg, _record(table))
    pair = runner._layer_pair(agg)
    image = score_image_tables([{"id": "t", "pred_cells": table["cells"], "gold_cells": table["cells"], "seconds": 0.5}])
    grids = runner._synth_summary([{"planb": {"value_match_rate": 0.75, "numeric_match_rate": 0.5,
                                             "header_attribution_rate": 1}, "master_emulation": None,
                                    "planb_unit_ok": True, "planb_title_ok": True, "planb_source_path": "pdf_text"}])
    metrics = {"tier": "quick", "started": "2026-12-09 00:00:00", "vlm_mode": "mock", "model": "mock",
               "docling": DoclingSettings().as_dict(), "vlm_calls": CallStats().as_dict(),
               "layer1": {"multipage": [], "multipage_scores": pair, "synth": {"summary": {"table_pdf": grids}}},
               "layer2": {"image_tables": {"overall": image, "by_slice": {"synthetic": image}}}}
    report = runner.write_report(tmp_path, metrics).read_text(encoding="utf-8")
    assert "| 셀 원문 연결률 (단어 ID+bbox로 PDF와 일치) | 100.0% | 100.0% |" in report
    assert "| 단위 보유율 (글자+bbox) | 100.0% | 100.0% |" in report
    assert "| 쪽당 처리 초 (Docling 포함) | 3.00 | Docling 공유(별도 측정 안 함) |" in report
    assert "| 칸 값 일치율 | 75.0% | - |" in report
    assert "| 전체 | 성공 항목 기준 | 1 | - | 1.000 | 1.000 | 100.0% (1/1) | 0.000 | 0.5 |" in report


@pytest.mark.parametrize(("cli_options", "expected"), [
    ([], {"think": False, "num_predict": 16384}),
    (["--think", "on", "--num-predict", "1024"], {"think": True, "num_predict": 1024}),
    (["--think", "default"], {"think": None, "num_predict": 16384}),
])
def test_cli_passes_generation_options(tmp_path, monkeypatch, cli_options, expected):
    calls = []

    def cloud_client(*, think, num_predict, **kwargs):
        calls.append({"think": think, "num_predict": num_predict})
        assert kwargs["allow_live"] is False
        return object()

    monkeypatch.setattr(runner, "OllamaCloudVlmClient", cloud_client)
    monkeypatch.setattr(runner, "BENCH_DIR", tmp_path)
    assert runner.main(["--only-docs", "none", "--no-synth", "--layers", "1", *cli_options]) == 0
    assert calls == [expected]


@pytest.mark.parametrize("supports_num_predict", [True, False])
def test_cli_omits_unsupported_client_options(tmp_path, monkeypatch, supports_num_predict):
    calls = []

    def client_with_token_limit(*, num_predict, **kwargs):
        assert "think" not in kwargs
        calls.append(num_predict)
        return object()

    def client_without_options(**kwargs):
        assert "think" not in kwargs and "num_predict" not in kwargs
        calls.append(None)
        return object()

    monkeypatch.setattr(runner, "OllamaCloudVlmClient", client_with_token_limit if supports_num_predict else client_without_options)
    monkeypatch.setattr(runner, "BENCH_DIR", tmp_path)
    assert runner.main(["--only-docs", "none", "--no-synth", "--layers", "1", "--think", "on", "--num-predict", "1024"]) == 0
    assert calls == [1024 if supports_num_predict else None]


def test_report_separates_figure_verification_and_pipeline_errors(tmp_path):
    first = {"kind": "data_label", "origin": "printed_label", "text": "숫자 100", "value": "100"}
    observations = [dict(first, verified_in_pdf=True), dict(first, verified_in_pdf=False),
                    dict(first, verified_in_pdf=None), first]
    figure = {"kind": "bar_chart", "figure_id": "f1", "source_path": "image_model",
              "review": {"status": "needs_source_check"}, "observations": observations}
    figures = runner.figure_summary([figure])
    assert figures["printed_label_checkable"] == 2
    assert figures["printed_label_verified_in_pdf"] == 1
    assert figures["printed_label_mismatched"] == 1
    assert figures["printed_label_uncheckable"] == 2

    stats = CallStats()
    stats.note("image_table", "errors")
    stats.note("figure_observations", "errors")
    stats.note("image_table", "errors")
    stats.note("chart_qa", "mock")
    doc = {"id": "new", "pages": 1, "tables": 0, "figures": 0, "errors": 6, "failed_units": [],
           "counts": {"image_table_failed": 2, "figure_failed": 0, "repair_failed": 4}}
    metrics = {"tier": "quick", "started": "2026-12-09 00:00:00", "vlm_mode": "mock", "model": "mock",
               "docling": DoclingSettings().as_dict(), "vlm_calls": stats.as_dict(),
               "layer1": {"multipage": [doc, dict(doc, id="old", counts={})]},
               "layer2": {"image_tables": {}, "real_figures": figures}}
    report = runner.write_report(tmp_path, metrics).read_text(encoding="utf-8")
    assert "VLM 작업별 오류(이번 실행) 3건 · `figure_observations` 1건 · `image_table` 2건" in report
    assert "| 이미지 표 실패 | 그림 분석 실패 | 구조 보정 실패 |" in report
    assert "| new | 1 | 0 | 0 | 0 | 0/0/0 | 0 | 0/0 | 6 | 0 | 2 | 0 | 4 |" in report
    assert "| old | 1 | 0 | 0 | 0 | 0/0/0 | 0 | 0/0 | 6 | 0 | - | - | - |" in report
    assert "PDF 확인됨 1개 · 불일치 1개 · 확인 불가 2개" in report


def test_layer2_scores_failures_and_reuses_rejected_legacy_units(tmp_path, monkeypatch):
    for name in ("ko-ok.png", "ko-bad.png", "tables.pdf", "chart-ok.png", "chart-bad.png"):
        (tmp_path / name).write_bytes(name.encode())
    good = _table("10")["cells"]
    bad = good + [make_cell("p0001_t01", 0, 1, "20")]
    chart_gold = {"title": "기준", "printed_values": [{"value": "10", "category": "북부"}]}
    items = [{"id": "synth", "kind": "image_table_pdf", "path": "tables.pdf", "gold": [
        {"page": 1, "table_bbox": BBOX, "cells": good}, {"page": 2, "table_bbox": BBOX, "cells": bad},
    ]}] + [{"id": name, "kind": "chart_png", "path": f"{name}.png", "gold": chart_gold}
           for name in ("chart-ok", "chart-bad")]
    koocr = [{"id": name, "image": f"{name}.png", "slice": "koocr", "truth": {"rows": [[{"text": v} for v in values]]}}
             for name, values in [("ko-ok", ["10"]), ("ko-bad", ["10", "20"]), ("ko-missing", ["10"])]]

    def table_response(req):
        if b"ok" in req.images[0]:
            return {"html": "<table><tr><td>10</td></tr></table>"}
        raise VlmResponseError("empty content")

    def figure_response(req):
        if b"ok" in req.images[0]:
            return {"kind": "bar_chart", "title": "기준", "data_labels": [{"value": "10", "category": "북부"}]}
        raise VlmResponseError("empty content")

    def failed_description(req):
        raise VlmResponseError("description failure")

    monkeypatch.setattr(synth, "rasterize_region", lambda pdf, page, bbox, *, dpi: b"ok" if page == 1 else b"bad")
    client = MockVlmClient({"image_table": table_response, "figure_observations": figure_response,
                            "figure_description": failed_description})
    ck = runner.Checkpoints(tmp_path / "units")
    ctx = {"ck": ck, "log": lambda _: None, "koocr": {"dir": tmp_path, "records": koocr},
           "synth": {"dir": tmp_path, "items": items}, "image_reader": VlmImageTableReader(client),
           "figure_analyzer": VlmFigureAnalyzer(client)}
    result = runner.layer2(ctx, {}, tmp_path)
    tables = result["image_tables"]
    assert tables["failed"] == 3
    assert tables["overall"]["count"] == 2
    assert tables["overall"]["teds"] == 1
    assert tables["overall"]["numeric_exact"]["rate"] == 1
    assert tables["with_failures"]["overall"] == {
        "count": 5, "failed": 3, "teds": 0.4, "teds_structure_only": 0.4,
        "numeric_exact": {"matched": 2, "numeric_slots": 7, "rate": 2 / 7},
    }
    assert tables["with_failures"]["by_slice"]["koocr"]["failed"] == 2
    assert tables["with_failures"]["by_slice"]["synth_image_table"]["failed"] == 1
    charts = result["synthetic_charts"]
    assert charts["failed"] == 1
    assert charts["scores"]["observation_f1"]["by_kind"]["data_label"]["recall"] == 1
    assert charts["scores_with_failures"]["observation_f1"]["by_kind"]["data_label"]["recall"] == 0.5
    assert [(chart["id"], chart["status"]) for chart in result["_charts"]] == [("chart-ok", "ok"), ("chart-bad", "error")]
    assert result["_charts"][1]["observations"] == []
    assert ck.stats["errors"] == 3
    assert {e["status"] for e in result["unit_errors"]} == {"error", "missing_image"}
    payload = json.loads((tmp_path / "layer2_items.json").read_text(encoding="utf-8"))
    assert [t["id"] for t in payload["image_tables"] if t["status"] != "ok"] == ["ko-bad", "ko-missing", "l2_synth_table/synth_p2"]
    assert [c["id"] for c in payload["charts"] if c["status"] != "ok"] == ["chart-bad"]

    metrics = {"tier": "quick", "started": "2026-12-09 00:00:00", "vlm_mode": "mock", "model": "mock",
               "docling": DoclingSettings().as_dict(), "vlm_calls": client.stats.as_dict(), "layer2": result}
    report = runner.write_report(tmp_path, metrics).read_text(encoding="utf-8")
    assert "| 전체 | 성공 항목 기준 | 2 | 3 | 1.000 | 1.000 | 100.0% (2/2) |" in report
    assert "| 전체 | 실패=0점 포함 | 5 | 3 | 0.400 | 0.400 | 28.6% (2/7) |" in report
    assert "합성 차트 2개(실패 1개)" in report
    assert "인쇄 숫자 라벨 일치 50.0% (1/2)" in report

    for key in ("l2_synth_table/synth_p2", "l2_chart/chart-bad"):
        path = ck.path(key)
        old = json.loads(path.read_text(encoding="utf-8"))
        assert old["status"] == "error"
        old["status"] = "ok"
        del old["error"]
        path.write_text(json.dumps(old), encoding="utf-8")
    ctx.update(ck=runner.Checkpoints(tmp_path / "units", read_only=True), image_reader=None, figure_analyzer=None)
    reused = runner.layer2(ctx, {}, tmp_path)
    assert ctx["ck"].stats == {"computed": 0, "reused": 7, "errors": 0}
    assert reused["image_tables"] == tables
    assert reused["synthetic_charts"] == charts


def test_layer3_uses_shared_captions_and_independent_gold(tmp_path, monkeypatch):
    original_index = e2e_layer.Bm25Index
    indexed = []

    def index(corpus):
        indexed.append(corpus.copy())
        return original_index(corpus)

    monkeypatch.setattr(e2e_layer, "Bm25Index", index)
    chart = {"id": "chart", "gold": {"title": "상반기 예산", "legend": ["예산", "정비"],
                                     "categories": ["시설", "상반기"], "unit": "억원",
                                     "printed_values": [{"value": "100"}]},
             "observations": [{"origin": "printed_label", "text": "정비 시설 999", "value": "999"}],
             "description": "단위 억원"}
    result = runner.layer3({}, {}, {"_charts": [chart]}, tmp_path)["synthetic_charts"]
    assert indexed == [{"chart": "상반기 예산 정비 시설 999 단위 억원"}, {"chart": "상반기 예산"}]
    assert result["rows"][0]["query"] == "정비 시설 억원"
    assert result["rows"][0]["answer_numbers_not_in_gold"] == ["999"]
    assert result["printed_numbers_not_in_gold"] == 1
    assert result["recall5_with_metadata"] == 1
    assert result["recall5_without_metadata"] == 0


def test_kopub_local_parquet_resumes_each_column_by_row_group(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.parquet"
    pq.write_table(pa.Table.from_pylist([
        {"text": text, "image": {"bytes": f"image {i}".encode()}}
        for i, text in enumerate(["abcd", "efgh", "jklm", "uvwx", "wxyz", "mnop"])
    ]), corpus, row_group_size=2)
    pq.write_table(pa.Table.from_pylist([
        {"query": "abcd", "ground_truth": [0], "type": "text", "domain": "a"},
        {"query": "qrst jklm", "ground_truth": [2, 0], "type": "visual", "domain": "a"},
        {"query": "wxyz", "ground_truth": [4], "type": "cross", "domain": "b"},
    ]), tmp_path / "SDS-KoPub-QA.parquet")
    pq.write_table(pa.Table.from_pylist([
        {"file_id": "a", "page_indices": [2, 0, 1], "query_indices": [0, 1]},
        {"file_id": "b", "page_indices": [3, 4, 5], "query_indices": [2]},
    ]), tmp_path / "SDS-KoPub-annotations.parquet")
    assert kopub.page_map(kopub.load_qa(tmp_path)[1])[1] == {"a": [0, 1, 2], "b": [3, 4, 5]}

    reads = []
    interrupt = {("text", 1), ("image", 1)}
    original_parquet_file = pq.ParquetFile

    class InterruptedParquetFile(original_parquet_file):
        def iter_batches(self, *, row_groups, columns, **kwargs):
            event = (columns[0], row_groups[0])
            reads.append(event)
            if event in interrupt:
                interrupt.remove(event)
                raise OSError("interrupted read")
            return super().iter_batches(row_groups=row_groups, columns=columns, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", InterruptedParquetFile)
    monkeypatch.setattr(kopub, "sleep", lambda _: None)
    analyzed = []

    def analyze(image, *, figure_id, page, bbox, kind_hint):
        assert kind_hint is None
        analyzed.append((figure_id, page, image))
        return {"observations": [{"text": "qrst"}] if image == b"image 0" else [],
                "description": {"text": "description"}, "review": {"status": "ok"}}

    def run(ck, corpus_file=lambda: corpus.open("rb"), *, read_only=False):
        ctx = {"figure_analyzer": SimpleNamespace(analyze=analyze), "checkpoint": ck}
        return kopub.run(ctx, per_domain=2, top_k=1, out_dir=tmp_path, base=tmp_path,
                         corpus_file=corpus_file, read_only=read_only, log=lambda _: None)

    ck = runner.Checkpoints(tmp_path / "units")
    result = run(ck)
    assert reads == [("text", 0), ("text", 1), ("text", 1), ("text", 2),
                     ("image", 0), ("image", 1), ("image", 1), ("image", 2)]
    assert (tmp_path / "images" / "0.img").read_bytes() == b"image 0"
    assert analyzed == [("kp00000", 1, b"image 0"), ("kp00002", 3, b"image 2"), ("kp00004", 2, b"image 4")]
    assert result["queries"] == result["candidate_pages"] == result["analyzed_pages"] == 3
    visual = result["by_type"]["visual"]
    assert visual["candidate_recall"] == 0.5
    assert visual["recall1_text"] == visual["recall1_obs"] == 0.5
    assert visual["recall3_text"] == visual["recall3_obs"] == 1.0
    assert visual["recall5_text"] == visual["recall5_obs"] == 1.0
    assert result["unit_errors"] == []
    assert len(json.loads((tmp_path / "layer3_kopub_rows.json").read_text(encoding="utf-8"))) == 3

    def unexpected_open():
        pytest.fail("cached row groups should not reopen the corpus")

    for read_only in (False, True):
        ck = runner.Checkpoints(tmp_path / "units", read_only=read_only)
        assert run(ck, unexpected_open, read_only=read_only) == result
        assert ck.stats == {"computed": 0, "reused": 3, "errors": 0}
    assert len(analyzed) == 3


def test_kdtc_load_select_ask_and_score(tmp_path):
    path = tmp_path / "bench.tsv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["index", "category", "question", "A", "B", "C", "D", "answer", "image"])
        image = base64.b64encode(b"chart bytes").decode()
        for index, category, answer in [("1", "표", "B"), ("2", "표", "A"), ("3", "그림", "B"), ("4", "문서", "C")]:
            writer.writerow([index, category, f"질문 {index}", "가", "나", "다", "라", answer, image])

    def respond(req):
        assert req.images == [b"chart bytes"]
        assert req.model == "mock-model"
        assert "B. 나" in req.prompt
        if "질문 4" in req.prompt:
            raise VlmResponseError("invalid response")
        return {"answer": " b " if "질문 1" in req.prompt else "Banana"}

    items = kdtc.load_items(path)
    assert len(kdtc.select(items, None)) == 4
    chosen = kdtc.select(items, 1)
    assert [item["index"] for item in chosen] == ["1", "3", "4"]
    client = MockVlmClient({"chart_qa": respond})
    rows = [kdtc.ask(client, item, "mock-model") for item in chosen[:2]]
    assert [row["pred"] for row in rows] == ["B", None]
    with pytest.raises(VlmResponseError, match="invalid response"):
        kdtc.ask(client, chosen[2], "mock-model")
    assert kdtc.score(rows) == {"items": 2, "accuracy": 0.5, "invalid_answers": 1,
                                "by_category": {"그림": {"items": 1, "accuracy": 0},
                                                "표": {"items": 1, "accuracy": 1}}}
