"""코어 모듈 테스트: VLM 클라이언트, 스키마 검증, 경로 판정, 경로 A, 구조 보정, 처리 흐름."""
import json
import urllib.error

import pymupdf
import pytest

from eval.table_vlm_proto import vlm_client as vc
from eval.table_vlm_proto.common import page_words
from eval.table_vlm_proto.path_a import build_table
from eval.table_vlm_proto.repair_structure import repair_table, validate_response, word_listing
from eval.table_vlm_proto.route import route_page
from eval.table_vlm_proto.schema_validator import validate
from eval.table_vlm_proto.table_build import empty_document, make_cell

from _tvp_fixtures import docling_page, fixture_pages, make_table_pdf


def wrap(tables=(), figures=()):
    d = empty_document("t", "0" * 64, [1])
    d["tables"], d["figures"] = list(tables), list(figures)
    return d


# ---------------- VLM 클라이언트 ----------------

def _envelope(obj):
    return json.dumps({"message": {"content": json.dumps(obj)}, "prompt_eval_count": 10, "eval_count": 5}).encode()


def test_live_call_blocked_by_default(tmp_path):
    client = vc.OllamaCloudVlmClient(cache=vc.DiskCache(tmp_path))
    with pytest.raises(vc.LiveCallBlocked):
        client.complete(vc.VlmRequest("image_table", "p", [b"img"]))


def test_cache_prevents_duplicate_calls_and_hides_key(tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "secret-key-123")
    calls = []

    def transport(url, body, headers, timeout):
        calls.append((url, headers))
        assert json.loads(body)["model"] == "deepseek-v4.1-flash"
        return _envelope({"ok": 1})

    client = vc.OllamaCloudVlmClient(cache=vc.DiskCache(tmp_path), allow_live=True, transport=transport)
    req = vc.VlmRequest("figure_description", "설명", [b"img"])
    r1 = client.complete(req)
    r2 = client.complete(vc.VlmRequest("figure_description", "설명", [b"img"]))
    assert (r1.source, r2.source, r2.data) == ("live", "cache", {"ok": 1})
    assert len(calls) == 1 and calls[0][0] == "https://ollama.com/api/chat"
    assert calls[0][1]["Authorization"] == "Bearer secret-key-123"
    for f in tmp_path.rglob("*.json"):
        assert "secret-key-123" not in f.read_text(encoding="utf-8")
    assert client.stats.live == 1 and client.stats.cache == 1


def test_retry_on_429_then_success(tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "k")
    monkeypatch.setattr(vc.time, "sleep", lambda s: None)
    n = {"i": 0}

    def transport(url, body, headers, timeout):
        n["i"] += 1
        if n["i"] == 1:
            raise urllib.error.HTTPError(url, 429, "too many", {}, None)
        return _envelope({"x": 2})

    client = vc.OllamaCloudVlmClient(cache=vc.DiskCache(tmp_path), allow_live=True, transport=transport)
    assert client.complete(vc.VlmRequest("t", "p")).data == {"x": 2}
    assert n["i"] == 2


def test_invalid_json_not_cached_as_valid(tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "k")

    def transport(url, body, headers, timeout):
        return json.dumps({"message": {"content": "표는 다음과 같습니다"}}).encode()

    client = vc.OllamaCloudVlmClient(cache=vc.DiskCache(tmp_path), allow_live=True, transport=transport)
    with pytest.raises(vc.VlmResponseError):
        client.complete(vc.VlmRequest("t", "p"))
    req = vc.VlmRequest("t", "p")
    assert client.cache.get(req.key()) is None


def test_dry_run_logs_without_calling(tmp_path):
    log = tmp_path / "dry.jsonl"
    client = vc.OllamaCloudVlmClient(cache=vc.DiskCache(tmp_path / "c"), dry_run=True, dry_run_log=log)
    with pytest.raises(vc.DryRunSkipped):
        client.complete(vc.VlmRequest("repair_structure", "p", [b"i"]))
    assert json.loads(log.read_text(encoding="utf-8").splitlines()[0])["task"] == "repair_structure"


def test_cloud_url_must_be_ollama():
    with pytest.raises(ValueError):
        vc.OllamaCloudVlmClient(base_url="https://example.com")


def test_parse_json_object_accepts_fence_only():
    assert vc.parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(vc.VlmResponseError):
        vc.parse_json_object("결과: {\"a\": 1}")


# ---------------- 스키마 ----------------

def _table(cells, source="pdf_text"):
    return {"table_id": "p0001_t01", "page": 1, "bbox": [0, 0, 10, 10], "num_rows": 2, "num_cols": 2,
            "title": None, "unit": None, "source_path": source, "review": {"status": "ok", "reasons": []},
            "cells": cells, "provenance": {}}


def test_schema_semantic_rules():
    ok = [make_cell("p0001_t01", 0, 0, "a", bbox=[0, 0, 1, 1], word_ids=["w1"])]
    assert validate(wrap([_table(ok)])) == []
    overlap = [make_cell("p0001_t01", 0, 0, "a", bbox=[0, 0, 1, 1], word_ids=["w1"], row_span=2),
               make_cell("p0001_t01", 1, 0, "b", bbox=[0, 0, 1, 1], word_ids=["w2"])]
    assert any("겹침" in e for e in validate(wrap([_table(overlap)])))
    img = _table([make_cell("p0001_t01", 0, 0, "a", word_ids=["w1"])], source="image_model")
    errs = validate(wrap([img]))
    assert any("word_ids" in e for e in errs) and any("원문 확인" in e for e in errs)
    no_bbox = [make_cell("p0001_t01", 0, 0, "a", word_ids=["w1"])]
    assert any("bbox 없음" in e for e in validate(wrap([_table(no_bbox)])))
    fig = {"figure_id": "p0001_f01", "page": 1, "bbox": [0, 0, 1, 1], "kind": "bar_chart", "caption": None,
           "source_path": "image_model", "description": {"text": "막대", "use": "search_only"},
           "review": {"status": "needs_source_check", "reasons": []}, "provenance": {},
           "observations": [{"kind": "data_label", "text": "10", "origin": "axis_estimate"}]}
    assert any("printed_label" in e for e in validate(wrap(figures=[fig])))
    fig["description"]["use"] = "answer"
    assert validate(wrap(figures=[fig]))  # 구조 오류


# ---------------- 경로 판정·경로 A ----------------

@pytest.fixture
def pdf(tmp_path):
    return make_table_pdf(tmp_path / "t.pdf")


def _page(pdf, n=1):
    doc = pymupdf.open(pdf)
    pg = doc[n - 1]
    return pg, page_words(pg, n), [list(i["bbox"]) for i in pg.get_image_info()]


def test_route_regions(pdf):
    pg, words, imgs = _page(pdf)
    page = docling_page(picture={"ref": "#/pictures/0", "bbox": [72, 500, 400, 700], "label": "bar_chart",
                                 "confidence": 0.9, "caption_text": None})
    page["pictures"].append({"ref": "#/pictures/1", "bbox": [500, 20, 520, 40], "label": "logo",
                             "confidence": 0.9, "caption_text": None})
    page["tables"].append({"ref": "#/tables/1", "bbox": [72, 720, 400, 800], "num_rows": 1, "num_cols": 1,
                           "caption_text": None, "cells": []})
    routes = {r.region_id: r.route for r in route_page(1, page, words, imgs, page["size"])}
    assert routes == {"p0001_t01": "pdf_text", "p0001_t02": "image_model",
                      "p0001_f01": "figure", "p0001_f02": "register_only"}
    pg2, words2, imgs2 = _page(pdf, 2)
    regs = route_page(2, {"size": [595, 842], "tables": [], "pictures": []}, words2, imgs2, [595, 842])
    assert [(r.kind, r.route) for r in regs] == [("scanned_page", "image_model")]


def test_text_only_page_has_no_regions(tmp_path):
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 72), "순수한 본문 쪽입니다. " * 20, fontname="korea")
    doc.save(tmp_path / "x.pdf")
    pg = pymupdf.open(tmp_path / "x.pdf")[0]
    assert route_page(1, {"size": [595, 842], "tables": [], "pictures": []}, page_words(pg, 1), [], [595, 842]) == []


def test_path_a_clean_table(pdf):
    pg, words, _ = _page(pdf)
    res = build_table(docling_page()["tables"][0], 1, "p0001_t01", words)
    t = res.table
    assert not res.needs_repair, res.diagnostics
    assert validate(wrap([t])) == []
    texts = {(c["row"], c["col"]): c["text"] for c in t["cells"]}
    assert texts[(1, 1)] == "1,200" and texts[(2, 2)] == "△20"
    by_id = {c["cell_id"]: c for c in t["cells"]}
    c = next(c for c in t["cells"] if c["text"] == "1,350")
    assert [by_id[i]["text"] for i in c["header_cell_ids"]["col"]] == ["2025"]
    assert [by_id[i]["text"] for i in c["header_cell_ids"]["row"]] == ["예산"]
    wmap = {w.word_id: w.text for w in words}
    assert all(" ".join(wmap[i] for i in c["word_ids"]) == c["text"] for c in t["cells"])
    assert t["unit"]["text"] == "(단위: 백만원)" and t["unit"]["bbox"]
    assert t["title"]["text"].startswith("<표 1>")
    assert t["source_path"] == "pdf_text"


def test_path_a_detects_broken_structure(pdf):
    pg, words, _ = _page(pdf)
    res = build_table(docling_page(broken=True)["tables"][0], 1, "p0001_t01", words)
    assert res.needs_repair and "overlapping_slot" in res.diagnostics["reasons"]
    assert validate(wrap([res.table])) == []   # 겹침을 풀어 둔 대체 결과도 형식은 유효


def test_path_a_missing_words(pdf):
    pg, words, _ = _page(pdf)
    res = build_table(docling_page(drop_bbox_cell=(2, 1))["tables"][0], 1, "p0001_t01", words)
    assert res.needs_repair and "missing_words" in res.diagnostics["reasons"]
    assert "1,180" in res.diagnostics["missing_text"]


# ---------------- 구조 보정 ----------------

def _repair_answer(listing, *, dup=False, unknown=False):
    ids = {x["text"]: x["id"] for x in listing}
    cells = []
    from _tvp_fixtures import TEXTS
    for r in range(3):
        for c in range(3):
            cells.append({"row": r, "col": c, "row_span": 1, "col_span": 1, "words": [ids[TEXTS[r][c]]],
                          "header": r == 0})
    if dup:
        cells[1]["words"].append(cells[0]["words"][0])
    if unknown:
        cells[2]["words"].append("w999")
    return {"num_rows": 3, "num_cols": 3, "cells": cells, "title_words": [], "unit_words": [], "outside_words": []}


def _repair(pdf, **kw):
    pg, words, _ = _page(pdf)
    region = docling_page(broken=True)["tables"][0]
    res = build_table(region, 1, "p0001_t01", words)
    listing, _ = word_listing(res.region_words, region["bbox"])
    client = vc.MockVlmClient({"repair_structure": lambda req: _repair_answer(listing, **kw)})
    return repair_table(client, image=b"png", region_table=region, region_words=res.region_words,
                        table_id="p0001_t01", page=1), client


def test_repair_accepts_valid_mapping(pdf):
    out, client = _repair(pdf)
    assert out.accepted, out.errors
    t = out.table
    assert t["source_path"] == "pdf_text+structure_fix" and validate(wrap([t])) == []
    assert {(c["row"], c["col"]): c["text"] for c in t["cells"]}[(1, 0)] == "예산"
    assert client.requests[0].task == "repair_structure" and client.requests[0].images == [b"png"]
    assert "w1" in client.requests[0].prompt


def test_repair_rejects_duplicate_and_unknown_ids(pdf):
    out, _ = _repair(pdf, dup=True)
    assert not out.accepted and any("중복" in e for e in out.errors)
    out, _ = _repair(pdf, unknown=True)
    assert not out.accepted and any("모르는" in e for e in out.errors)


def test_validate_response_requires_every_word():
    errs = validate_response({"num_rows": 1, "num_cols": 1, "cells": [{"row": 0, "col": 0, "words": ["w1"]}]},
                             {"w1", "w2"})
    assert any("쓰이지 않은" in e for e in errs)


# ---------------- 처리 흐름 ----------------

class _StubReader:
    name = "stub"

    def __init__(self):
        self.calls = 0

    def read(self, image, *, table_id, page, bbox, context=None):
        self.calls += 1
        from eval.table_vlm_proto.table_build import empty_table
        t = empty_table(table_id, page, bbox, "image_model")
        t["review"] = {"status": "needs_source_check", "reasons": ["image_extraction"]}
        return t


def test_pipeline_with_mock_repair(pdf):
    from eval.table_vlm_proto.pipeline import process_pdf

    pg, words, _ = _page(pdf)
    region = docling_page(broken=True)["tables"][0]
    res = build_table(region, 1, "p0001_t01", words)
    listing, _ = word_listing(res.region_words, region["bbox"])
    client = vc.MockVlmClient({"repair_structure": lambda req: _repair_answer(listing)})
    reader = _StubReader()
    doc, info = process_pdf(pdf, [1, 2], docling_pages=fixture_pages(broken=True), doc_id="t",
                            repair_client=client, image_reader=reader)
    assert info["schema_errors"] == []
    assert info["counts"]["repair_accepted"] == 1 and info["counts"]["scanned_pages"] == 1
    assert reader.calls == 1   # 스캔 쪽은 경로 B로
    assert [t["source_path"] for t in doc["tables"]] == ["pdf_text+structure_fix"]


def test_pipeline_live_blocked_keeps_path_a(pdf):
    from eval.table_vlm_proto.pipeline import process_pdf

    client = vc.OllamaCloudVlmClient(cache=vc.DiskCache(None))   # 라이브 차단, 캐시 없음
    doc, info = process_pdf(pdf, [1], docling_pages=fixture_pages(broken=True), doc_id="t", repair_client=client)
    assert info["errors"] and info["errors"][0]["error"] == "live_blocked"
    assert doc["tables"] == [] or doc["tables"][0]["source_path"] == "pdf_text"
