"""Prototype configuration and public projection for table-figure uploads."""

import sys
from decimal import Decimal
from types import SimpleNamespace

from reportanchor.app import create_app
from reportanchor.config import Settings
from reportanchor.decision_support import find_stated_reason
from reportanchor.public_view import ReviewSource, evidence_index, project_search
from reportanchor.rag_adapter import page_text


def test_table_figure_uses_configured_worker_and_vlm_timeout(tmp_path, monkeypatch):
    worker = str(tmp_path / "docling" / "python")
    monkeypatch.setenv("REPORTANCHOR_DATA_DIR", str(tmp_path / "app"))
    monkeypatch.setenv("REPORTANCHOR_PDF_EXTRACTOR", " Table-Figure ")
    monkeypatch.setenv("REPORTANCHOR_VLM_PYTHON", worker)
    monkeypatch.setenv("REPORTANCHOR_VLM_MODEL", "ignored:cloud")
    monkeypatch.delenv("REPORTANCHOR_INGEST_TIMEOUT", raising=False)
    settings = Settings.from_env()
    app = create_app(settings)
    workspace = app.state.ra.rag.workspace
    try:
        assert (workspace.extractor, workspace.pdf_python, workspace.ingest_timeout) == ("table-figure", worker, 900)
        assert "--run-vlm" not in workspace.vlm_args
    finally:
        app.state.ra.stop()

    monkeypatch.delenv("REPORTANCHOR_VLM_PYTHON")
    monkeypatch.setenv("REPORTANCHOR_INGEST_TIMEOUT", "250")
    app = create_app()
    try:
        workspace = app.state.ra.rag.workspace
        assert (workspace.pdf_python, workspace.ingest_timeout) == (sys.executable, 250)
    finally:
        app.state.ra.stop()


def test_public_search_lists_figure_as_labelled_search_result():
    docs = {"d": {"document_id": "d", "document_version": "v", "title": "Report"}}
    table = dict(chunk_id="table", document_key="d", pages=[1], text="Aurora 4532",
                 source_spans=[dict(block_id="table-block")])
    figure = dict(chunk_id="figure", document_key="d", pages=[1], text="Zircon 99881",
                  context_text="[검색 전용 · 미검증] Zircon 99881", search_only=True)
    result = project_search({"sources": [figure, table]}, docs)
    assert result["status"] == "complete"
    sources = [ReviewSource.model_validate(source).model_dump() for source in result["sources"]]
    assert sources[0]["search_only"] is True and "Zircon 99881" in sources[0]["excerpt"]
    assert "search_only" not in sources[1]
    citations = {citation.chunk_id: citation for citation in result["answer"].citations}
    # 검색 결과 목록은 그림 원문도 쪽 링크와 함께 보여 주되, 검색 전용 표시를 남긴다.
    assert set(citations) == {"figure", "table"} and citations["figure"].page == 1
    assert citations["figure"].quote.startswith("[검색 전용")
    assert "검색 결과" in result["answer"].blocks[0].segments[0].text
    assert list(evidence_index([figure, table], docs)) == ["table"]


def test_page_text_and_decision_reason_read_only_native_source():
    row = dict(block_id="native", pdf_page=1, text="운영비\n4,532\n4,566\n34 ∘ 올해 인상")
    table = dict(row, block_id="table", layer="table_figure", text=row["text"].replace("올해 인상", "표 설명"))
    figure = dict(row, block_id="figure", search_only=True, text=row["text"].replace("올해 인상", "그림 설명"))
    demo = SimpleNamespace(doc_id="d", version="v", page_blocks={("d", "v", 1): [table, figure, row]})
    assert page_text(demo, 1) == row["text"]
    reason = find_stated_reason([table, figure, row], "운영비", Decimal("4532"), Decimal("4566"))
    assert (reason.text, reason.block_id) == ("올해 인상", "native")
