from __future__ import annotations

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from ollama_fake import BASE, wait_job

from reportanchor.app import create_app
from reportanchor.config import Settings
from reportanchor.public_view import project_search, project_t01, project_t02, project_t03, project_t04, project_t05


@pytest.fixture
def region_document(tmp_path):
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "no-dist", port=8765,
                        autodetect_model=False)

    def unexpected_model_call(request):
        pytest.fail(f"Unexpected model request to {request.url}")

    app = create_app(settings, ollama_transport=httpx.MockTransport(unexpected_model_call))
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 100), "First table row")
        page.insert_text((72, 250), "Second table row")
        page.insert_text((72, 400), "Third table row")
        pdf.new_page().insert_text((72, 100), "Text on page two")
        pdf_bytes = pdf.tobytes()

    with TestClient(app, base_url=BASE) as client:
        response = client.post("/api/documents/upload", files={"file": ("table.pdf", pdf_bytes, "application/pdf")})
        assert response.status_code == 202, response.text
        job = wait_job(client, response.json()["job_id"])
        assert job["status"] == "completed", job
        document_id = job["result"]["document_id"]
        rag = app.state.ra.rag
        demo = rag.demo(document_id)
        blocks = {block["text"].strip(): block_id for block_id, block in demo.blocks.items()}
        yield client, rag, document_id, demo, blocks


def test_region_crops_only_the_requested_blocks_on_the_page(region_document):
    client, _, document_id, demo, blocks = region_document
    route = f"/api/documents/{document_id}/pages/1/region"
    first, second, third = [blocks[f"{ordinal} table row"] for ordinal in ("First", "Second", "Third")]

    chunk = next(chunk for chunk in demo.chunks if first in {span["block_id"] for span in chunk["source_spans"]})
    focused = client.get(route, params=[("chunk_id", chunk["chunk_id"]), ("block_id", first), ("scale", 1)])
    chunk_region = client.get(route, params={"chunk_id": chunk["chunk_id"], "scale": 1})
    blocks_only = client.get(route, params=[("block_id", first), ("scale", 1)])
    two_blocks = client.get(route, params=[("block_id", first), ("block_id", second), ("scale", 1)])
    all_blocks = client.get(route, params=[("block_id", first), ("block_id", second), ("block_id", third), ("scale", 1)])

    assert [response.status_code for response in (focused, chunk_region, blocks_only, two_blocks, all_blocks)] == [200] * 5
    assert focused.headers["content-type"] == "image/png"
    assert focused.content == blocks_only.content
    heights = [pymupdf.Pixmap(response.content).height for response in (focused, two_blocks, all_blocks)]
    assert heights[0] < heights[1] < heights[2]
    assert heights[0] < pymupdf.Pixmap(chunk_region.content).height


@pytest.mark.parametrize("invalid_block", ["missing", "wrong_page"])
def test_region_rejects_invalid_blocks_even_when_the_chunk_and_another_block_are_valid(region_document, invalid_block):
    client, _, document_id, demo, blocks = region_document
    first = blocks["First table row"]
    chunk = next(chunk for chunk in demo.chunks if first in {span["block_id"] for span in chunk["source_spans"]})
    block_id = blocks["Text on page two"] if invalid_block == "wrong_page" else "unknown-block-id"
    response = client.get(f"/api/documents/{document_id}/pages/1/region",
                          params=[("chunk_id", chunk["chunk_id"]), ("block_id", first), ("block_id", block_id)])
    assert response.status_code == 404
    assert isinstance(response.json()["detail"], str)


@pytest.mark.parametrize("failure", ["missing_cached_pdf", "missing_uncached_pdf", "corrupt_pdf"])
def test_region_returns_json_404_when_the_pdf_cannot_be_opened(region_document, failure):
    client, rag, document_id, demo, blocks = region_document
    if failure == "corrupt_pdf":
        demo.pdf.write_bytes(b"corrupt PDF")
    else:
        demo.pdf.unlink()
        if failure == "missing_uncached_pdf":
            rag.workspace.demos.pop(document_id)
    response = client.get(f"/api/documents/{document_id}/pages/1/region",
                          params={"block_id": blocks["First table row"]})
    assert response.status_code == 404
    assert isinstance(response.json()["detail"], str)


def test_summary_citation_crops_its_block_with_a_synthetic_chunk_id(region_document):
    client, rag, document_id, demo, blocks = region_document
    block_id = blocks["Second table row"]
    source = {"summary_passage": True, "chunk_id": "passage-1", "document_key": document_id, "pages": [1],
              "text": "Second table row", "source_spans": [{"block_id": block_id}],
              "visual_region": True, "image_reading": True}
    summary = {"document_key": document_id, "sections": [{"title": "요약", "passage_refs": ["passage-1"]}],
               "themes": [], "page_count": 2, "examined_pages": [1, 2], "unavailable_pages": [], "pages": []}
    view = project_t05({"sources": [source], "summary_result": {"documents": [summary]}}, rag.document_map())
    citation, = view["answer"].citations
    assert citation.chunk_id not in demo.lookup
    assert citation.block_only and citation.highlight_block_ids == [block_id]
    assert citation.region_image and citation.image_reading
    response = client.get(f"/api/documents/{document_id}/pages/1/region",
                          params=[("chunk_id", citation.chunk_id), ("block_id", citation.highlight_block_ids[0])])
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"


DOCS = {"doc": {"title": "문서", "document_version": "v1"}}


def test_search_projects_figure_flags_and_limits_highlights_to_the_citation_page():
    spans = [{"block_id": "figure", "source_locator": {"pdf_page": 2}},
             {"block_id": "later", "pdf_page": 3}]
    source = {"chunk_id": "c1", "document_key": "doc", "pages": [2, 3], "text": "그림",
              "context_text": "그림 설명", "source_spans": spans, "search_only": True,
              "visual_region": True, "image_reading": False, "review_required": True}
    citation, = project_search({"sources": [source]}, DOCS)["answer"].citations
    assert citation.region_image and not citation.image_reading
    assert citation.highlight_block_ids == ["figure"]


def test_t01_passes_source_visual_flags_into_the_citation():
    source = {"chunk_id": "c1", "document_key": "doc", "pages": [1], "text": "확정 문장",
              "source_spans": [{"block_id": "table"}], "visual_region": True, "image_reading": True}
    claim = {"claim_id": "claim_0001", "claim_text": "확정 문장", "evidence_refs": ["c1"]}
    workflow = {"status": "success", "verified_claims": [claim], "unconfirmed_items": []}
    citation, = project_t01({"sources": [source], "workflow_result": workflow}, DOCS)["answer"].citations
    assert citation.region_image and citation.image_reading


def test_t03_keeps_each_comparison_targets_visual_flags():
    targets = [{"target_id": "t1", "period": {"label": "2024년"}},
               {"target_id": "t2", "period": {"label": "2025년"}}]
    sources = [{"chunk_id": "c1", "document_key": "doc", "target_id": target["target_id"], "pages": [page],
                "text": str(page), "context_source_spans": [{"block_id": f"b{page}"}],
                "visual_region": page == 2, "image_reading": page == 2}
               for page, target in enumerate(targets, start=1)]
    comparison = {"status": "success", "spec": {"metric": "방문자 수", "targets": targets},
                  "verified_values": [{"target_id": target["target_id"], "raw_value_text": source["text"]}
                                      for target, source in zip(targets, sources)]}
    citations = project_t03({"sources": sources, "comparison_result": comparison}, DOCS)["answer"].citations
    assert [(c.highlight_block_ids, c.region_image, c.image_reading) for c in citations] == [
        (["b1"], False, False), (["b2"], True, True),
    ]


@pytest.mark.parametrize("project", [project_t02, project_t04])
def test_verification_preserves_each_claims_visual_flags_when_it_cites_the_same_chunk(project):
    sources, verified = [], []
    for page, text in enumerate(("본문", "스캔 표"), start=1):
        claim_id = f"claim_{page:04d}"
        span = {"block_id": f"b{page}", "source_locator": {"pdf_page": page}}
        sources.append({"claim_id": claim_id, "chunk_id": "c1", "document_key": "doc", "pages": [page], "text": text,
                        "source_spans": [{**span, "text": text}], "visual_region": page == 2, "image_reading": page == 2})
        verified.append({"claim_id": claim_id, "sources": [{"chunk_id": "c1", "source_refs": [span]}], "statement": text})
    conditions = [{**item, "condition_id": item["claim_id"], "verdict": "met",
                   "verified_claim_text": item["statement"], "evidence_refs": ["c1"]} for item in verified]
    result = {
        "sources": sources,
        "criteria_result": {"status": "success", "evidence_incomplete": False, "unprocessed_criteria": [],
                            "findings": [{"original_text": "기준", "conditions": conditions}]},
        "claim_result": {"findings": [{**item, "verdict": "supported"} for item in verified]},
    }
    citations = project(result, DOCS)["answer"].citations
    assert [(c.page, c.highlight_block_ids, c.region_image, c.image_reading) for c in citations] == [
        (1, ["b1"], False, False), (2, ["b2"], True, True),
    ]
