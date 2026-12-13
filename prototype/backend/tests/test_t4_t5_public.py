"""T-04/T-05 공개 답변 조립의 근거 규칙(금붕어 감사 P0 회귀)."""
from reportanchor.public_view import project_t04, project_t05

DOCS = {"d_1": {"document_id": "d_1", "title": "H5_성과보고.pdf", "document_version": "v1", "page_count": 2}}
TEXT = "2025년 성과 목표 참여 기업 40개"


def summary_source(ref="b1:0:18", text=TEXT, page=1):
    span = {"block_id": "b1", "text": text, "start_char": 0, "end_char": len(text), "source_locator": {"pdf_page": page}}
    return {"summary_passage": True, "document_key": "d_1", "chunk_id": ref, "pages": [page], "text": text,
            "context_text": text, "source_spans": [span], "context_source_spans": [span]}


def summary_result(sentences, sources):
    document = {"document_key": "d_1", "page_count": 1, "examined_pages": [1], "unavailable_pages": [],
                "pending_pages": [], "unprocessed_pages": [], "sections": [], "themes": [],
                "pages": [{"pdf_page": 1, "status": "native", "passages": [], "pending_spans": 0}],
                "written": {"mode": "mixed", "sentences": sentences, "omitted_pages": [],
                            "output_format": {"form": "sentences", "length": "normal"}}}
    return {"summary_result": {"documents": [document], "view": "overview"}, "sources": sources}


def test_t05_never_publishes_a_sentence_without_a_real_citation():
    sentences = [
        {"text": "인용 없는 발췌", "origin": "excerpt", "evidence_refs": []},
        {"text": "원문과 다른 발췌 문장", "origin": "excerpt", "evidence_refs": ["b1:0:18"]},
        {"text": "출처를 알 수 없는 문장", "origin": "model", "evidence_refs": ["b1:0:18"]},
        {"text": "검증 실패 생성 문장", "origin": "c2", "evidence_refs": ["b1:0:18"], "verdict": "insufficient"},
        {"text": TEXT, "origin": "excerpt", "evidence_refs": ["b1:0:18"]},
        {"text": "참여 기업 목표는 40개다.", "origin": "c2", "evidence_refs": ["b1:0:18"], "verdict": "supported"},
    ]
    view = project_t05(summary_result(sentences, [summary_source()]), DOCS)
    block, = view["answer"].blocks
    assert [segment.text for segment in block.sentences] == [TEXT, "참여 기업 목표는 40개다."]
    assert all(segment.cite for segment in block.sentences)


def test_t04_confirmed_verdict_needs_quoted_text_and_location():
    source = {"claim_id": "claim_0001", "document_key": "d_1", "chunk_id": "c1", "pages": [1], "text": "",
              "source_spans": []}
    finding = {"claim_id": "claim_0001", "statement": "참여 기업 목표는 40개다.", "verdict": "supported",
               "sources": [{"chunk_id": "c1", "source_refs": [{"block_id": "b1", "source_locator": {"pdf_page": 1}}]}],
               "error_stage": None, "atoms": []}
    view = project_t04({"claim_result": {"findings": [finding]}, "sources": [source]}, DOCS)
    item, = view["answer"].blocks[0].items
    assert item.verdict == "insufficient" and item.cite == []


def test_t04_parent_is_not_confirmed_when_an_atom_is_not():
    span = {"block_id": "b1", "text": TEXT, "source_locator": {"pdf_page": 1}}
    source = {"claim_id": "claim_0001_01", "document_key": "d_1", "chunk_id": "c1", "pages": [1], "text": TEXT,
              "source_spans": [span]}
    cited = [{"chunk_id": "c1", "source_refs": [{"block_id": "b1", "source_locator": {"pdf_page": 1}}]}]
    atoms = [{"claim_id": "claim_0001_01", "claim_text": "참여 기업 목표는 40개다.", "verdict": "supported",
              "support_sources": cited, "counter_sources": []},
             {"claim_id": "claim_0001_02", "claim_text": "고용 목표는 500명이다.", "verdict": "insufficient",
              "support_sources": [], "counter_sources": []}]
    finding = {"claim_id": "claim_0001", "statement": "참여 기업 목표는 40개이고 고용 목표는 500명이다.",
               "verdict": "supported", "sources": cited, "error_stage": None, "atoms": atoms,
               "total_atoms": 2, "confirmed_count": 2}
    view = project_t04({"claim_result": {"findings": [finding]}, "sources": [source]}, DOCS)
    item, = view["answer"].blocks[0].items
    assert item.confirmed_label == "2개 중 1개 확인" and item.verdict == "insufficient"
