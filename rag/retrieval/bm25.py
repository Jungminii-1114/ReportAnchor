"""청크를 검색 문서로 사용하는 BM25 기준선.

load_chunks()는 JSONL을 읽고, BM25Retriever는 원본 청크와 인덱스를
함께 보관한다. 인덱스는 객체 생성 시 한 번 만들고 search()에서 재사용한다.
N-01의 공통 NodeResult 반환은 이후 노드 계층에서 연결한다.
"""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

from rank_bm25 import BM25Okapi

from rag.contracts import RetrievalCandidates, is_search_only, is_table_figure_layer

from .tokenizer import TOKENIZER_VERSION, tokenize


def _validate_chunk(chunk: dict, location: str) -> None:
    """검색에 필요한 최소 필드만 확인한다. 전체 원문 계약 검사는 별도다."""
    if not isinstance(chunk, dict):
        raise ValueError(f"{location}: 청크는 JSON 객체여야 합니다.")
    chunk_id = chunk.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError(f"{location}: 비어 있지 않은 chunk_id가 필요합니다.")
    if not isinstance(chunk.get("search_text"), str):
        raise ValueError(f"{location}: search_text는 문자열이어야 합니다.")


def load_chunks(path: str | Path) -> list[dict]:
    """JSONL 한 줄을 청크 하나로 읽는다. 빈 줄은 건너뛴다."""
    path = Path(path).expanduser()
    result = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path.name}:{line_number}: JSON 형식 오류: {error.msg}"
                ) from error
            _validate_chunk(chunk, f"{path.name}:{line_number}")
            result.append(chunk)
    return result


def is_search_only_chunk(chunk, blocks) -> bool:
    """An anchor block can restrict the use of its chunk."""
    return is_search_only(chunk) or any(
        is_search_only(blocks.get(span["block_id"])) for span in chunk.get("source_spans", ())
    )


def evidence_candidates(retrieval: RetrievalCandidates, chunks, blocks) -> RetrievalCandidates:
    return replace(retrieval, candidates=[
        candidate for candidate in retrieval.candidates
        if not is_search_only_chunk(chunks[candidate.chunk_id], blocks)
    ])


def is_native_text_chunk(chunk: dict) -> bool:
    """PDF 텍스트 레이어에서 읽은 청크인지 확인한다."""
    return (not is_table_figure_layer(chunk) and not is_search_only(chunk)
            and chunk.get("text_origin", "pdf_native_text") != "ocr"
            and not chunk.get("review_required"))


def native_text_pages(chunks) -> set[int]:
    """Collect the PDF pages covered by native-text chunks."""
    return {
        page for chunk in chunks if is_native_text_chunk(chunk)
        for page in chunk.get("pdf_pages") or ()
    }


def covered_by_native_text(chunk: dict, native_pages: set[int], has_native: bool) -> bool:
    """OCR·VLM 청크의 모든 쪽에 이미 원문 텍스트 청크가 있으면 중복 보완본으로 본다.

    쪽 정보가 없는 청크는 예전처럼 문서에 원문 청크가 하나라도 있으면 보완본으로 본다.
    """
    if is_table_figure_layer(chunk) or not (chunk.get("review_required") or chunk.get("text_origin") == "ocr"):
        return False
    pages = set(chunk.get("pdf_pages") or ())
    return pages <= native_pages if pages else has_native


def answer_chunks(chunks: list[dict]) -> list[dict]:
    """답변 근거로 검색할 청크. 검색 전용 청크와, 원문 텍스트가 이미 있는 쪽의 OCR·VLM 보완 청크만 뺀다.

    이슈 #56: 승인 대기 때문에 빼지 않는다. 원문 텍스트가 없는 쪽(스캔 쪽 OCR 등)은 답변 근거로 쓰고,
    화면이 원본 영역 이미지와 '이미지 판독' 배지를 함께 보여 준다.
    """
    eligible = [chunk for chunk in chunks if not is_search_only(chunk)]
    native_pages = native_text_pages(eligible)
    has_native = any(is_native_text_chunk(chunk) for chunk in eligible)
    return [chunk for chunk in eligible if not covered_by_native_text(chunk, native_pages, has_native)]


class BM25Retriever:
    """
    토큰화한 청크로 인덱스를 만들고 질문에 관련된 후보를 반환한다.

    점수는 관련성 순위용이며 정확도나 확률이 아니다.
    검색용 토큰이 없는 청크는 원본과 토큰 목록에서 함께 제외한다.
    """

    def __init__(self, chunks: list[dict], *, indexed_scope: frozenset[tuple[str, str]] | None = None):
        # A trusted filtered index can know a document even when no usable chunk remains.
        self.indexed_scope = indexed_scope
        self.chunks: list[dict] = []
        self.skipped_chunk_ids: list[str] = []
        self.tokenizer_version = TOKENIZER_VERSION
        tokenized_corpus: list[list[str]] = []
        seen_ids = set()

        for position, chunk in enumerate(chunks, start=1):
            _validate_chunk(chunk, f"청크 {position}")
            chunk_id = chunk["chunk_id"]
            if chunk_id in seen_ids:
                raise ValueError(f"중복 chunk_id: {chunk_id}")
            seen_ids.add(chunk_id)

            tokens = tokenize(chunk["search_text"])
            if not tokens:
                self.skipped_chunk_ids.append(chunk_id)
                continue

            # 같은 반복문에서 추가하므로 chunks[i]와 tokens[i]의 대응이 유지된다.
            self.chunks.append(deepcopy(chunk))
            tokenized_corpus.append(tokens)

        if not tokenized_corpus and indexed_scope is None:
            raise ValueError("인덱스를 만들 검색 토큰이 없습니다.")

        self.index = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        # 이 집합은 단어 겹침 검사 전용이다. BM25에는 중복을 유지한 목록을 전달했다.
        self._token_sets = [set(tokens) for tokens in tokenized_corpus]

    def search(self, question: str, top_k: int = 5) -> list[dict]:
        """질문과 토큰이 겹치는 청크를 점수순으로 반환한다.

        각 결과의 chunk에는 페이지·버전·원문 참조를 포함한 원본 객체가 들어간다.
        질문 토큰이 없거나 모든 청크와 토큰이 겹치지 않으면 빈 목록을 반환한다.
        """
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k는 1 이상의 정수여야 합니다.")

        query_tokens = tokenize(question)
        if not query_tokens or self.index is None:
            return []

        scores = self.index.get_scores(query_tokens)
        query_terms = set(query_tokens)
        candidate_indices = [
            i for i, terms in enumerate(self._token_sets) if query_terms & terms
        ]

        # 점수 동률이면 입력 순서를 유지해 결과를 재현하기 쉽게 한다.
        # 점수 > 0으로 거르지 않는다. 실제 겹치는 토큰이 있어도 0점일 수 있다.
        ranked_indices = sorted(
            candidate_indices, key=lambda i: (-float(scores[i]), i)
        )[:top_k]

        results = []
        for rank, index in enumerate(ranked_indices, start=1):
            chunk = self.chunks[index]
            results.append({
                "chunk_id": chunk["chunk_id"],
                "rank": rank,
                "score": float(scores[index]),
                "matched_tokens": sorted(query_terms & self._token_sets[index]),
                "chunk": deepcopy(chunk),
            })
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="청크 JSONL에서 BM25 검색")
    parser.add_argument(
        "--chunks", type=Path, required=True,
        help="검색할 chunks.jsonl 파일 경로 (상대 경로는 현재 작업 디렉터리 기준)",
    )
    parser.add_argument("--query", default="2025년 출연금 예산")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    # 사용자별 데이터 위치를 인자로 받으며 특정 프로젝트 경로에 의존하지 않는다.
    path = args.chunks.expanduser().resolve()

    try:
        chunks = load_chunks(path)
        retriever = BM25Retriever(chunks)
        hits = retriever.search(args.query, top_k=args.top_k)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"오류: {error}\n")

    print(f"읽은 청크: {len(chunks)}개")
    print(f"인덱스 청크: {retriever.index.corpus_size}개")
    print(f"제외한 빈 토큰 청크: {len(retriever.skipped_chunk_ids)}개")
    print(f"청크당 평균 토큰 수: {retriever.index.avgdl:.1f}")
    print(f"토큰화 정책: {retriever.tokenizer_version}")
    print(f"질문: {args.query}")
    print(f"질문 토큰: {tokenize(args.query)}")

    if not hits:
        print("질문과 토큰이 겹치는 검색 후보가 없습니다. 원문 정보의 부재를 뜻하지는 않습니다.")
    for hit in hits:
        chunk = hit["chunk"]
        print(f"\n[{hit['rank']}] 점수: {hit['score']:.4f}")
        print(f"청크 ID: {hit['chunk_id']}")
        print(f"PDF 페이지: {chunk.get('pdf_pages', [])}")
        print(f"일치 토큰: {hit['matched_tokens']}")
        print(f"원문 미리보기: {chunk.get('text', chunk['search_text'])[:400]}")


if __name__ == "__main__":
    main()
