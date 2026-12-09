"""검색 재현율, 숫자 근거, 원문 위치 적중을 평가한다."""

from collections import Counter, defaultdict
from math import log1p

from eval.table_vlm_proto.common import iou, norm_number, norm_text, numbers_in


def tokenize(text) -> list[str]:
    """공백을 제거한 글자 2-gram과 정규화한 공백 단위 단어를 만든다."""
    compact = norm_text(text)
    return [compact[i:i + 2] for i in range(len(compact) - 1)] + [
        token for word in (text or "").split() if (token := norm_text(word))
    ]


class Bm25Index:
    """공백 단어와 한국어 2-gram을 함께 쓰는 BM25 색인."""

    def __init__(self, docs: dict[str, str], k1=1.2, b=0.75):
        """문서 길이와 토큰별 문서 출현 빈도를 색인한다."""
        self.k1 = k1
        self.b = b
        self.postings = defaultdict(list)
        self.lengths = {}
        for doc_id, text in docs.items():
            tokens = tokenize(text)
            self.lengths[doc_id] = len(tokens)
            for token, count in Counter(tokens).items():
                self.postings[token].append((doc_id, count))
        self.average_length = sum(self.lengths.values()) / len(docs) if docs else 0.0

    def search(self, query, k=5) -> list[tuple[str, float]]:
        """일치 토큰이 있는 문서를 BM25 점수 순으로 반환한다."""
        if k <= 0 or not self.average_length:
            return []
        scores = defaultdict(float)
        for token in dict.fromkeys(tokenize(query)):
            postings = self.postings.get(token, ())
            idf = log1p((len(self.lengths) - len(postings) + 0.5) / (len(postings) + 0.5))
            for doc_id, count in postings:
                length_factor = 1 - self.b + self.b * self.lengths[doc_id] / self.average_length
                scores[doc_id] += idf * count * (self.k1 + 1) / (count + self.k1 * length_factor)
        return sorted(scores.items(), key=lambda hit: (-hit[1], hit[0]))[:k]


def recall_at_k(ranked_ids, gold_ids, k=5) -> float:
    """상위 k건에 있는 서로 다른 정답 ID의 비율을 반환한다."""
    gold = set(gold_ids)
    return len(set(ranked_ids[:max(k, 0)]) & gold) / len(gold) if gold else 0.0


def reciprocal_rank(ranked_ids, gold_ids) -> float:
    """첫 정답 ID의 순위 역수를 반환한다."""
    gold = set(gold_ids)
    if gold:
        for rank, ranked_id in enumerate(ranked_ids, 1):
            if ranked_id in gold:
                return 1.0 / rank
    return 0.0


def ungrounded_numbers(answer: str, allowed: set[str], *, extra_allowed=()) -> list[str]:
    """답변에 등장한 미허용 숫자를 순서와 반복을 유지해 반환한다."""
    expected = {
        number for values in (allowed, extra_allowed) for value in values
        if (number := norm_number(str(value))) is not None
    }
    return [number for number in numbers_in(answer) if number not in expected]


def bbox_hit(pred_bbox, gold_bbox, page_pred, page_gold, thr=0.5) -> bool:
    """같은 쪽의 두 상자가 IoU 기준에 도달하는지 확인한다."""
    return (page_pred is not None and page_pred == page_gold
            and pred_bbox is not None and gold_bbox is not None
            and iou(pred_bbox, gold_bbox) >= thr)


def allowed_numbers_from_evidence(evidence_rows: list[dict]) -> set[str]:
    """숫자 사용이 허용된 근거 행의 value만 정규화한다."""
    allowed = set()
    for row in evidence_rows:
        if row.get("usable_as_number") is True:
            number = norm_number(str(row.get("value")))
            if number is not None:
                allowed.add(number)
    return allowed


def score_e2e(items: list[dict], *, extra_allowed=()) -> dict:
    """문항별 지표와 근거 없는 숫자에 대한 Hard Gate를 반환한다."""
    scored = []
    shared_allowed = set(extra_allowed)
    for item in items:
        result = {"id": item["id"], "recall_at_5": recall_at_k(item["ranked_ids"], item["gold_ids"])}
        if item.get("answer") is not None:
            allowed = allowed_numbers_from_evidence(item.get("evidence_rows", []))
            result["ungrounded_numbers"] = ungrounded_numbers(
                item["answer"], allowed, extra_allowed=shared_allowed.union(item.get("extra_allowed", ()))
            )
        if item.get("gold_bbox") is not None:
            page = item.get("page")
            result["bbox_hit"] = bbox_hit(item.get("pred_bbox"), item["gold_bbox"],
                                          item.get("page_pred", page), item.get("page_gold", page))
        scored.append(result)

    number_count = sum(len(item.get("ungrounded_numbers", ())) for item in scored)
    bbox_tested = sum("bbox_hit" in item for item in scored)
    bbox_hits = sum(item.get("bbox_hit", False) for item in scored)
    return {"count": len(scored), "items": scored,
            "recall_at_5": sum(item["recall_at_5"] for item in scored) / len(scored) if scored else 0.0,
            "ungrounded_numbers": number_count,
            "ungrounded_items": sum(bool(item.get("ungrounded_numbers")) for item in scored),
            "bbox_tests": bbox_tested, "bbox_hits": bbox_hits,
            "bbox_hit_rate": bbox_hits / bbox_tested if bbox_tested else 0.0,
            "hard_gate": {"ungrounded_numbers": number_count, "pass": number_count == 0}}
