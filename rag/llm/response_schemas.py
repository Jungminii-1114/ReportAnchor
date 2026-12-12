"""생성·검증 노드의 모델 응답 계약. 출처·의미 검증은 각 노드에서 계속 수행한다."""

import re


def draft_response_schema(evidence_refs: list[str], claim_ids: list[str] | None = None) -> dict:
    """초안은 코드를 통해 ID를 받고, 보정 응답은 기존 대상 ID만 사용할 수 있다."""
    properties = {
        "claim_text": {"type": "string", "minLength": 1},
        "evidence_refs": {"type": "array", "items": {"type": "string", "enum": list(dict.fromkeys(evidence_refs))}},
    }
    required = ["claim_text", "evidence_refs"]
    if claim_ids is not None:
        properties["claim_id"] = {"type": "string", "enum": list(dict.fromkeys(claim_ids))}
        required.append("claim_id")
    return {
        "type": "object", "additionalProperties": False,
        "properties": {
            "claims": {"type": "array", "items": {"type": "object", "properties": properties,
                        "required": required, "additionalProperties": False}},
            "unanswered_items": {"type": "array", "items": {"type": "string", "minLength": 1}},
        },
        "required": ["claims", "unanswered_items"],
    }


def verification_response_schema(claim_id: str | None = None) -> dict:
    """주장 ID 일치와 근거 연결은 응답을 받은 N-03 코드가 별도로 검사한다."""
    claim_property = {"type": "string", "minLength": 1}
    if claim_id is not None:
        claim_property["enum"] = [claim_id]
    return {
        "type": "object", "additionalProperties": False,
        "properties": {
            "claim_id": claim_property,
            "verdict": {"type": "string", "enum": ["supported", "contradicted", "insufficient"]},
            "reason": {"type": "string", "minLength": 1},
        },
        "required": ["claim_id", "verdict", "reason"],
    }


_VERDICTS = ["supported", "contradicted", "insufficient"]


def batch_verification_response_schema(claim_ids: list[str]) -> dict:
    """N-03 묶음 판정. 주장마다 정확히 한 항목이며 ID 누락·중복은 N-03 코드가 다시 검사한다."""
    ids = list(dict.fromkeys(claim_ids))
    return {
        "type": "object", "additionalProperties": False, "required": ["checks"],
        "properties": {"checks": {"type": "array", "minItems": len(ids), "maxItems": len(ids),
            "items": {"type": "object", "additionalProperties": False,
                "required": ["claim_id", "verdict", "reason"],
                "properties": {
                    "claim_id": {"type": "string", "enum": ids},
                    "verdict": {"type": "string", "enum": _VERDICTS},
                    "reason": {"type": "string", "minLength": 1},
                }}}},
    }


def section_summary_response_schema(passage_refs: list[str], max_claims: int = 3) -> dict:
    """T-05 C1(절 요약). 사실 후보마다 실제 입력한 원문 발췌 ID만 인용할 수 있다."""
    return {
        "type": "object", "additionalProperties": False, "required": ["claims"],
        "properties": {"claims": {"type": "array", "maxItems": max_claims,
            "items": {"type": "object", "additionalProperties": False,
                "required": ["claim_text", "evidence_refs"],
                "properties": {
                    "claim_text": {"type": "string", "minLength": 1},
                    "evidence_refs": {"type": "array", "minItems": 1, "uniqueItems": True,
                                      "items": {"type": "string", "enum": list(dict.fromkeys(passage_refs))}},
                }}}},
    }


def document_summary_response_schema(parent_claim_ids: list[str], max_sentences: int = 6) -> dict:
    """T-05 C2(문서 요약). 문장마다 근거가 된 C1 주장 ID를 적고, 인용은 코드가 부모 인용에서 계산한다."""
    return {
        "type": "object", "additionalProperties": False, "required": ["sentences"],
        "properties": {"sentences": {"type": "array", "minItems": min(3, max_sentences), "maxItems": max_sentences,
            "items": {"type": "object", "additionalProperties": False,
                "required": ["text", "parent_claim_ids"],
                "properties": {
                    "text": {"type": "string", "minLength": 1},
                    "parent_claim_ids": {"type": "array", "minItems": 1, "uniqueItems": True,
                                         "items": {"type": "string", "enum": list(dict.fromkeys(parent_claim_ids))}},
                }}}},
    }


CLAIM_KINDS = ["fact", "opinion", "plan", "forecast", "ambiguous"]


def claim_decomposition_response_schema(statement_ids: list[str], max_atoms: int = 8) -> dict:
    """T-04 사용자 주장 분해. 의견·목표·전망·모호 문장은 kind로 구분하고 판정 대상에서 뺀다."""
    return {
        "type": "object", "additionalProperties": False, "required": ["atoms"],
        "properties": {"atoms": {"type": "array", "maxItems": max_atoms,
            "items": {"type": "object", "additionalProperties": False,
                "required": ["statement_id", "claim_text", "kind"],
                "properties": {
                    "statement_id": {"type": "string", "enum": list(dict.fromkeys(statement_ids))},
                    "claim_text": {"type": "string", "minLength": 1},
                    "kind": {"type": "string", "enum": CLAIM_KINDS},
                }}}},
    }


def claim_extraction_response_schema(passage_refs: list[str], max_claims: int = 8) -> dict:
    """T-04 문서 추출 모드. 주장은 실제 입력한 원문 발췌 ID에서만 뽑는다."""
    return {
        "type": "object", "additionalProperties": False, "required": ["claims"],
        "properties": {"claims": {"type": "array", "maxItems": max_claims,
            "items": {"type": "object", "additionalProperties": False,
                "required": ["claim_text", "origin_refs", "kind"],
                "properties": {
                    "claim_text": {"type": "string", "minLength": 1},
                    "origin_refs": {"type": "array", "minItems": 1, "uniqueItems": True,
                                    "items": {"type": "string", "enum": list(dict.fromkeys(passage_refs))}},
                    "kind": {"type": "string", "enum": CLAIM_KINDS},
                }}}},
    }


def criteria_response_schema(count: int) -> dict:
    """원문 입력별 정확한 대응은 N-05 Python 검사가 확인한다."""
    return {
        "type": "object", "additionalProperties": False, "required": ["items"],
        "properties": {"items": {"type": "array", "minItems": count, "maxItems": count,
            "items": {"type": "object", "additionalProperties": False,
                "required": ["input_index", "status", "operator", "conditions", "reason"],
                "properties": {
                    "input_index": {"type": "integer", "enum": list(range(count))},
                    "status": {"type": "string", "enum": ["structured", "unsupported_structure", "needs_clarification"]},
                    "operator": {"type": ["string", "null"], "enum": ["all", "any", None]},
                    "reason": {"type": ["string", "null"]},
                    "conditions": {"type": "array", "maxItems": 8, "items": {
                        "type": "object", "additionalProperties": False, "required": ["text", "source_quote"],
                        "properties": {"text": {"type": "string", "minLength": 1},
                                       "source_quote": {"type": "string", "minLength": 1}}}},
                }}}},
    }


def criterion_response_schema(condition_ids: list[str], quote_ids: list[str]) -> dict:
    return {
        "type": "object", "additionalProperties": False, "required": ["conditions"],
        "properties": {"conditions": {"type": "array", "minItems": len(condition_ids),
            "maxItems": len(condition_ids), "items": {"type": "object", "additionalProperties": False,
                "required": ["condition_id", "verdict", "claim_text", "reason", "quote_ids"],
                "properties": {
                    "condition_id": {"type": "string", "enum": condition_ids},
                    "verdict": {"type": "string", "enum": ["met", "not_met", "undetermined"]},
                    "claim_text": {"type": "string", "minLength": 1},
                    "reason": {"type": "string", "minLength": 1},
                    "quote_ids": {"type": "array", "uniqueItems": True,
                                  "items": {"type": "string", "enum": quote_ids}},
                }}}},
    }

_OUTER_FENCE = re.compile(r"\A\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n?[ \t]*```\s*\Z", re.DOTALL | re.IGNORECASE)


def unwrap_code_fence(text):
    """모델 JSON 응답을 감싼 바깥 코드 블록 한 겹(```json … ```)만 벗긴다.

    Ollama Cloud 모델은 형식(format)을 지정해도 JSON을 코드 블록으로 감싸 보내는 경우가 있다.
    앞뒤 설명문이나 여러 블록은 그대로 두어, 엄격한 JSON 검사가 계속 거부하게 한다.
    """
    if not isinstance(text, str):
        return text
    match = _OUTER_FENCE.match(text)
    return match.group(1) if match else text
