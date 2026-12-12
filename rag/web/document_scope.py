"""질문에 명시된 문서 이름을 우선하고, 이름이 없으면 선택 문서의 주제를 비교한다."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from os.path import splitext
import re
import unicodedata

from rag.retrieval.tokenizer import kiwi


@dataclass(frozen=True)
class ScopeDocument:
    key: str
    title: str
    original_filename: str | None = None
    aliases: tuple[str, ...] = ()
    document_id: str | None = None
    content_title: str | None = None
    topic_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScopeResolution:
    requested: list[str]
    executed: list[str]
    mentioned: list[str]
    unmatched_mentions: list[str]
    ambiguous_mentions: list[str]
    reason: str
    notice: str | None
    matched_by: str = "name"


_IDENTIFIER = re.compile(r"(?<![a-z0-9])(?!(?:v|ver)[0-9])[a-z]{1,3}[0-9]{1,3}(?![a-z0-9])")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold())


_GENERAL_TERMS = frozenset(
    "보고서 보고 결과 자료 년도 연도 분기 문서 조사 사업 목적 내용 요약 정리 설명 개요 주요 핵심 "
    "관련 대상 전체 안내서 계획서 가이드라인 기준 비교 분석 현황 통계 발표 "
    "the and for of in on report results data annual survey summary".split()
)


def _topic_phrases(text: str):
    """Group adjacent nouns so a compound can also match a differently spaced question."""
    parts = []
    end = -1
    for token in kiwi.tokenize(_normalize(text)):
        noun = token.tag in ("NNG", "NNP", "SL", "XSN", "XPN")
        if parts and (not noun or token.start != end):
            yield parts
            parts = []
        if noun:
            parts.append(token.form)
            end = token.start + token.len
    if parts:
        yield parts


def extract_topic_terms(texts: Iterable[str], *, limit: int = 16) -> tuple[str, ...]:
    """Keep title compounds and their noun components in first-seen order."""
    if limit <= 0:
        return ()
    terms = {}
    for text in texts:
        for parts in _topic_phrases(text):
            for term in ("".join(parts), *parts):
                if len(term) < 2:
                    continue
                # Keep a compound's 조사 component for indexing, never as a scope signal.
                if term in _GENERAL_TERMS and not (term == "조사" and len(parts) > 1):
                    continue
                terms[term] = None
                if len(terms) == limit:
                    return tuple(terms)
    return tuple(terms)


# 여러 문서를 함께 묻는 표현. 이런 질문은 주제어가 한 문서에만 맞아도 범위를 좁히지 않는다.
_MULTI_DOCUMENT = re.compile(
    r"(?:두|세|네|여러|모든|각|전체|양쪽|다른)\s*(?:문서|자료|보고서|파일)|(?:문서|자료|보고서|파일)들"
    r"|(?:문서|자료|보고서)\s*(?:간|끼리|사이)|모두에서|둘\s*다|각각|비교"
)
_DOCUMENT_SUFFIX = re.compile(
    r"(?<!\w)(?P<word>(?:[이그저]|(?P<stem>\w{2,}?))?(?:꺼|거|것|쪽|편|파일|자료|문서|보고서))"
    r"(?:에서[는만도]?|에[는도]?|은|는|이|가|을|를|의|도|만|으로|로|과|와|이?랑|하고|부터|까지)?(?!\w)"
)


def _content_match(question: str, selected: list[ScopeDocument]) -> ScopeDocument | None:
    if len(selected) < 2 or not any(doc.content_title or doc.topic_terms for doc in selected):
        return None
    question = _normalize(question)
    if _MULTI_DOCUMENT.search(question):
        return None
    terms_by_doc = []
    for doc in selected:
        terms = {_normalize(term).strip() for term in doc.topic_terms}
        terms.update(extract_topic_terms([doc.content_title or "", " ".join(doc.topic_terms)]))
        terms_by_doc.append(terms)

    def topic_word(match):
        # Keep complete topic nouns such as 자전거 when their last syllable resembles a suffix.
        if match["stem"] and any(match["word"] in terms for terms in terms_by_doc):
            return match["word"]
        return match["stem"] or ""

    question = _DOCUMENT_SUFFIX.sub(topic_word, question)
    # Count each noun once, even when both the compound and all its parts match.
    query = set()
    for parts in _topic_phrases(question):
        nouns = [part for part in parts if len(part) >= 2]
        if nouns:
            query.update(nouns)
        elif len(parts) > 1:
            query.add("".join(parts))
    query.difference_update(_GENERAL_TERMS)
    if not query:
        return None
    matches = [query.intersection(terms) for terms in terms_by_doc]
    owners = Counter(term for terms in matches for term in terms)
    # One distinctive long noun or two short nouns. Shared words cannot decide scope alone.
    scores = []
    for terms in matches:
        unique = [term for term in terms if owners[term] == 1]
        score = sum(min(4, len(term)) for term in unique)
        if unique:
            score += 0.5 * (len(terms) - len(unique))
        scores.append(score)
    best, second = sorted(scores, reverse=True)[:2]
    if best >= 3 and second < 3 and best - second >= 2:
        return selected[scores.index(best)]
    return None


def _identifiers(document: ScopeDocument) -> list[str]:
    identifiers = []
    for name in (document.title, document.original_filename):
        if name:
            token = re.split(r"[_\s.-]", unicodedata.normalize("NFKC", name).strip(), maxsplit=1)[0]
            if _IDENTIFIER.fullmatch(token.casefold()):
                identifiers.append(token)
    return identifiers


def document_names(document: ScopeDocument) -> list[str]:
    """모델에 표시할 제목을 첫 번째로 두고 같은 이름을 한 번만 반환한다."""
    names = []
    for name in (document.title, document.original_filename):
        if name:
            names.extend((name, splitext(name)[0]))
    names.extend(document.aliases)
    names.extend(_identifiers(document))
    unique = {}
    for name in names:
        if name.strip():
            unique.setdefault(_normalize(name.strip()), name.strip())
    return list(unique.values())


def match_document_names(text: str, names: dict[str, list[str]], *,
                         include_unknown: bool = False) -> list[tuple[str, set[str]]]:
    """긴 이름부터 겹침을 해소한 뒤 원문 표기와 일치한 문서 키를 등장 순서로 돌려준다."""
    normalized = _normalize(text)
    owners: dict[str, set[str]] = {}
    for key, candidates in names.items():
        for candidate in candidates:
            if name := _normalize(candidate).strip():
                owners.setdefault(name, set()).add(key)

    spans = set()
    for name in owners:
        if name not in normalized:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])"
        spans.update(match.span() for match in re.finditer(pattern, normalized))
    if include_unknown:
        spans.update(match.span() for match in _IDENTIFIER.finditer(normalized))

    chosen = []
    for start, end in sorted(spans, key=lambda span: (span[0] - span[1], span[0])):
        if not any(start < right and left < end for left, right in chosen):
            chosen.append((start, end))

    def original_offset(offset: int) -> int:
        # 공백 축약·문자 조합으로 길이가 달라져도 안내문에는 질문의 표기를 쓴다.
        if normalized == text:
            return offset
        return bisect_right(range(len(text) + 1), offset, key=lambda i: len(_normalize(text[:i]))) - 1

    return [
        (text[original_offset(start):original_offset(end)], owners.get(normalized[start:end], set()))
        for start, end in sorted(chosen)
    ]


def resolve_document_scope(question: str, selected: list[ScopeDocument], *,
                           known: list[ScopeDocument] | None = None) -> ScopeResolution:
    requested = [document.key for document in selected]
    names = {doc.key: document_names(doc) for doc in known or ()}
    names.update({doc.key: document_names(doc) for doc in selected})
    has_identifiers = any(_identifiers(doc) for doc in selected)
    matches = match_document_names(question, names, include_unknown=has_identifiers)
    written = {}
    unmatched = []
    ambiguous = []
    for spelling, keys in matches:
        selected_keys = keys.intersection(requested)
        if len(selected_keys) > 1:
            ambiguous.append(spelling)
        elif not selected_keys:
            unmatched.append(spelling)
        else:
            written.setdefault(next(iter(selected_keys)), spelling)

    mentioned = [key for key in requested if key in written]
    executed = requested
    notice = None
    if ambiguous:
        reason = "ambiguous"
    elif unmatched:
        reason = "unmatched"
    elif not mentioned:
        if doc := _content_match(question, selected):
            return ScopeResolution(requested, [doc.key], [doc.key], [], [], "narrowed",
                                   f"질문 내용과 맞는 {doc.title} 문서만 대상으로 했습니다.", "content")
        reason = "no_mention"
    elif mentioned == requested:
        reason = "all_mentioned"
    else:
        reason = "narrowed"
        executed = mentioned
        notice = f"질문에 적힌 {', '.join(written.values())} 문서만 대상으로 했습니다."
    return ScopeResolution(requested, executed, mentioned, list(dict.fromkeys(unmatched)),
                           list(dict.fromkeys(ambiguous)), reason, notice)
