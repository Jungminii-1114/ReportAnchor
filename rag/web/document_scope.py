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


def _word_tokens(word: str):
    """Prefer intact dictionary words. A colloquial contraction can look like an unknown noun."""
    tokens = kiwi.tokenize(word)
    if tokens and tokens[0].oov:
        for alternative, _ in kiwi.analyze(word, top_n=2)[1:]:
            if any(token.tag == "NNB" for token in alternative) and not any(token.oov for token in alternative):
                return alternative
    return tokens


def _topic_phrases(tokens):
    """Group adjacent nouns so a compound can also match a differently spaced question."""
    parts = []
    end = -1
    for token in tokens:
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
        for parts in _topic_phrases(kiwi.tokenize(_normalize(text))):
            for term in ("".join(parts), *parts):
                if len(term) < 2:
                    continue
                # Index compound components, but filter generic words at query time.
                if term in _GENERAL_TERMS and len(parts) == 1:
                    continue
                terms[term] = None
                if len(terms) == limit:
                    return tuple(terms)
    return tuple(terms)


# 여러 문서를 함께 묻는 표현. 이런 질문은 주제어가 한 문서에만 맞아도 범위를 좁히지 않는다.
_DOCUMENT_NOUN = r"(?:문서|자료|보고서|파일)"
_MULTI_DOCUMENT = re.compile(
    rf"(?:두|세|네|여러|모든|각|전체|양쪽|다른)\s*{_DOCUMENT_NOUN}|{_DOCUMENT_NOUN}들"
    rf"|{_DOCUMENT_NOUN}\s*(?:간|끼리|사이)|모두에서|둘\s*다|각각"
)


def _content_match(question: str, selected: list[ScopeDocument]) -> ScopeDocument | None:
    if len(selected) < 2:
        return None
    question = _normalize(question)
    if _MULTI_DOCUMENT.search(question):
        return None
    terms_by_doc = []
    for doc in selected:
        terms = {_normalize(term).strip() for term in doc.topic_terms}
        terms.update(extract_topic_terms([doc.content_title or "", *doc.topic_terms]))
        terms.update(extract_topic_terms(splitext(name)[0] for name in document_names(doc)))
        terms_by_doc.append(terms)

    # Analyze each word independently. Kiwi separates particles and dependent nouns
    # from the topic even when a colloquial spelling is unknown in sentence context.
    registered = set().union(*terms_by_doc)
    query = set()
    references = set()
    for word in re.finditer(r"\w+", question):
        tokens = _word_tokens(word[0])
        # A topic joined to a document noun can be returned as one unknown word.
        # Split only at a registered topic boundary and preserve an exact full term.
        for token in tokens:
            if token.oov and token.form not in registered:
                attached = re.fullmatch(rf"(.+){_DOCUMENT_NOUN}", token.form)
                if attached and attached[1] in registered:
                    query.add(attached[1])
                    references.add(attached[1])
        reference = any(token.tag == "NNB" or re.fullmatch(_DOCUMENT_NOUN, token.form) for token in tokens)
        for parts in _topic_phrases(tokens):
            nouns = [part for part in parts if len(part) >= 2]
            if not nouns and len(parts) > 1:
                nouns = ["".join(parts)]
            query.update(nouns)
            if reference or re.match(rf"\s*{_DOCUMENT_NOUN}", question[word.end():]):
                references.update(nouns)
    query.difference_update(_GENERAL_TERMS)
    if not query:
        return None
    # A short noun before an explicit document reference can abbreviate a longer
    # title noun. Never truncate a longer query noun to fit a shorter topic.
    matches = []
    for terms in terms_by_doc:
        overlap = query.intersection(terms)
        overlap.update(noun for noun in references & query if any(term.startswith(noun) for term in terms))
        matches.append(overlap)
    if "비교" in question and sum(bool(match) for match in matches) != 1:
        return None
    owners = Counter(term for terms in matches for term in terms)
    # One distinctive long noun or two short nouns. Shared words cannot decide scope alone.
    scores = []
    for terms in matches:
        unique = [term for term in terms if owners[term] == 1]
        score = sum(min(4, len(term)) for term in unique)
        score += sum(1 for term in unique if len(term) == 2 and term in references)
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
        for match in re.finditer(pattern, normalized):
            start, end = match.span()
            # A Korean alias may carry a particle, but cannot split a lexical noun.
            if suffix := re.match(r"[가-힣]+", normalized[end:]):
                stem = re.search(r"[가-힣]+$", name)
                if stem and any(token.start < len(stem[0]) < token.start + token.len
                                for token in _word_tokens(stem[0] + suffix[0])):
                    continue
            spans.add((start, end))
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
