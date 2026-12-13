"""Read-only graph of document excerpts and verified references."""

from __future__ import annotations

import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations, islice, zip_longest
from urllib.parse import quote, urlencode

from fastapi import APIRouter, HTTPException, Query

from rag.retrieval.tokenizer import kiwi

from ..rag_adapter import chunk_bboxes, is_search_only_chunk

FLAG = "REPORTANCHOR_PLUGIN_CHUNK_GRAPH"


@dataclass(frozen=True)
class ChunkGraphConfig:
    max_nodes: int = 200
    default_nodes: int = 120
    influence_multiplier: int = 2
    max_value_chars: int = 32
    max_contrast_values: int = 4
    snippet_chars: int = 420
    title_chars: int = 120
    section_chars: int = 90
    label_chars: int = 36
    caption_chars: int = 100
    similarity_threshold: float = 0.28
    similarity_digits: int = 4
    contrast_degree: int = 2
    related_degree: int = 4
    max_clusters: int = 18  # Maximum members per merge before layout.
    max_topics: int = 12
    grid_aspect: float = 1.4
    topic_spacing: tuple[int, int] = (800, 600)
    node_spacing: tuple[int, int] = (150, 100)


DEFAULT_CONFIG = ChunkGraphConfig()
MAX_NODES = DEFAULT_CONFIG.max_nodes
RELATED_THRESHOLD = DEFAULT_CONFIG.similarity_threshold
WON_SCALE = {"원": 0, "천원": 3, "만원": 4, "백만원": 6, "천만원": 7, "억원": 8, "조원": 12}
# Only group explicit equivalents. Other units compare by their own spelling.
UNIT_FAMILIES = {
    "원": WON_SCALE,
    "달러": ("us$", "usd", "달러"),
    "%": ("%", "퍼센트"),
    # 기간은 개월로 환산해 비교한다(1년과 12개월은 같은 값). "1월" 같은 달 이름은 기간이 아니다.
    "기간": ("년", "개월", "분기"),
}
PERIOD_MONTHS = {"년": 12, "분기": 3, "개월": 1}
UNIT_FAMILY = {unit: family for family, units in UNIT_FAMILIES.items() for unit in units}
UNITS = (r"(?:조|억|천만|백만|만|천)[ \t]*원|원|달러|US\$|USD|%p?|p|퍼센트|명|건|톤|"
         r"개월|개|곳|배|회|kg|km|kWh|MW|시간|년|월|분기|일|박")
# Match the whole counter token, including stacked particles as in "장만으로도".
# A following noun like "개요" must remain available as a caption title.
PARTICLE = (
    r"(?>이라도|이라면|이나마|이랑|이나|라도|라면|랑|부터|까지|마다|밖에|조차|마저|"
    r"으로|로서|로써|에서|에게|한테|보다|처럼|만큼|대로|하고|께서|든지|커녕|"
    r"[은는이가을를의에과와씩만도뿐로께나든쯤])"
)
UNIT_END = rf"{PARTICLE}*(?:입니다만|입니다|이다|인|이면)?(?=$|\W)"
COUNTER = rf"(?i:{UNITS}|쪽|장|매|부|권|번|대|종|점){UNIT_END}"
REFERENCE = re.compile(
    r"(?<!\w)(?:(?:표|그림)[ \t]*\d+(?:[-.]\d+)*|제[ \t]*\d+[ \t]*장)"
    r"(?![-.]\d|[ \t]*[%％])"
    rf"(?!의?\s*(?:개수|건수|쪽수|장수|[（(]?{COUNTER}))"
    r"(?=$|\W|(?:에서|은|는|이|가|을|를|에|의|과|와)(?:$|\W)|참조|참고)"
)
HEADING = re.compile(r"^(?:[■□▶]|제\s*\d+\s*[장절](?:\s|$)|\d+(?:\.\d+)*[.)]\s+\S)")
NUMBER = r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?"
MEASUREMENT = re.compile(
    r"(?<![\d.,])"
    rf"(?P<value>(?P<prefix>US\$|USD)[ \t]*(?P<dollars>{NUMBER})(?![.,]\d)"
    rf"|(?P<number>{NUMBER})[ \t]*(?P<unit>{UNITS}))"
    # A rate or product cannot be compared using only its first unit.
    r"(?![ \t]*[/／⁄∕·⋅×*^])"
    rf"(?={UNIT_END})", re.I)
UNIT = re.compile(UNITS, re.I)
HEADER_UNIT = re.compile(rf"[(（\[]\s*({UNITS})\s*[)）\]]\s*$", re.I)
STOP = set("대한 관련 단위 그림 참조 참고 자료 현황 보고서 다음 경우 내용 각각 있다 한다 이다 "
           "입니다 됩니다 있습니다 따라 위한 통해 해당 것으로 및 또는".split())


def plugin_enabled(env: Mapping[str, str] | None = None) -> bool:
    value = (os.environ if env is None else env).get(FLAG, "true")
    return value.strip().lower() not in {"0", "false", "off", "no"}


def _keywords(text):
    for word in re.findall(r"[가-힣]{2,}|[a-z]{2,}", text.lower()):
        word = re.sub(r"(?<=[가-힣]{2})(?:에서|으로|이다|입니다|은|는|을|를|이|가|의|와|과|로)$", "", word)
        if word not in STOP and not UNIT.fullmatch(word):
            yield word


def _table_values(headers, value, declared_unit):
    """Bind a value to its full header path, keeping row and column qualifiers together."""
    labels = []
    for header in headers:
        if not isinstance(header, str):
            continue
        header = header.strip()
        if match := HEADER_UNIT.search(header):
            declared_unit = match[1]
            header = header[:match.start()].strip()
        if header and not re.fullmatch(r"\d+년?", header):
            labels.append(header)
    if not labels:
        return
    metric = " ".join(labels).lower()
    value = value.strip()
    if match := MEASUREMENT.fullmatch(value):
        yield metric, match, value
    elif isinstance(declared_unit, str) and UNIT.fullmatch(declared_unit) and re.fullmatch(NUMBER, value):
        if match := MEASUREMENT.fullmatch(value + declared_unit):
            yield metric, match, value


def _preceding_label(prefix):
    """Keep the source phrase after the last clause boundary, including its qualifiers."""
    key = prefix.rstrip(":：= (（")
    phrase = re.split(r"[,.;:：=!?]", key)[-1].strip()
    if not phrase or not re.search(r"[가-힣A-Za-z]", phrase):
        return ""
    if key != prefix:
        return " ".join(phrase.lower().split())  # An explicit key supplies its own boundary.

    # Only cut at a word boundary. Splitting inside an unfamiliar compound can
    # discard part of the metric when the tokenizer guesses a particle.
    for token in reversed(kiwi.tokenize(phrase)):
        end = token.start + token.len
        if end < len(phrase) and phrase[end].isspace() and token.tag.startswith(("J", "E", "V")):
            phrase = phrase[end:]
            break
    words = phrase.lower().split()
    words[-1] = re.sub(r"(?<=[가-힣]{2})(?:은|는|이|가)$", "", words[-1])
    if words[-1] in STOP or UNIT.fullmatch(words[-1]):
        return ""
    return " ".join(words)


def _measurements(text, context):
    """Prefer ingestion's cell bindings, then delimited tables and adjacent prose quantities."""
    unit = context.get("unit")
    cells = context.get("cells")
    if isinstance(cells, list) and cells:
        for cell in cells:
            if not isinstance(cell, dict) or not isinstance(cell.get("value"), str):
                continue
            headers = []
            for axis in ("row", "column"):
                path = cell.get(f"display_{axis}_header_path") or cell.get(f"{axis}_header_path")
                if isinstance(path, list):
                    headers.extend(path)
            yield from _table_values(headers, cell["value"], cell.get("unit") or unit)
        return

    headers = context.get("column_headers") or []
    for line in text.splitlines():
        if "|" in line or "\t" in line:
            cells = [cell.strip() for cell in re.split(r"[|\t]", line.strip().strip("|"))]
            if all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                continue
            numeric = [bool(MEASUREMENT.fullmatch(cell) or re.fullmatch(NUMBER, cell)) for cell in cells]
            if not any(numeric):
                headers = cells
                continue
            row = "" if numeric[0] else cells[0]
            for index, value in enumerate(cells):
                if not numeric[index]:
                    continue
                column = headers[index] if len(headers) == len(cells) else ""
                yield from _table_values([row, column], value, unit)
            continue

        headers = []
        line = REFERENCE.sub(";", line)
        start = 0
        metric = ""
        for match in MEASUREMENT.finditer(line):
            prefix = line[start:match.start()].strip()
            start = match.end()
            # A bare sequence of measurements shares the preceding label. Punctuation
            # and unrelated text end the binding. No metric vocabulary is required.
            if prefix:
                metric = _preceding_label(prefix)
            if metric:
                yield metric, match, match["value"]


def _metric_values(text, context=None, config=DEFAULT_CONFIG):
    """Keep source spelling for highlights and compare only unit-bound quantities."""
    result = defaultdict(lambda: defaultdict(dict))
    for metric, measurement, value in _measurements(text, context or {}):
        if len(value) > config.max_value_chars:
            continue
        unit = re.sub(r"\s", "", measurement["prefix"] or measurement["unit"])
        number = (measurement["number"] or measurement["dollars"]).replace(",", "")
        if unit == "년" and re.fullmatch(r"(?:19|20)\d{2}", number):
            continue  # Calendar years introduce measurements and are not durations.
        family = UNIT_FAMILY.get(unit.lower(), unit.lower())
        amount = Decimal(f"{number}e{WON_SCALE.get(unit, 0)}") * PERIOD_MONTHS.get(unit, 1)
        result[metric][family][amount] = (value, unit)
    return result


def _differences(left, right, config=DEFAULT_CONFIG):
    for family, values in left.items():
        if family not in right:
            continue
        other = right[family]
        a = [value for key, value in values.items() if key not in other]
        b = [value for key, value in other.items() if key not in values]
        if a and b:
            left_unit, right_unit = a[0][1], b[0][1]
            unit = left_unit if left_unit == right_unit else f"{left_unit}/{right_unit}"
            limit = config.max_contrast_values
            return [value for value, _ in a[:limit]], [value for value, _ in b[:limit]], unit
    return None


def _caption(text, config=DEFAULT_CONFIG, *, declared=False):
    """Only a heading can define an anchor. Ordinary mentions cannot define one."""
    line = text.strip().split("\n", 1)[0]
    if line.startswith("(") and line.endswith(")"):
        return None
    line = line.lstrip("[<〈【( ")
    match = REFERENCE.match(line)
    if not match or (not declared and len(line) > config.caption_chars):
        return None
    tail = line[match.end():]
    if tail and not re.match(r"[\s\]〉>】).:：]", tail):
        return None
    if not declared and re.search(r"(?:참조|참고|따르면|보면|에서|와 같이|한다|이다|습니다|[.!?])$", tail):
        return None
    return re.sub(r"\s", "", match.group())


def _document_chunks(doc_id, demo, anchors, config):
    section = ""
    for chunk_id, chunk in demo.lookup.items():
        text = chunk.get("text", "").strip()
        pages = chunk.get("pdf_pages") or [chunk.get("page")]
        if not text or not pages[0] or is_search_only_chunk(chunk, getattr(demo, "blocks", {})):
            continue
        first = text.split("\n", 1)[0].strip()
        if HEADING.match(first) and len(first) <= config.section_chars:
            section = first
        table = chunk.get("table_context") or {}
        title = table.get("title") or table.get("table_title") or chunk.get("caption") or ""
        if isinstance(title, dict):
            title = title.get("text", "")
        key = (doc_id, chunk_id)
        anchor = _caption(title, config, declared=True) or _caption(first, config)
        if anchor:
            anchors[doc_id, anchor].append(key)
        yield key, (chunk, pages[0], chunk.get("section") or title or section or "본문")


def _node(key, item, doc, demo, config):
    doc_id, chunk_id = key
    chunk, page, section = item
    text = chunk["text"].strip()
    context = chunk.get("table_context") or {}
    unit = context.get("unit")
    if unit and unit not in text:
        text = f"단위 {unit}\n{text}"
    snippet = text[:config.snippet_chars]
    spans = chunk.get("source_spans", [])
    blocks = getattr(demo, "blocks", {})
    first = blocks.get(spans[0]["block_id"], {}) if spans else {}
    kind = chunk.get("kind") or ("table" if chunk.get("table_context") else first.get("kind", "text"))
    node = dict(id=f"{doc_id}:{chunk_id}", chunk_id=chunk_id, doc_id=doc_id,
                doc_title=doc["title"][:config.title_chars], section=section[:config.section_chars],
                page=page, kind=kind, label=" ".join(snippet.split())[:config.label_chars], snippet=snippet)
    boxes = chunk_bboxes(demo, chunk, page) if spans and blocks else []
    if boxes:
        node["bbox"] = [op(values) for op, values in zip((min, min, max, max), zip(*boxes))]
        node["region_image_url"] = (f"/api/documents/{quote(doc_id, safe='')}/pages/{page}/region?"
                                    + urlencode({"chunk_id": chunk_id}))
    return node


def _references(key, text, anchors):
    for match in REFERENCE.finditer(text):
        ref = match.group()
        targets = anchors.get((key[0], re.sub(r"\s", "", ref)), [])
        if len(targets) == 1 and targets[0] != key:
            yield targets[0], ref


def _influence(nodes, references):
    seen = set()
    for key, node in nodes.items():
        for target, ref in references[key]:
            if target in nodes and (key, target) not in seen:
                seen.add((key, target))
                yield dict(source=node["id"], target=nodes[target]["id"], type="influence", directed=True,
                           weight=1, reason=f'원문에서 p.{nodes[target]["page"]}의 {ref} 항목을 참조합니다.')


def _similarity_edges(nodes, terms, values, config):
    frequency = Counter(word for words in terms for word in words)
    vectors = []
    for words in terms:
        weighted = {word: count * (1 + math.log((len(nodes) + 1) / (frequency[word] + 1)))
                    for word, count in words.items()}
        norm = math.hypot(*weighted.values()) or 1
        vectors.append({word: weight / norm for word, weight in weighted.items()})
    candidates = []
    for i, j in combinations(range(len(nodes)), 2):
        shared = vectors[i].keys() & vectors[j].keys()
        metrics = values[i].keys() & values[j].keys()
        if not shared and not metrics:
            continue
        scores = {word: vectors[i][word] * vectors[j][word] for word in shared}
        similarity = min(1., round(math.fsum(scores.values()), config.similarity_digits))
        for metric in sorted(metrics, key=lambda word: (-scores.get(word.split()[-1], 0), word)):
            difference = _differences(values[i][metric], values[j][metric], config)
            if difference:
                candidates.append((similarity, i, j, "contrast", metric, difference))
                break
        else:
            if shared and similarity >= config.similarity_threshold:
                subject = min(shared, key=lambda word: (-scores[word], word))
                candidates.append((similarity, i, j, "related", subject, None))

    degree = Counter()
    for weight, i, j, kind, subject, difference in sorted(candidates, key=lambda pair: -pair[0]):
        limit = config.contrast_degree if kind == "contrast" else config.related_degree
        if max(degree[i, kind], degree[j, kind]) >= limit:
            continue
        degree[i, kind] += 1
        degree[j, kind] += 1
        edge = dict(source=nodes[i]["id"], target=nodes[j]["id"], type=kind, directed=False, weight=weight)
        if difference:
            left, right, unit = difference
            # A proper name can prefix a whole row of fields. Keep it for
            # matching, but leave it out of the field label in the excerpt.
            if " " in subject and len(values[i]) > 1 and len(values[j]) > 1:
                prefix, field = subject.split(" ", 1)
                if all(token.tag == "NNP" for token in kiwi.tokenize(prefix)):
                    subject = field
            edge["contrast_details"] = dict(subject=subject.split()[-1], left=left, right=right,
                                            metric=subject, unit=unit)
            edge["reason"] = f"{subject}: {left[0]} vs {right[0]}"
        else:
            edge["reason"] = f"두 원문에 ‘{subject}’ 표현이 공통으로 나옵니다."
        yield edge


def _place(nodes, terms, edges, config):
    groups = {node["id"]: [i] for i, node in enumerate(nodes)}
    for edge in sorted(edges, key=lambda e: (e["type"] != "contrast", -e["weight"])):
        if edge["type"] == "influence":
            continue
        a, b = groups[edge["source"]], groups[edge["target"]]
        if a is b or len(a) + len(b) > config.max_clusters:
            continue
        merged = a + b
        for i in merged:
            groups[nodes[i]["id"]] = merged
    unique = {members[0]: members for members in groups.values()}
    # Keep the overview legible even when most excerpts have no neighbours.
    ranked = sorted(unique.values(), key=len, reverse=True)
    topics = ranked[:config.max_topics]
    keywords = [set().union(*(terms[i] for i in topic)) for topic in topics]
    for members in ranked[config.max_topics:]:
        words = set().union(*(terms[i] for i in members))
        nearest = min(range(len(topics)), key=lambda i: (
            -len(words & keywords[i]), nodes[topics[i][0]]["doc_id"] != nodes[members[0]]["doc_id"], len(topics[i])))
        topics[nearest].extend(members)
        keywords[nearest].update(words)
    clusters = []
    columns = math.ceil(math.sqrt(len(topics) * config.grid_aspect))
    for index, members in enumerate(topics):
        words = Counter(word for i in members for word in terms[i])
        label = min(words, key=lambda word: (not re.search("[가-힣]", word), -words[word], word),
                    default=nodes[members[0]]["section"])
        x, y = index % columns * config.topic_spacing[0], index // columns * config.topic_spacing[1]
        cluster_id = f"topic-{index}"
        clusters.append(dict(id=cluster_id, label=label, count=len(members), x=x, y=y))
        width = math.ceil(math.sqrt(len(members)))
        for position, i in enumerate(members):
            row, column = divmod(position, width)
            if row % 2:
                column = width - column - 1
            nodes[i].update(cluster_id=cluster_id, x=x + (column - (width - 1) / 2) * config.node_spacing[0],
                            y=y + (row - (math.ceil(len(members) / width) - 1) / 2) * config.node_spacing[1])
    return clusters


def _graph(state, doc_ids, limit, config=DEFAULT_CONFIG):
    requested = None if doc_ids is None else {item.strip() for item in doc_ids.split(",")}
    documents = {}
    for doc in state.rag.documents():
        doc_id = doc.get("document_id") or doc["id"]
        if doc.get("active", True) and (requested is None or doc_id in requested):
            documents[doc_id] = doc
    anchors = defaultdict(list)
    demos, chunks = {}, {}
    for doc_id in documents:
        if len(demos) == limit:
            break
        demo = state.rag.demo(doc_id)
        if demo is not None:
            available = dict(_document_chunks(doc_id, demo, anchors, config))
            if available:
                demos[doc_id] = demo
                chunks[doc_id] = available

    selected, references = {}, {}

    def include(key):
        if len(selected) < limit and key not in selected and key in chunks.get(key[0], {}):
            item = chunks[key[0]][key]
            selected[key] = _node(key, item, documents[key[0]], demos[key[0]], config)
            # Resolve on original text so a clipped "표 31" cannot become a reference to "표 3".
            references[key] = list(_references(key, item[0]["text"], anchors))

    # Round-robin prevents one long document from exhausting the sample.
    for batch in zip_longest(*chunks.values()):
        for key in batch:
            if key is not None:
                include(key)
        # A referenced caption may be far outside the first pages of a long document.
        for key in batch:
            for target, _ in references.get(key, []):
                include(target)
        if len(selected) == limit:
            break
    nodes = list(selected.values())
    # Display limits must not truncate a number or change its unit.
    originals = [chunks[key[0]][key][0] for key in selected]
    terms = [Counter(_keywords(chunk["text"])) for chunk in originals]
    values = [_metric_values(chunk["text"], chunk.get("table_context"), config) for chunk in originals]
    edges = list(islice(_influence(selected, references), config.influence_multiplier * limit))
    edges.extend(_similarity_edges(nodes, terms, values, config))
    clusters = _place(nodes, terms, edges, config)
    return dict(clusters=clusters, nodes=nodes, edges=edges)


def create_router(state, config: ChunkGraphConfig = DEFAULT_CONFIG) -> APIRouter:
    router = APIRouter(prefix="/api/plugins/chunk-graph")

    @router.get("/status")
    def status():
        return {"enabled": plugin_enabled()}

    @router.get("")
    def graph(doc_ids: str | None = None, session_id: str | None = None,
              max_nodes: int = Query(default=config.default_nodes, ge=1, le=config.max_nodes)):
        if not plugin_enabled():
            raise HTTPException(404, "관계 지도가 꺼져 있습니다.")
        # Keep session_id in the public contract. Only explicit document references establish direction.
        return _graph(state, doc_ids, max_nodes, config)

    return router
