"""Read-only graph of document excerpts and verified references."""

from __future__ import annotations

import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from decimal import Decimal
from itertools import combinations, islice, zip_longest
from urllib.parse import quote, urlencode

from fastapi import APIRouter, HTTPException, Query

from ..rag_adapter import chunk_bboxes, is_search_only_chunk

FLAG = "REPORTANCHOR_PLUGIN_CHUNK_GRAPH"
MAX_NODES = 200
RELATED_THRESHOLD = 0.28
WON_SCALE = {"원": 0, "천원": 3, "만원": 4, "백만원": 6, "천만원": 7, "억원": 8, "조원": 12}
UNIT_FAMILIES = {
    "원": WON_SCALE,
    "달러": ("us$", "usd", "달러"),
    "일": ("일", "박"),
    # 비율(%)과 비율의 차이(%p)는 다른 값이다. 사람 수(명)와 건수(건)도 섞지 않는다.
    "%": ("%", "퍼센트"),
    "%p": ("%p", "p"),
    "명": ("명",),
    "건": ("건",),
    "개·곳": ("개", "곳"),
    # 기간은 개월로 환산해 비교한다(1년과 12개월은 같은 값). "1월" 같은 달 이름은 기간이 아니다.
    "기간": ("년", "개월", "분기"),
    "월": ("월",),
    "배·회": ("배", "회"),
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
COUNTER = (rf"(?i:{UNITS}|쪽|장|매|부|권|번|대|종|점)"
           rf"{PARTICLE}*(?:입니다|이다|입니다만|인|이면)?(?=$|\W)")
REFERENCE = re.compile(
    r"(?<!\w)(?:(?:표|그림)[ \t]*\d+(?:[-.]\d+)*|제[ \t]*\d+[ \t]*장)"
    r"(?![-.]\d|[ \t]*[%％])"
    rf"(?!의?\s*(?:개수|건수|쪽수|장수|[（(]?{COUNTER}))"
    r"(?=$|\W|(?:에서|은|는|이|가|을|를|에|의|과|와)(?:$|\W)|참조|참고)"
)
HEADING = re.compile(r"^(?:[■□▶]|제\s*\d+\s*[장절](?:\s|$)|\d+(?:\.\d+)*[.)]\s+\S)")
METRIC_ENDING = re.compile(
    r"(?:비|액|량|율|률|가격|단가|요금|비용|예산|수익|수입|지출|매출|이익|손실|원가|자산|부채|"
    r"인구|인원|승객|이용자|참여자|방문자|가입자|근로자|직원|건수|인원수|기간|일수|횟수|비중|면적|거리|실적|"
    r"revenue|profit|costs?|budget|passengers|sales|income|rate)$"
)
METRIC_MODIFIER = re.compile(r"([가-힣]{2,})[ \t]+$")
NUMBER = r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?"
MEASUREMENT = re.compile(
    r"[ \t:：=|()（）]*"
    rf"(?P<value>(?P<prefix>US\$|USD)[ \t]*(?P<dollars>{NUMBER})(?![.,]\d)"
    rf"|(?P<number>{NUMBER})[ \t]*(?P<unit>{UNITS}))"
    rf"(?={PARTICLE}*(?:입니다|이다|인|이면)?(?:$|\W))", re.I)
STOP = set("대한 관련 기준 단위 그림 참조 참고 자료 현황 보고서 결과 다음 경우 내용 각각 전체 합계 있다 한다 이다 "
           "입니다 됩니다 있습니다 대비 증가 감소 따라 위한 통해 해당 것으로 및 또는 사업".split())
STOP.update(UNIT_FAMILY)
STOP.update("kg km kwh mw 시간 이상 이하 초과 미만 포함 제외 세전 세후 연결 별도 국내 해외 상반기 하반기".split())


def plugin_enabled(env: Mapping[str, str] | None = None) -> bool:
    value = (os.environ if env is None else env).get(FLAG, "true")
    return value.strip().lower() not in {"0", "false", "off", "no"}


def _keywords(text):
    for word in re.findall(r"[가-힣]{2,}|[a-z]{2,}", text.lower()):
        word = re.sub(r"(?<=[가-힣]{2})(?:에서|으로|이다|입니다|은|는|을|를|이|가|의|와|과|로)$", "", word)
        if word not in STOP and len(word) <= 24:
            yield word


def _metric_values(text):
    """Keep the source spelling for highlights and compare only explicit measurements."""
    text = REFERENCE.sub(" ", text)
    result = defaultdict(lambda: defaultdict(dict))
    for match in re.finditer(r"[가-힣]{2,}|[a-zA-Z]{2,}", text):
        metric = next(_keywords(match.group()), None)
        if not metric or not METRIC_ENDING.search(metric):
            continue
        if metric in {"기간", "일수", "비율", "비중", "횟수", "금액", "건수"}:
            modifier = METRIC_MODIFIER.search(text[:match.start()])
            if modifier and modifier[1] not in STOP:
                metric = f"{modifier[1]} {metric}"
        position = match.end()
        while measurement := MEASUREMENT.match(text, position):
            position = measurement.end()
            value = measurement["value"]
            if len(value) > 32:
                continue
            unit = re.sub(r"\s", "", measurement["prefix"] or measurement["unit"])
            number = (measurement["number"] or measurement["dollars"]).replace(",", "")
            # A year introducing a financial figure is context, not the amount.
            if unit == "년" and re.fullmatch(r"(?:19|20)\d{2}", number) and not metric.endswith("기간"):
                continue
            family = UNIT_FAMILY.get(unit.lower(), unit.lower())
            amount = Decimal(f"{number}e{WON_SCALE.get(unit, 0)}") * PERIOD_MONTHS.get(unit, 1)
            result[metric][family][amount] = (value, unit)
    return result


def _differences(left, right):
    for family, values in left.items():
        if family not in right:
            continue
        other = right[family]
        a = [value for key, value in values.items() if key not in other]
        b = [value for key, value in other.items() if key not in values]
        if a and b:
            left_unit, right_unit = a[0][1], b[0][1]
            unit = left_unit if left_unit == right_unit else f"{left_unit}/{right_unit}"
            return [value for value, _ in a[:4]], [value for value, _ in b[:4]], unit
    return None


def _caption(text):
    """Only a heading can define an anchor. Ordinary mentions cannot define one."""
    line = text.strip().split("\n", 1)[0]
    if line.startswith("(") and line.endswith(")"):
        return None
    line = line.lstrip("[<〈【( ")
    match = REFERENCE.match(line)
    if not match or len(line) > 100:
        return None
    tail = line[match.end():]
    if tail and not re.match(r"[\s\]〉>】).:：]", tail):
        return None
    if re.search(r"참조|참고|따르면|보면|에서|와 같이|한다|이다|습니다|[.!?]$", tail):
        return None
    return re.sub(r"\s", "", match.group())


def _document_chunks(doc_id, demo, anchors):
    section = ""
    for chunk_id, chunk in demo.lookup.items():
        text = chunk.get("text", "").strip()
        pages = chunk.get("pdf_pages") or [chunk.get("page")]
        if not text or not pages[0] or is_search_only_chunk(chunk, getattr(demo, "blocks", {})):
            continue
        first = text.split("\n", 1)[0].strip()
        if HEADING.match(first) and len(first) <= 90:
            section = first
        table = chunk.get("table_context") or {}
        title = table.get("title") or table.get("table_title") or chunk.get("caption") or ""
        if isinstance(title, dict):
            title = title.get("text", "")
        key = (doc_id, chunk_id)
        anchor = _caption(title) or _caption(first)
        if anchor:
            anchors[doc_id, anchor].append(key)
        yield key, (chunk, pages[0], chunk.get("section") or title or section or "본문")


def _node(key, item, doc, demo):
    doc_id, chunk_id = key
    chunk, page, section = item
    text = chunk["text"].strip()
    context = chunk.get("table_context") or {}
    unit = context.get("unit")
    if unit and unit not in text:
        text = f"단위 {unit}\n{text}"
    snippet = text[:420]
    spans = chunk.get("source_spans", [])
    blocks = getattr(demo, "blocks", {})
    first = blocks.get(spans[0]["block_id"], {}) if spans else {}
    kind = chunk.get("kind") or ("table" if chunk.get("table_context") else first.get("kind", "text"))
    node = dict(id=f"{doc_id}:{chunk_id}", chunk_id=chunk_id, doc_id=doc_id, doc_title=doc["title"][:120],
                section=section[:90], page=page, kind=kind, label=" ".join(snippet.split())[:36], snippet=snippet)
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


def _similarity_edges(nodes, terms):
    frequency = Counter(word for words in terms for word in words)
    vectors = []
    for words in terms:
        weighted = {word: count * (1 + math.log((len(nodes) + 1) / (frequency[word] + 1)))
                    for word, count in words.items()}
        norm = math.hypot(*weighted.values()) or 1
        vectors.append({word: weight / norm for word, weight in weighted.items()})
    values = [_metric_values(node["snippet"]) for node in nodes]
    candidates = []
    for i, j in combinations(range(len(nodes)), 2):
        shared = vectors[i].keys() & vectors[j].keys()
        if not shared:
            continue
        scores = {word: vectors[i][word] * vectors[j][word] for word in shared}
        similarity = min(1., round(math.fsum(scores.values()), 4))
        metrics = values[i].keys() & values[j].keys()
        for metric in sorted(metrics, key=lambda word: (-scores.get(word.split()[-1], 0), word)):
            difference = _differences(values[i][metric], values[j][metric])
            if difference:
                candidates.append((similarity, i, j, "contrast", metric, difference))
                break
        else:
            if similarity >= RELATED_THRESHOLD:
                subject = min(shared, key=lambda word: (-scores[word], word))
                candidates.append((similarity, i, j, "related", subject, None))

    degree = Counter()
    for weight, i, j, kind, subject, difference in sorted(candidates, key=lambda pair: -pair[0]):
        limit = 2 if kind == "contrast" else 4
        if max(degree[i, kind], degree[j, kind]) >= limit:
            continue
        degree[i, kind] += 1
        degree[j, kind] += 1
        edge = dict(source=nodes[i]["id"], target=nodes[j]["id"], type=kind, directed=False, weight=weight)
        if difference:
            left, right, unit = difference
            edge["contrast_details"] = dict(subject=subject.split()[-1], left=left, right=right,
                                            metric=subject, unit=unit)
            edge["reason"] = f"{subject}: {left[0]} vs {right[0]}"
        else:
            edge["reason"] = f"두 원문에 ‘{subject}’ 표현이 공통으로 나옵니다."
        yield edge


def _place(nodes, terms, edges):
    groups = {node["id"]: [i] for i, node in enumerate(nodes)}
    for edge in sorted(edges, key=lambda e: (e["type"] != "contrast", -e["weight"])):
        if edge["type"] == "influence":
            continue
        a, b = groups[edge["source"]], groups[edge["target"]]
        if a is b or len(a) + len(b) > 18:
            continue
        merged = a + b
        for i in merged:
            groups[nodes[i]["id"]] = merged
    unique = {members[0]: members for members in groups.values()}
    # Keep the overview legible even when most excerpts have no neighbours.
    ranked = sorted(unique.values(), key=len, reverse=True)
    topics = ranked[:12]
    keywords = [set().union(*(terms[i] for i in topic)) for topic in topics]
    for members in ranked[12:]:
        words = set().union(*(terms[i] for i in members))
        nearest = min(range(len(topics)), key=lambda i: (
            -len(words & keywords[i]), nodes[topics[i][0]]["doc_id"] != nodes[members[0]]["doc_id"], len(topics[i])))
        topics[nearest].extend(members)
        keywords[nearest].update(words)
    clusters = []
    columns = math.ceil(math.sqrt(len(topics) * 1.4))
    for index, members in enumerate(topics):
        words = Counter(word for i in members for word in terms[i])
        label = min(words, key=lambda word: (not re.search("[가-힣]", word), -words[word], word),
                    default=nodes[members[0]]["section"])
        x, y = index % columns * 800, index // columns * 600
        cluster_id = f"topic-{index}"
        clusters.append(dict(id=cluster_id, label=label, count=len(members), x=x, y=y))
        width = math.ceil(math.sqrt(len(members)))
        for position, i in enumerate(members):
            row, column = divmod(position, width)
            if row % 2:
                column = width - column - 1
            nodes[i].update(cluster_id=cluster_id, x=x + (column - (width - 1) / 2) * 150,
                            y=y + (row - (math.ceil(len(members) / width) - 1) / 2) * 100)
    return clusters


def _graph(state, doc_ids, limit):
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
            available = dict(_document_chunks(doc_id, demo, anchors))
            if available:
                demos[doc_id] = demo
                chunks[doc_id] = available

    selected, references = {}, {}

    def include(key):
        if len(selected) < limit and key not in selected and key in chunks.get(key[0], {}):
            item = chunks[key[0]][key]
            selected[key] = _node(key, item, documents[key[0]], demos[key[0]])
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
    terms = [Counter(_keywords(node["snippet"])) for node in nodes]
    edges = list(islice(_influence(selected, references), 2 * limit))
    edges.extend(_similarity_edges(nodes, terms))
    clusters = _place(nodes, terms, edges)
    return dict(clusters=clusters, nodes=nodes, edges=edges)


def create_router(state) -> APIRouter:
    router = APIRouter(prefix="/api/plugins/chunk-graph")

    @router.get("/status")
    def status():
        return {"enabled": plugin_enabled()}

    @router.get("")
    def graph(doc_ids: str | None = None, session_id: str | None = None,
              max_nodes: int = Query(default=120, ge=1, le=MAX_NODES)):
        if not plugin_enabled():
            raise HTTPException(404, "관계 지도가 꺼져 있습니다.")
        # Keep session_id in the public contract. Only explicit document references establish direction.
        return _graph(state, doc_ids, max_nodes)

    return router
