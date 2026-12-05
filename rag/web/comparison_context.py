"""Stateless comparison history supplied by the active browser tab."""
from dataclasses import dataclass
import re

from rag.contracts import ComparisonConstraint, ComparisonPeriod, ComparisonSpec, ComparisonTarget
from rag.nodes.define_comparison import validate_spec

MAX_HISTORY = 24
DECAY = 0.8
_REF = re.compile(r"[A-Za-z0-9_-]{1,80}")
_INTENT_PREFIX = re.compile(r"(?:그럼|그러면|아까(?:의)?|앞서|방금|직전에?|이전에?)[,，]?\s*")
_COMPARISON_REFERENCE = re.compile(
    r"(?:비교(?:한|했던)(?:건|거|것|내용)|(?:그|해당)비교|그차이)(?:은|는|이|가)?"
)
_RESULT_FILLER = re.compile(r"^(?:(?:아니(?:요)?|그래서|그럼|그러면)[,，]*)+")
_RESULT_TIME = re.compile(r"^(?:아까(?:의)?|앞서|방금|직전(?:에)?|이전(?:에)?)[,，]?")
_RESULT_REQUEST = re.compile(
    r"(?:비교만(?:하지|보여주지)말고)?(?:(?:네가|너가|니가))?"
    r"(?:비교(?:한|했던|의)?)?(?:결과|결론)(?:는|은|이|가|를|도|만)?"
    r"(?:(?:한문장으로|말로|쉽게|자연스럽게)?(?:설명해|말(?:을)?해|정리해|알려|보여)"
    r"(?:줘(?:야지)?|주세요|줄래(?:요)?|달라고)"
    r"|뭐(?:야|예요|였어|였지)|무엇(?:이야|인가요)|어떻게됐(?:어|나요))"
)
_RATE = re.compile(
    r"(?:몇(?:퍼센트|%)"
    r"(?:(?:차이|증가|감소)(?:가|는|가나|가나는|였|였는지|가났|나)?|늘었|줄었|였)?"
    r"(?:어|야|나요|지|죠|거지|나요)?|(?:증감률|증가율|감소율)(?:은|는|이)?"
    r"(?:얼마(?:나)?(?:야|예요)?|알려줘|계산해줘|보여줘)?)"
)
_AMOUNT = re.compile(
    r"(?:얼마(?:나)?(?:차이(?:나|나는|났)|늘었|줄었|증가했|감소했)(?:어|야|나요|거지|지)?"
    r"|(?:증감액|증가액|감소액|차액|차이)(?:은|는|가|이|를|을)?"
    r"(?:얼마(?:나)?(?:야|예요)?|알려줘|계산해줘|보여줘)?)"
)
_BOTH = re.compile(r"(?:증감(?:은|이)?|(?:차액|증감액)과(?:증감률|증가율)(?:을)?(?:알려줘|계산해줘)?)")
_MULTIPLE = re.compile(r"(?:몇배(?:야|인가요|였어|였지)?|배율(?:은|이)?(?:얼마야|알려줘)?)")
_UNIT = re.compile(
    r"(?P<unit>백만원|억원|조원|천원|원|백만달러|달러|USD|천명|명|천건|건)(?:으로|로)"
)
_PARTICLE = re.compile(r"(?:은|는|이|가|의|에서|도|로)")
_CONSTRAINT_TYPES = {"unit", "value_nature", "aggregation_scope"}


@dataclass(frozen=True)
class ComparisonRecord:
    turn: int
    request_ref: str
    document_key: str
    version: str
    metric: str
    years: tuple[int, int]
    baseline_year: int | None
    baseline_source: str | None
    constraints: tuple[ComparisonConstraint, ...]
    operations: tuple[str, ...]
    confirmed: bool

    @property
    def topic(self):
        return (self.document_key, self.version, "".join(self.metric.split()).casefold())

    @property
    def identity(self):
        return (self.topic, self.years, self.baseline_year, self.baseline_source,
                tuple(sorted((c.type, c.value) for c in self.constraints)))


@dataclass(frozen=True)
class Followup:
    metric: str | None
    operations: tuple[str, ...] | None
    unit: str | None
    explicitly_previous: bool
    unsupported: bool = False
    result_request: bool = False


def _text(value, maximum):
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or any(ord(char) < 32 for char in value)):
        raise ValueError("비교 이력의 문자열 형식을 확인하세요.")
    return value.strip()


def _record(item, turn):
    if not isinstance(item, dict):
        raise ValueError("비교 이력은 객체 목록이어야 합니다.")
    index = item.get("turn")
    ref = item.get("request_ref")
    years = item.get("years")
    baseline = item.get("baseline_year")
    source = item.get("baseline_source")
    constraints = item.get("constraints")
    operations = item.get("operations")
    confirmed = item.get("confirmed")
    if (type(index) is not int or not 0 < index < turn or not isinstance(ref, str) or not _REF.fullmatch(ref)
            or not isinstance(years, list) or len(years) != 2
            or any(type(year) is not int or not 1900 <= year <= 2099 for year in years) or years[0] == years[1]
            or (baseline is not None and (type(baseline) is not int or baseline not in years))
            or source not in (None, "explicit", "default_earlier_period") or ((source is None) != (baseline is None))
            or not isinstance(constraints, list) or len(constraints) > 3
            or not isinstance(operations, list) or len(operations) > 2
            or any(op not in ("difference", "percent_change") for op in operations)
            or len(set(operations)) != len(operations) or bool(operations) != (baseline is not None)
            or (source == "default_earlier_period" and (operations != ["difference"] or baseline != min(years)))
            or type(confirmed) is not bool):
        raise ValueError("비교 이력의 연도, 연산, 기준 또는 턴 정보를 확인하세요.")
    parsed = {}
    for item_constraint in constraints:
        if not isinstance(item_constraint, dict):
            raise ValueError("비교 이력의 제약 조건을 확인하세요.")
        kind = item_constraint.get("type")
        if not isinstance(kind, str) or kind not in _CONSTRAINT_TYPES or kind in parsed:
            raise ValueError("비교 이력의 제약 조건을 확인하세요.")
        parsed[kind] = ComparisonConstraint(kind, _text(item_constraint.get("value"), 1000))
    return ComparisonRecord(index, ref, _text(item.get("document_key"), 40), _text(item.get("version"), 128),
        _text(item.get("metric"), 1000), (years[0], years[1]), baseline, source, tuple(parsed.values()),
        tuple(operations), confirmed)


def load_history(context):
    if not isinstance(context, dict):
        raise ValueError("비교 이력 요청의 형식을 확인하세요.")
    turn, records, choice = context.get("turn"), context.get("records"), context.get("choice")
    baseline = context.get("baseline_year")
    if (type(turn) is not int or not 1 <= turn <= 1_000_000 or not isinstance(records, list)
            or len(records) > MAX_HISTORY or
            (choice is not None and (not isinstance(choice, str) or not _REF.fullmatch(choice)))
            or (baseline is not None and (choice is None or type(baseline) is not int
                                           or not 1900 <= baseline <= 2099))):
        raise ValueError("비교 이력 요청의 형식을 확인하세요.")
    parsed = [_record(item, turn) for item in records]
    if len({item.request_ref for item in parsed}) != len(parsed) or len({item.turn for item in parsed}) != len(parsed):
        raise ValueError("비교 이력에는 같은 요청이나 턴을 한 번만 넣어 주세요.")
    return turn, parsed, choice, baseline


def followup_request(query, history, *, turn=None):
    """Only add context to a recognized elliptical comparison request."""
    query = query.strip().rstrip(" ?？.!。")
    compact_result = _RESULT_FILLER.sub("", "".join(query.split()), count=1)
    result_stem = _RESULT_TIME.sub("", compact_result, count=1)
    if _RESULT_REQUEST.fullmatch(result_stem) and (
            "비교" in result_stem or (turn is not None and any(record.turn == turn - 1 for record in history))):
        earlier = bool(re.match(r"^(?:아까|앞서|이전)", compact_result))
        return Followup(None, None, None, not earlier, result_request=True)
    immediate = bool(re.match(r"^(?:방금|직전에?)(?=\s|[,，])", query))
    stem = _INTENT_PREFIX.sub("", query, count=1)
    # Strip one of the known metrics only when the rest is a comparison request.
    for metric in sorted({r.metric for r in history}, key=lambda m: (-len(m), m)):
        match = re.match(r"\s*".join(map(re.escape, metric.split())), stem, re.IGNORECASE)
        if match:
            remainder = _PARTICLE.sub("", stem[match.end():].lstrip(), count=1).lstrip()
            remainder = re.sub(r"^비교(?:는|의|에서)?\s*", "", remainder, count=1)
            parsed = _parse_operation(remainder, metric, immediate)
            if parsed:
                return parsed
    compact = "".join(stem.split())
    compact = _COMPARISON_REFERENCE.sub("", compact, count=1)
    return _parse_operation(compact, None, immediate)


def _parse_operation(stem, metric, immediate):
    unit = _UNIT.search(stem)
    if unit:
        stem = stem[:unit.start()] + stem[unit.end():]
    text = "".join(stem.split())
    if _RATE.fullmatch(text):
        operations = ("percent_change",)
    elif _AMOUNT.fullmatch(text):
        operations = ("difference",)
    elif _BOTH.fullmatch(text):
        operations = ("difference", "percent_change")
    elif _MULTIPLE.fullmatch(text):
        return Followup(metric, None, None, immediate, unsupported=True)
    elif not text and metric:
        operations = None
    else:
        return None
    return Followup(metric, operations, unit["unit"] if unit else None, immediate)


def rank_candidates(history, turn, scope, metric=None):
    """Return distinct compatible records with both ordering signals for evaluation."""
    latest, scores = {}, {}
    metric_key = "".join(metric.split()).casefold() if metric else None
    for record in sorted(history, key=lambda item: item.turn):
        if scope.get(record.document_key) != record.version or (metric_key and record.topic[2] != metric_key):
            continue
        latest[record.identity] = record
        if record.confirmed:
            scores[record.identity] = scores.get(record.identity, 0.0) + (1 - DECAY) * DECAY ** (turn - 1 - record.turn)
    recent = sorted(latest.values(), key=lambda item: -item.turn)
    recent_ranks = {item.request_ref: rank for rank, item in enumerate(recent, 1)}
    return [(item, round(scores.get(item.identity, 0.0), 6), recent_ranks[item.request_ref])
            for item in sorted(recent, key=lambda item: (-scores.get(item.identity, 0.0), -item.turn))]


def prepare_spec(record, followup, request_ref, query, document_id, baseline_year=None):
    years = record.years
    targets = [ComparisonTarget(f"target_{index:03}", ComparisonPeriod(f"{year}년", year),
                                document_id, record.version) for index, year in enumerate(years, 1)]
    operations = list(record.operations if followup.operations is None else followup.operations)
    explicit_baseline = baseline_year is not None
    year = baseline_year if explicit_baseline else record.baseline_year
    source = "explicit" if explicit_baseline else record.baseline_source
    if year is None and operations == ["difference"]:
        # N-07 rule: a plain difference uses the earlier period and shows "later − earlier".
        # A rate still needs an explicit baseline because its value depends on it.
        year, source = min(years), "default_earlier_period"
    if operations and (year not in years or (source != "explicit" and "percent_change" in operations)):
        return None
    baseline = next((t.target_id for t in targets if t.period.value == year), None) if operations else None
    constraints = {item.type: item for item in record.constraints}
    if followup.unit:
        constraints["unit"] = ComparisonConstraint("unit", followup.unit)
    spec = ComparisonSpec(request_ref, query, record.metric, targets, operations, baseline,
                          source if baseline else None, list(constraints.values()))
    validate_spec(spec, request_ref)
    return spec


def describe_spec(spec):
    if spec.baseline_target_id:
        first, second = sorted(spec.targets, key=lambda target: target.target_id != spec.baseline_target_id)
        period = f"{first.period.label} 대비 {second.period.label}"
    else:
        period = "과 ".join(target.period.label for target in spec.targets)
    names = {"difference": "증감액", "percent_change": "증감률"}
    operation = " 및 ".join(names[op] for op in spec.operations) if spec.operations else "금액 비교"
    conditions = ", ".join(item.value for item in spec.constraints)
    return f"{period} {spec.metric} {operation}" + (f" ({conditions})" if conditions else "")


def comparison_memory(spec, document_key, turn, *, confirmed):
    baseline = next((t.period.value for t in spec.targets if t.target_id == spec.baseline_target_id), None)
    return dict(turn=turn, request_ref=spec.request_ref, document_key=document_key,
                version=spec.targets[0].document_version, metric=spec.metric,
                years=[t.period.value for t in spec.targets], baseline_year=baseline,
                baseline_source=spec.baseline_source,
                constraints=[dict(type=c.type, value=c.value) for c in spec.constraints],
                operations=spec.operations, confirmed=confirmed)
