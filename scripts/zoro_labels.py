"""Reference labels for the Zoro-1 decision pilot: build the label sheet, run the model on it, score both.

    python scripts/zoro_labels.py sheet --out docs/zoro-labels
    python scripts/zoro_labels.py measure --out docs/zoro-labels          # needs REPORTANCHOR_ZORO_* and a server
    python scripts/zoro_labels.py rules --out docs/zoro-labels            # the production rule instead of the model
    python scripts/zoro_labels.py score --out docs/zoro-labels --labels labels_a.csv labels_b.csv \\
        [--consensus labels_consensus.csv]
    # one labeler's repeated runs count as one steadier label: --labels a_run1.csv+a_run2.restored.csv b.csv

`sheet` writes cases.json (answer key: which letter is which candidate), sheet.csv (what labelers fill in) and
GUIDE.md. Candidates are shown as letters in a per-case shuffled order and the model's choice is never shown,
so neither the order nor the model can steer a label. Each labeler fills a copy of sheet.csv on their own.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "prototype" / "backend"), str(ROOT / "scripts")]

from rag.llm.zoro import ZoroClient, ZoroError  # noqa: E402
from reportanchor import decision_support as ds  # noqa: E402
import zoro_decide as zd  # noqa: E402

UNIT = "백만원"
YEARS = (2024, 2025)
# KISTEP 2025 사업계획서의 항목. 사유는 find_stated_reason이 실제 블록에서 찾은 것만 넣는다(인건비·시설비는 같은 줄
# 사유가 없어 시스템이 '미확인'으로 다룬다). 경상운영비는 사유가 없다고 가정한 변형도 둬서 사유의 효과를 본다.
REASON = ds.StatedReason("신규인력(5명) 복리후생비 및 공공요금 등 증액", 109, "doc_0530d100e08517b6:p0109:b0019", 23, 49)
METRICS = (
    {"key": "opex", "metric": "경상운영비", "earlier": 4532, "later": 4566, "pages": "p.109, p.112", "reason": REASON},
    {"key": "opex_noreason", "metric": "경상운영비", "earlier": 4532, "later": 4566, "pages": "p.109, p.112",
     "reason": None, "note": "변형: 문서 사유를 시스템이 찾지 못했다고 가정"},
    {"key": "personnel", "metric": "인건비", "earlier": 29486, "later": 30572, "pages": "p.105, p.111", "reason": None},
    {"key": "facility", "metric": "시설비", "earlier": 1914, "later": 1765, "pages": "p.110, p.113", "reason": None},
)
# (이름, 연산자, 기준값 = f(기준 연도 E, 비교 연도 L, 변동폭 c)). 한 항목에서 상황별로 기준값을 만든다.
BOUNDS = (
    ("upper_deep_cut", "<=", lambda e, l, c: min(e, l) - 3 * c),
    ("upper_shallow_cut", "<=", lambda e, l, c: min(e, l) - c / 4),
    ("upper_one_near_low", "<=", lambda e, l, c: min(e, l) + c / 10),
    ("upper_one_near_high", "<=", lambda e, l, c: max(e, l) - c / 10),
    ("upper_edge_strict", "<", lambda e, l, c: max(e, l)),
    ("upper_tight_small", "<=", lambda e, l, c: max(e, l) + c / 4),
    ("upper_tight_large", "<=", lambda e, l, c: max(e, l) + c * Decimal("0.9")),
    ("upper_ample", "<=", lambda e, l, c: max(e, l) + 2 * c),
    ("lower_one", ">=", lambda e, l, c: min(e, l) + c / 2),
    ("lower_raise", ">=", lambda e, l, c: max(e, l) + c),
    ("lower_tight", ">=", lambda e, l, c: min(e, l) - c / 2),
    ("lower_ample", ">=", lambda e, l, c: min(e, l) - 2 * c),
)
# 검증 세트(held-out). 규칙(rule_choice, master 0025f80)을 정한 뒤에 고른 항목과 기준값이다. 개발 세트에 없던 항목만 쓰고,
# 규칙의 '변동폭의 절반' 기준 양옆(0.30·0.45·0.55·0.70배)을 찌르는 기준값을 넣는다. 비율로 판단하는 규칙이라
# 문서만 바꾸고 개발 세트와 같은 위치(1/4, 1/10)에 기준값을 두면 같은 결과가 나올 뿐 검증이 되지 않는다.
def _reason(text: str, page: int) -> ds.StatedReason:
    return ds.StatedReason(text, page, f"heldout:p{page:04d}", 0, len(text))


KISTEP = "KISTEP 2025 사업계획 및 예산(안)"
MSIT = "과기정통부 2025 주요업무 추진계획"
HELDOUT_METRICS = (
    {"key": "direct", "metric": "연구직접비", "earlier": 32750, "later": 35997, "pages": f"{KISTEP} p.111, p.112",
     "reason": _reason("IRIS 고도화 등 정부수탁사업 증액", 112)},
    {"key": "direct_noreason", "metric": "연구직접비", "earlier": 32750, "later": 35997,
     "pages": f"{KISTEP} p.111, p.112", "reason": None, "note": "변형: 문서 사유를 시스템이 찾지 못했다고 가정"},
    {"key": "contract_personnel", "metric": "수탁사업 재원 인건비", "earlier": 9067, "later": 9680,
     "pages": f"{KISTEP} p.105", "reason": _reason("수탁사업 인건비 흡수율 증액(+613)", 105)},
    {"key": "fixedterm_personnel", "metric": "무기계약직 인건비", "earlier": 4174, "later": 4380,
     "pages": f"{KISTEP} p.105", "reason": _reason("신규인력(2명) 인건비 및 처우개선분 증액(+206)", 105)},
    {"key": "grant_opex", "metric": "출연금 재원 경상운영비", "earlier": 2607, "later": 2638,
     "pages": f"{KISTEP} p.109", "reason": _reason("공공요금 인상 등 경상경비 31백만원 증액", 109)},
    {"key": "grant_direct", "metric": "정부출연금 재원 연구직접비", "earlier": 8544, "later": 8473,
     "pages": f"{KISTEP} p.112", "reason": _reason("전년대비 감액 조정", 112)},
    {"key": "substitute_staff", "metric": "대체인력 지원 예산", "earlier": 55, "later": 83, "unit": "억원",
     "pages": f"{MSIT} p.16", "reason": _reason("경력단절 방지를 위해 대체인력 지원 대폭 확대", 16)},
)
R = Decimal
HELDOUT_BOUNDS = (
    ("upper_mid_r30", "<=", lambda e, l, c: max(e, l) - R("0.30") * c),
    ("upper_mid_r45", "<=", lambda e, l, c: max(e, l) - R("0.45") * c),
    ("upper_mid_r55", "<=", lambda e, l, c: max(e, l) - R("0.55") * c),
    ("upper_mid_r70", "<=", lambda e, l, c: max(e, l) - R("0.70") * c),
    ("upper_cut_r30", "<=", lambda e, l, c: min(e, l) - R("0.30") * c),
    ("upper_cut_r55", "<=", lambda e, l, c: min(e, l) - R("0.55") * c),
    ("upper_cut_r150", "<=", lambda e, l, c: min(e, l) - R("1.50") * c),
    ("upper_tight", "<=", lambda e, l, c: max(e, l) + R("0.30") * c),
    ("upper_ample", "<=", lambda e, l, c: max(e, l) + 3 * c),
    ("lower_raise", ">=", lambda e, l, c: max(e, l) + R("0.50") * c),
    ("lower_mid", ">=", lambda e, l, c: min(e, l) + R("0.50") * c),
)
SETS = {"dev": (lambda: METRICS, lambda: BOUNDS), "heldout": (lambda: HELDOUT_METRICS, lambda: HELDOUT_BOUNDS)}
LETTERS = "ABC"
OPERATOR_WORD = {"<=": "이하", "<": "미만", ">=": "이상", ">": "초과"}
FOCUS_TEXT = {
    "maintain": "최근 예산 수준 유지안만 조건 충족", "freeze": "기준 연도 예산 수준 동결안만 조건 충족",
    "both_ample": "두 안 모두 충족(여유 넉넉)", "both_tight": "두 안 모두 충족(여유 빠듯)",
    "cut": "두 안 모두 상한 초과(추가 절감 필요)", "raise": "두 안 모두 하한 미달(증액 필요)",
}
LABEL_COLUMNS = ("허용(A,B,C 중 복수)", "최선(1개)", "확신도(높음/보통/낮음)", "이유(한 줄)", "규칙 동의(예/아니오)",
                 "원문 메모")
CONFIDENCE = {"높음", "보통", "낮음"}
PASS_RATE = 0.8  # 모델 1순위가 합의 허용 범위에 드는 비율의 합격선(고정)
WIDE_SHARE = 0.5  # 한 라벨러가 이 비율을 넘는 사례에서 모든 후보를 허용하면 변별력 경고
# 참고 기준선: 문서 사유가 있으면 필수 지출부터, 없으면 사유부터 묻는 단순 규칙
RULE_ORDER = {True: ("essential_floor", "reducible_items", "increase_reason", "increase_basis"),
              False: ("increase_reason", "essential_floor", "reducible_items", "increase_basis")}


def request_for(case: dict) -> ds.BudgetRequest:
    return ds.BudgetRequest(case["metric"], YEARS, Decimal(case["bound"]), case.get("unit", UNIT), case["operator"])


def reason_for(case: dict) -> ds.StatedReason | None:
    return ds.StatedReason(**case["reason"]) if case.get("reason") else None


def options_for(case: dict) -> ds.Options:
    return ds.candidates({YEARS[0]: Decimal(case["earlier"]), YEARS[1]: Decimal(case["later"])},
                         request_for(case), reason_for(case))


def build_cases(seed: int, case_set: str = "dev") -> list[dict]:
    metrics, bounds = (make() for make in SETS[case_set])
    rng = random.Random(seed)
    cases, seen = [], set()
    for metric in metrics:
        e, l = Decimal(metric["earlier"]), Decimal(metric["later"])
        c = abs(l - e)
        for name, operator, bound_of in bounds:
            bound = Decimal(bound_of(e, l, c)).quantize(Decimal("1"), ROUND_HALF_UP)
            key = (metric["key"], operator, bound)
            if bound <= 0 or key in seen:
                continue
            seen.add(key)
            reason = metric["reason"]
            case = {"case_id": f"{metric['key']}-{name}", "metric": metric["metric"], "earlier": str(e),
                    "later": str(l), "bound": str(bound), "operator": operator, "pages": metric["pages"],
                    "note": metric.get("note", ""), "reason": reason.__dict__ if reason else None}
            if "unit" in metric:
                case["unit"] = metric["unit"]
            options = options_for(case)
            infos = list(options.allowed)
            rng.shuffle(infos)
            case.update(kind="model" if len(infos) > 1 else "rule", focus=options.focus,
                        letters=dict(zip(LETTERS, infos)))
            cases.append(case)
    return cases


def ask_text(case: dict, info: str | None) -> str:
    return ds.candidate_text(info, options_for(case), request_for(case))


def sheet_rows(cases: list[dict]) -> list[dict]:
    rows = []
    for case in cases:
        options = options_for(case)
        scenario = {s["id"]: s for s in options.scenarios}
        def verdict(sid):
            s = scenario[sid]
            delta = Decimal(s["difference_from_bound"])
            side = f"기준값보다 {ds._display(abs(delta))} {'높음' if delta > 0 else '낮음'}" if delta else "기준값과 같음"
            return f"{'충족' if s['eligible'] else '미충족'} ({ds._display(Decimal(s['budget_assumption']))}, {side})"
        change = Decimal(case["later"]) - Decimal(case["earlier"])
        row = {
            "case_id": case["case_id"], "종류": "모델 선택" if case["kind"] == "model" else "코드 규칙",
            "항목": case["metric"], "2024년": ds._display(Decimal(case["earlier"])),
            "2025년": ds._display(Decimal(case["later"])),
            "변동": ("+" if change > 0 else "△") + ds._display(abs(change)),
            "차년도 조건": f"{ds._display(Decimal(case['bound']))}{case.get('unit', UNIT)} {OPERATOR_WORD[case['operator']]}",
            "유지안(2025년 수준)": verdict("maintain"), "동결안(2024년 수준)": verdict("freeze"),
            "상황": FOCUS_TEXT[case["focus"]],
            "시스템이 확인한 문서 사유": case["reason"]["text"] if case["reason"] else "미확인",
            "원문 쪽": case["pages"], "비고": case["note"],
        }
        for letter in LETTERS:
            info = case["letters"].get(letter)
            row[f"후보 {letter}"] = ask_text(case, info) if info else ""
        if case["kind"] == "rule":  # 규칙 사례는 사용자에게 보일 안내 전체를 보여 주고 동의 여부만 받는다
            row["후보 A"] = ds.next_step(case["letters"].get("A"), options, request_for(case))
        row.update({column: "" for column in LABEL_COLUMNS})
        rows.append(row)
    return rows


GUIDE = """# Zoro-1 의사결정 정답 라벨링 안내

이 시트는 사업계획 의사결정 파일럿이 **다음에 확인할 정보**를 맞게 고르는지 평가하기 위한 정답을 만든다.
두 사람이 **서로 상의하지 않고 각자** 라벨링한 뒤, 다른 사례만 함께 보고 합의한다.

## 진행

1. `sheet.csv`를 각자 복사한다(`labels_<이름>.csv`). 엑셀·구글 시트에서 열어도 된다(UTF-8).
2. 사례별로 오른쪽 라벨 열만 채운다. 다른 사람의 라벨과 모델 결과는 보지 않는다.
3. 다 채우면 `python scripts/zoro_labels.py score --out docs/zoro-labels --labels labels_a.csv labels_b.csv`로 일치도와 불일치 사례를 본다.
   같은 라벨러(LLM 등)를 순서를 섞어 두 번 돌렸다면 `labels_a_run1.csv+labels_a_run2.restored.csv`처럼 `+`로 묶는다. 허용은 두 회차의 교집합, 최선은 두 회차가 같을 때만 인정한다.
4. 불일치 사례를 함께 보고 `labels_consensus.csv`에 합의 결과를 적는다(같은 열). 합의가 안 되면 `최선`에 `애매`라고 적는다. 애매한 사례는 합격 판정에서 빠진다.

## 판단 기준

- 화면에 보이는 사실(두 연도 금액, 조건, 두 안의 충족 여부, 시스템이 확인한 문서 사유)만 아는 검토자라고 생각한다. 원문을 더 보면 알 수 있는 것은 `원문 메모`에 적되 라벨에는 반영하지 않는다.
- 질문은 하나다: **이 결정을 위해 담당 부서에 가장 먼저 요청할 정보는 무엇인가?**

## 열 설명

| 열 | 쓰는 법 |
|---|---|
| 허용 | 먼저 요청해도 합리적인 후보를 모두. 예: `A,C` |
| 최선 | 가장 먼저 요청할 후보 하나. 예: `A` (합의 시트에서만 `애매` 가능) |
| 확신도 | `높음` / `보통` / `낮음` |
| 이유 | 한 줄 |
| 규칙 동의 | `코드 규칙` 사례만. 후보 A 안내에 동의하면 `예`, 아니면 `아니오`(이유에 대안) |
| 원문 메모 | 선택. 원문에 이미 답이 있거나 다른 정보가 더 중요하면 적는다 |

후보 순서는 사례마다 섞여 있다. 순서에는 의미가 없다.

## 합격 기준 (초안, 팀 확정 전)

- 제약 위반·승인 전 근거 사용·잘못된 인용 0건
- 모델 1순위가 합의 허용 범위에 드는 비율 ≥ 80%
- 무작위로 골라도 80% 이상 맞는 허용 범위(대부분의 사례에서 모든 후보를 허용)라면 통과·미달 대신 판정 불가로 본다
- 최선 일치(라벨러가 같은 1순위를 고른 사례에서 모델 1순위가 같은 비율)는 무작위·단순 규칙과 함께 따로 보고한다. LLM 라벨은 허용 범위가 흔들려도 1순위는 안정적이기 때문이다
- 상호 적중률, 단순 규칙 적중률, 판단 약함과 사람 확신도 `낮음`의 겹침, 확률 구간별 적중률은 기록만 한다
"""


def write_sheet(out: Path, seed: int, case_set: str = "dev") -> None:
    out.mkdir(parents=True, exist_ok=True)
    cases = build_cases(seed, case_set)
    meta = {"seed": seed, "unit": UNIT, "years": YEARS} | ({} if case_set == "dev" else {"set": case_set})
    (out / "cases.json").write_text(json.dumps(meta | {"cases": cases},
                                               ensure_ascii=False, indent=2), encoding="utf-8")
    rows = sheet_rows(cases)
    with (out / "sheet.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "GUIDE.md").write_text(GUIDE, encoding="utf-8")
    kinds = Counter(case["kind"] for case in cases)
    print(json.dumps({"cases": len(cases), "model": kinds["model"], "rule": kinds["rule"], "out": str(out)},
                     ensure_ascii=False))


def measure(out: Path) -> None:
    client = ZoroClient.from_env()
    if client is None:
        raise SystemExit("Set REPORTANCHOR_ZORO_URL, REPORTANCHOR_ZORO_MODEL and REPORTANCHOR_ZORO_REVISION")
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))["cases"]
    results = {}
    for case in cases:
        if case["kind"] != "model":
            continue
        options = options_for(case)
        # 시트와 같은 후보 순서로 보낸다(모델 입력 순서도 사례마다 섞인다).
        ordered = {info: options.allowed[info] for info in case["letters"].values()}
        try:
            decision = zd.decide(client, zd.model_state(request_for(case), options), ordered)
            results[case["case_id"]] = {"action": decision.action, "probabilities": decision.probabilities,
                                        "low_confidence": decision.low_confidence,
                                        "violation": decision.action not in ordered}
        except ZoroError as exc:
            results[case["case_id"]] = {"error": str(exc)}
    (out / "model_choices.json").write_text(json.dumps(
        {"measured_at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "model": client.model, "revision": client.revision,
         "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"measured": len(results), "errors": sum("error" in r for r in results.values())}))


def rules(out: Path) -> None:
    """Write model_choices.json from the production rule (ds.rule_choice), so `score` grades the rule like a model."""
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))["cases"]
    results = {}
    for case in cases:
        if case["kind"] != "model":
            continue
        options = options_for(case)
        action = ds.rule_choice(options)
        results[case["case_id"]] = {"action": action, "probabilities": {action: 1.0}, "low_confidence": False,
                                    "violation": action not in options.allowed}
    (out / "model_choices.json").write_text(json.dumps(
        {"measured_at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "model": "rule", "revision": "ds.rule_choice",
         "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"measured": len(results), "by": "rule"}))


def read_labels(path: Path, cases: dict[str, dict]) -> dict[str, dict]:
    labels, problems = {}, []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            case = cases.get(row.get("case_id", ""))
            if case is None:
                continue
            letters = case["letters"]
            allowed = {x.strip().upper() for x in row[LABEL_COLUMNS[0]].replace("，", ",").split(",") if x.strip()}
            best = row[LABEL_COLUMNS[1]].strip().upper()
            confidence = row[LABEL_COLUMNS[2]].strip()
            if case["kind"] == "model":
                if best != "애매" and (best not in letters or not allowed <= set(letters) or best not in allowed):
                    problems.append(f"{path.name} {case['case_id']}: 허용·최선을 후보 글자로 적고 최선을 허용에 포함해 주세요")
                    continue
                if confidence and confidence not in CONFIDENCE:
                    problems.append(f"{path.name} {case['case_id']}: 확신도는 높음/보통/낮음")
                labels[case["case_id"]] = {"allowed": {letters[x] for x in allowed},
                                           "best": None if best == "애매" else letters[best],
                                           "confidence": confidence, "reason": row[LABEL_COLUMNS[3]].strip()}
            else:
                agree = row[LABEL_COLUMNS[4]].strip()
                if agree:
                    labels[case["case_id"]] = {"rule_agree": agree == "예", "reason": row[LABEL_COLUMNS[3]].strip()}
    if problems:
        raise SystemExit("\n".join(problems))
    return labels


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    observed = sum(a == b for a, b in pairs) / len(pairs)
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[k] * right[k] for k in left) / len(pairs) ** 2
    return 1.0 if expected == 1 else round((observed - expected) / (1 - expected), 3)


def combine_runs(runs: list[dict[str, dict]]) -> tuple[dict[str, dict], dict[str, int]]:
    """One labeler's repeated runs (e.g. an LLM's run 1 and restored run 2) as a single, steadier label.

    A candidate counts as allowed only if every run allowed it, and the best counts only if every run chose it.
    Run-to-run changes are returned so the report can show how stable the labeler was.
    """
    if len(runs) == 1:
        return runs[0], {}
    combined, stats = {}, Counter(model=0, best_same=0, allowed_same=0, rule=0, rule_same=0)
    for cid in set.intersection(*(set(run) for run in runs)):
        labels = [run[cid] for run in runs]
        if "rule_agree" in labels[0]:
            votes = {label["rule_agree"] for label in labels}
            stats["rule"] += 1
            stats["rule_same"] += len(votes) == 1
            if len(votes) == 1:
                combined[cid] = labels[0]
            continue
        bests = {label["best"] for label in labels}
        allowed = set.intersection(*(label["allowed"] for label in labels))
        stats["model"] += 1
        stats["best_same"] += len(bests) == 1
        stats["allowed_same"] += all(label["allowed"] == labels[0]["allowed"] for label in labels)
        combined[cid] = {**labels[0], "allowed": allowed, "best": labels[0]["best"] if len(bests) == 1 else None}
    return combined, dict(stats)


def load_labeler(spec: str, cases: dict[str, dict]) -> tuple[str, dict[str, dict], dict[str, int]]:
    """`a.csv` for one run, or `a_run1.csv+a_run2.restored.csv` for runs of the same labeler."""
    paths = [Path(part) for part in spec.split("+")]
    labels, stats = combine_runs([read_labels(path, cases) for path in paths])
    return "+".join(path.name for path in paths), labels, stats


def chance_rate(cases: dict[str, dict], usable: dict[str, dict], scored: list[str]) -> float | None:
    """Expected hit rate of picking one offered candidate uniformly at random, over the scored cases."""
    if not scored:
        return None
    return sum(len(usable[cid]["allowed"]) / len(cases[cid]["letters"]) for cid in scored) / len(scored)


def rule_pick(case: dict) -> str:
    offered = set(case["letters"].values())
    return next(info for info in RULE_ORDER[bool(case.get("reason"))] if info in offered)


def verdict(hits: int, scored: int, chance: float | None, violations: int) -> str:
    """Pass needs no violations and a fixed 80% hit rate, and only counts when the labels can tell choices apart.

    The bar used to be max(80%, the labelers' mutual hit rate). A labeler who allows every candidate makes the
    mutual rate 100% and the bar unreachable, while the same wide labels let any pick hit. So the bar is now fixed,
    and when random picks would already reach it the run is reported as undecidable instead of pass or fail.
    """
    if not scored:
        return "-"
    if violations:
        return "**미달** (제약 위반)"
    if chance is not None and chance >= PASS_RATE:
        return f"**판정 불가** (허용 범위가 넓어 무작위로 골라도 {chance:.0%} 적중)"
    return "**통과**" if hits / scored >= PASS_RATE else "**미달**"


def score(out: Path, label_specs: list, consensus_path: Path | None) -> None:
    cases = {case["case_id"]: case for case in json.loads((out / "cases.json").read_text(encoding="utf-8"))["cases"]}
    (name_a, a, runs_a), (name_b, b, runs_b) = (load_labeler(str(spec), cases) for spec in label_specs)
    names = (name_a, name_b)
    model_ids = [cid for cid, case in cases.items() if case["kind"] == "model"]
    both = [cid for cid in model_ids if cid in a and cid in b and a[cid]["best"] and b[cid]["best"]]
    mutual = [cid for cid in both if a[cid]["best"] in b[cid]["allowed"] and b[cid]["best"] in a[cid]["allowed"]]
    disagreements = [cid for cid in both if a[cid]["best"] != b[cid]["best"]]
    consensus = read_labels(consensus_path, cases) if consensus_path else {}
    final = {}
    for cid in model_ids:
        if cid in consensus:
            final[cid] = consensus[cid]
        elif cid in a and cid in b:  # 합의 시트가 없으면 두 허용 범위의 교집합, 최선은 같을 때만
            allowed = a[cid]["allowed"] & b[cid]["allowed"]
            best = a[cid]["best"] if a[cid]["best"] == b[cid]["best"] else None
            final[cid] = {"allowed": allowed, "best": best}
    usable = {cid: label for cid, label in final.items() if label["allowed"]}
    choices_path = out / "model_choices.json"
    model = json.loads(choices_path.read_text(encoding="utf-8"))["results"] if choices_path.exists() else {}
    scored = [cid for cid in usable if "action" in model.get(cid, {})]
    hit = [cid for cid in scored if model[cid]["action"] in usable[cid]["allowed"]]
    best_scored = [cid for cid in scored if usable[cid]["best"]]
    best_hit = [cid for cid in best_scored if model[cid]["action"] == usable[cid]["best"]]
    best_chance = (sum(1 / len(cases[cid]["letters"]) for cid in best_scored) / len(best_scored)) if best_scored else None
    best_rule = [cid for cid in best_scored if rule_pick(cases[cid]) == usable[cid]["best"]]
    chance = chance_rate(cases, usable, scored)
    rule_hit = [cid for cid in scored if rule_pick(cases[cid]) in usable[cid]["allowed"]]
    wide = {name: sum(len(labels[cid]["allowed"]) == len(cases[cid]["letters"]) for cid in model_ids if cid in labels)
            for name, labels in zip(names, (a, b))}
    bins = {"< 0.5": [], "0.5–0.7": [], "≥ 0.7": []}
    for cid in scored:
        top = max(model[cid]["probabilities"].values())
        bins["< 0.5" if top < 0.5 else "0.5–0.7" if top < 0.7 else "≥ 0.7"].append(cid in hit)
    low_model = [cid for cid in scored if model[cid]["low_confidence"]]
    low_human = [cid for cid in low_model if "낮음" in (a.get(cid, {}).get("confidence"), b.get(cid, {}).get("confidence"))]
    rule_ids = [cid for cid, case in cases.items() if case["kind"] == "rule"]
    rule_votes = [(cid, a.get(cid, {}).get("rule_agree"), b.get(cid, {}).get("rule_agree")) for cid in rule_ids]
    violations = sum(r.get("violation", False) for r in model.values())

    pct = lambda n, d: f"{n}/{d} ({n / d:.0%})" if d else "-"
    lines = ["# Zoro-1 의사결정 정답 라벨 채점", "",
             f"- 라벨: {', '.join(names)}" + (f" · 합의: {consensus_path.name}" if consensus_path else " · 합의 시트 없음(교집합 사용)"),
             f"- 모델 결과: {'model_choices.json' if model else '없음(measure 먼저 실행)'}", "",
             "## 사람 사이 일치", "",
             *[f"- {name} 회차 간 일치: 최선 {runs['best_same']}/{runs['model']}, 허용 {runs['allowed_same']}/{runs['model']}, "
               f"규칙 동의 {runs['rule_same']}/{runs['rule']} (회차를 합칠 때 허용은 교집합, 최선은 모든 회차가 같을 때만)"
               for name, runs in zip(names, (runs_a, runs_b)) if runs],
             f"- 최선 일치 κ = {kappa([(a[c]['best'], b[c]['best']) for c in both])} (n={len(both)})",
             f"- 허용 범위 상호 적중(기록용): {pct(len(mutual), len(both))}",
             "- 모든 후보를 허용한 사례: " + ", ".join(f"{name} {n}/{len(model_ids)}" for name, n in wide.items()),
             *[f"- ⚠ {name}의 허용 범위가 넓어요. 상호 적중률이 일치도를 부풀려요." for name, n in wide.items()
               if n > WIDE_SHARE * len(model_ids)],
             f"- 최선이 다른 사례 {len(disagreements)}건: {', '.join(disagreements) or '없음'}", "",
             "## 모델 채점", "",
             f"- 제약 위반: {violations}건 (기준 0)",
             f"- 1순위가 허용 범위 안: {pct(len(hit), len(scored))} · 합격선 {PASS_RATE:.0%} → "
             + verdict(len(hit), len(scored), chance, violations),
             f"- 무작위로 골랐을 때 기대 적중: {f'{chance:.0%}' if chance is not None else '-'}"
             + (f" (모델 {len(hit) / len(scored) - chance:+.0%}p)" if scored else ""),
             f"- 참고: 단순 규칙(사유 있으면 필수 지출, 없으면 사유부터) 적중 {pct(len(rule_hit), len(scored))}",
             "",
             "### 최선 일치 (라벨러들이 같은 1순위를 고른 사례만)",
             "",
             "LLM 라벨러는 허용 범위가 회차·지시문에 따라 크게 흔들리지만 1순위는 안정적이라 함께 본다(합격 판정에는 쓰지 않음).",
             "",
             f"- 모델 1순위 = 라벨러 최선: {pct(len(best_hit), len(best_scored))}",
             f"- 무작위로 골랐을 때 기대: {f'{best_chance:.0%}' if best_chance is not None else '-'}"
             + (f" (모델 {len(best_hit) / len(best_scored) - best_chance:+.0%}p)" if best_scored else ""),
             f"- 참고: 단순 규칙: {pct(len(best_rule), len(best_scored))}",
             f"- 최선이 갈리거나 회차마다 달라 제외: {len(scored) - len(best_scored)}건",
             "",
             f"- 애매·허용 범위 없음으로 제외: {len(final) - len(usable)}건",
             f"- 모델 판단 약함 {len(low_model)}건 중 사람 확신도 '낮음' 포함 {len(low_human)}건", "",
             "| 모델 최고 확률 | 사례 | 허용 범위 적중 |", "|---|---|---|"]
    lines += [f"| {name} | {len(v)} | {pct(sum(v), len(v))} |" for name, v in bins.items()]
    lines += ["", "## 코드 규칙 동의", "", "| 사례 | 라벨러 1 | 라벨러 2 |", "|---|---|---|"]
    mark = {True: "예", False: "아니오", None: "-"}
    lines += [f"| {cid} | {mark[x]} | {mark[y]} |" for cid, x, y in rule_votes]
    lines += ["", "## 사례별", "", "| 사례 | 상황 | 합의 허용 | 합의 최선 | 모델 | 확률 | 적중 |", "|---|---|---|---|---|---|---|"]
    for cid in model_ids:
        label, choice = final.get(cid), model.get(cid, {})
        probs = ", ".join(f"{k} {v:.2f}" for k, v in (choice.get("probabilities") or {}).items())
        lines.append(f"| {cid} | {cases[cid]['focus']} | {', '.join(sorted(label['allowed'])) if label else '-'} | "
                     f"{(label or {}).get('best') or '애매/불일치'} | {choice.get('action', '-')} | {probs or '-'} | "
                     f"{'예' if cid in hit else '아니오' if cid in scored else '-'} |")
    (out / "score.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'score.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("sheet", "measure", "rules", "score"):
        command = sub.add_parser(name)
        command.add_argument("--out", required=True, type=Path)
        if name == "sheet":
            command.add_argument("--seed", type=int, default=20261209)
            command.add_argument("--set", dest="case_set", choices=sorted(SETS), default="dev",
                                 help="dev: cases the rule was tuned on; heldout: new items and bounds for validation")
        if name == "score":
            command.add_argument("--labels", required=True, nargs=2,
                                 help="labeler files; join one labeler's runs with + (a_run1.csv+a_run2.restored.csv)")
            command.add_argument("--consensus", type=Path)
    args = parser.parse_args()
    if args.command == "sheet":
        write_sheet(args.out, args.seed, args.case_set)
    elif args.command == "measure":
        measure(args.out)
    elif args.command == "rules":
        rules(args.out)
    else:
        score(args.out, args.labels, args.consensus)


if __name__ == "__main__":
    main()
