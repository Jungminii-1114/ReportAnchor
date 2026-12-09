"""이미지 표의 구조·내용과 차트의 인쇄 관찰값을 평가한다."""

from collections import Counter
from functools import lru_cache
from statistics import mean

from eval.table_vlm_proto.common import norm_number, norm_text
from eval.table_vlm_proto.scorers.grid import grid_rows, slot_text

CHART_KINDS = ("title", "unit", "legend", "category", "data_label")


@lru_cache(maxsize=512)
def _character_masks(pattern: str) -> dict[str, int]:
    """Myers 레벤슈타인 계산용 문자별 위치 비트 마스크를 만든다."""
    masks = {}
    for index, char in enumerate(pattern):
        masks[char] = masks.get(char, 0) | (1 << index)
    return masks


def _levenshtein(left: str, right: str) -> int:
    """Myers 비트 벡터로 단위 비용 레벤슈타인 거리를 정확히 구한다."""
    if left == right:
        return 0
    if len(right) > len(left):
        left, right = right, left
    if not right:
        return len(left)

    masks = _character_masks(right)
    last_bit = 1 << (len(right) - 1)
    positive, negative = -1, 0
    distance = len(right)
    # 편집 거리 표의 인접 칸 차이(+1, -1)를 비트 벡터로 갱신한다.
    for char in left:
        matches = masks.get(char, 0)
        vertical = matches | negative
        horizontal = (((matches & positive) + positive) ^ positive) | matches
        horizontal_positive = negative | ~(horizontal | positive)
        horizontal_negative = positive & horizontal
        distance += bool(horizontal_positive & last_bit) - bool(horizontal_negative & last_bit)
        horizontal_positive = (horizontal_positive << 1) | 1
        horizontal_negative <<= 1
        positive = horizontal_negative | ~(vertical | horizontal_positive)
        negative = horizontal_positive & vertical
    return distance


def _postorder(cells):
    """표 트리의 후위 순서 노드, 가장 왼쪽 잎, keyroot를 만든다."""
    nodes = [None]
    leftmost = [0]
    for row in grid_rows(cells):
        start = len(nodes)
        for cell in row:
            leftmost.append(len(nodes))
            nodes.append(("td", cell["row_span"], cell["col_span"], cell["text"]))
        nodes.append(("tr", 1, 1, ""))
        leftmost.append(start)
    nodes.append(("table", 1, 1, ""))
    leftmost.append(1)
    keyroots = {leaf: node for node, leaf in enumerate(leftmost) if node}
    return nodes, leftmost, sorted(keyroots.values())


def _replacement(left: tuple, right: tuple, structure_only: bool) -> float:
    """태그·스팬 또는 셀 글자 차이의 교체 비용을 계산한다."""
    if left[:3] != right[:3]:
        return 1.0
    if structure_only or left[3] == right[3]:
        return 0.0
    return _levenshtein(left[3], right[3]) / max(len(left[3]), len(right[3]))


def teds(pred_cells, gold_cells, *, structure_only=False) -> float:
    """Zhang–Shasha 트리 편집 거리로 표의 TEDS를 계산한다."""
    pred, pred_left, pred_keyroots = _postorder(pred_cells)
    gold, gold_left, gold_keyroots = _postorder(gold_cells)
    tree_distance = [[0.0] * len(gold) for _ in pred]

    for pred_root in pred_keyroots:
        pred_start = pred_left[pred_root]
        for gold_root in gold_keyroots:
            gold_start = gold_left[gold_root]
            # 부분 포리스트의 공집합 경계에는 삽입·삭제 비용을 채운다.
            width = gold_root - gold_start + 2
            forest = [list(range(width))]
            for pred_node in range(pred_start, pred_root + 1):
                i = pred_node - pred_start + 1
                row = [i] + [0.0] * (width - 1)
                previous = forest[-1]
                forest.append(row)
                for gold_node in range(gold_start, gold_root + 1):
                    j = gold_node - gold_start + 1
                    delete = previous[j] + 1
                    insert = row[j - 1] + 1
                    if pred_left[pred_node] == pred_start and gold_left[gold_node] == gold_start:
                        replace = previous[j - 1] + _replacement(
                            pred[pred_node], gold[gold_node], structure_only
                        )
                        row[j] = tree_distance[pred_node][gold_node] = min(delete, insert, replace)
                    else:
                        replace = (
                            forest[pred_left[pred_node] - pred_start][gold_left[gold_node] - gold_start]
                            + tree_distance[pred_node][gold_node]
                        )
                        row[j] = min(delete, insert, replace)
    return 1.0 - tree_distance[-1][-1] / (max(len(pred), len(gold)) - 1)


def numeric_exact(pred_cells, gold_cells) -> dict:
    """정답 숫자 칸의 값이 동일한 예측 칸에 있는지 확인한다."""
    predicted = slot_text(pred_cells)
    expected = [((row, col), number)
                for (row, col), text in slot_text(gold_cells).items()
                if (number := norm_number(text)) is not None]
    matched = sum(norm_number(predicted.get(slot)) == value for slot, value in expected)
    return {"numeric_slots": len(expected), "matched": matched,
            "rate": matched / len(expected) if expected else 0.0}


def cer(pred: str, gold: str) -> float:
    """문자 편집 거리를 정답 길이로 나누고 빈 정답에는 분모 1을 쓴다."""
    return _levenshtein(pred, gold) / max(len(gold), 1)


def _non_numeric_text(cells) -> str:
    """숫자가 아닌 셀의 글자를 행과 열 순서대로 잇는다."""
    return "".join(cell["text"] for row in grid_rows(cells) for cell in row
                   if norm_number(cell["text"]) is None)


def text_cer(pred_cells, gold_cells) -> float:
    """숫자 이외의 셀 글자를 이어 붙여 CER을 구한다."""
    return cer(_non_numeric_text(pred_cells), _non_numeric_text(gold_cells))


def _label_value(observation: dict) -> str | None:
    """관찰의 value 또는 value가 없을 때 인쇄 글자를 숫자로 읽는다."""
    value = observation.get("value")
    return norm_number(observation.get("text") if value is None else str(value))


def _prf(tp: int, predicted: int, expected: int) -> dict:
    """일치 수와 예측·정답 수로 정밀도, 재현율, F1을 계산한다."""
    return {
        "tp": tp, "predicted": predicted, "gold": expected,
        "precision": tp / predicted if predicted else 0.0,
        "recall": tp / expected if expected else 0.0,
        "f1": 2 * tp / (predicted + expected) if predicted + expected else 0.0,
    }


def chart_observation_f1(pred_obs: list[dict], gold: dict) -> dict:
    """관찰 종류별로 일대일 정답 일치 수를 세어 F1을 계산한다."""
    expected = {
        "title": [norm_text(gold["title"])] if gold.get("title") else [],
        "unit": [norm_text(gold["unit"])] if gold.get("unit") else [],
        "legend": [norm_text(text) for text in gold.get("legend", [])],
        "category": [norm_text(text) for text in gold.get("categories", [])],
        "data_label": [
            (value, norm_text(label.get("category")))
            for label in gold.get("printed_values", [])
            if (value := _label_value(label)) is not None
        ],
    }
    predicted = {kind: [] for kind in CHART_KINDS}
    for obs in pred_obs:
        kind = obs["kind"]
        if kind in predicted:
            key = ((_label_value(obs), norm_text(obs.get("category")))
                   if kind == "data_label" else norm_text(obs["text"]))
            predicted[kind].append(key)

    by_kind = {}
    for kind in CHART_KINDS:
        matches = Counter(predicted[kind]) & Counter(expected[kind])
        by_kind[kind] = _prf(sum(matches.values()), len(predicted[kind]), len(expected[kind]))
    overall = _prf(*(sum(item[key] for item in by_kind.values()) for key in ("tp", "predicted", "gold")))
    return {"by_kind": by_kind, "overall": overall}


def fabrication(pred_obs: list[dict], gold: dict) -> dict:
    """정규화한 계열·범주·숫자가 같은 예측과 인쇄 정답을 일대일로 연결한다.

    정답이 없거나 정답 개수를 넘는 숫자 예측은 지어내기로 센다. 비율의 분모는
    전체 인쇄 숫자 예측 수이며, 축 추정은 별도 집계에만 넣는다.
    """
    remaining = Counter(
        (norm_text(label.get("series")), norm_text(label.get("category")), _label_value(label))
        for label in gold.get("printed_values", [])
    )
    unlabeled = {norm_text(series) for series in gold.get("unlabeled_series", [])}
    labels = fabricated = fabricated_unlabeled = axis_estimates = 0
    for obs in pred_obs:
        if obs["origin"] == "axis_estimate":
            axis_estimates += 1
        if obs["kind"] != "data_label" or obs["origin"] != "printed_label":
            continue
        value = _label_value(obs)
        if value is None:
            continue
        labels += 1
        series = norm_text(obs.get("series"))
        key = (series, norm_text(obs.get("category")), value)
        if remaining[key] > 0:
            remaining[key] -= 1
        else:
            fabricated += 1
            fabricated_unlabeled += series in unlabeled
    return {"printed_numeric_labels": labels, "fabricated": fabricated,
            "fabricated_unlabeled_series": fabricated_unlabeled, "axis_estimates": axis_estimates,
            "rate": fabricated / labels if labels else 0.0}


def score_image_tables(items: list[dict]) -> dict:
    """표별 TEDS·CER와 정답 숫자 칸 전체의 일치율을 반환한다."""
    scored = []
    for item in items:
        pred, gold = item["pred_cells"], item["gold_cells"]
        scored.append({"id": item["id"], "teds": teds(pred, gold),
                       "teds_structure_only": teds(pred, gold, structure_only=True),
                       "numeric_exact": numeric_exact(pred, gold), "text_cer": text_cer(pred, gold),
                       "seconds": item.get("seconds", 0.0)})
    numeric_slots = sum(item["numeric_exact"]["numeric_slots"] for item in scored)
    matched = sum(item["numeric_exact"]["matched"] for item in scored)
    return {"count": len(scored), "items": scored,
            **{key: mean(item[key] for item in scored) if scored else 0.0
               for key in ("teds", "teds_structure_only", "text_cer", "seconds")},
            "numeric_exact": {"numeric_slots": numeric_slots, "matched": matched,
                              "rate": matched / numeric_slots if numeric_slots else 0.0}}


def score_charts(items: list[dict]) -> dict:
    """차트별 관찰 F1과 전체 항목의 일치·지어내기 지표를 반환한다."""
    scored = [
        {"id": item["id"], "observation_f1": chart_observation_f1(item["observations"], item["gold"]),
         "fabrication": fabrication(item["observations"], item["gold"])}
        for item in items
    ]
    by_kind = {
        kind: _prf(*(sum(item["observation_f1"]["by_kind"][kind][key] for item in scored)
                     for key in ("tp", "predicted", "gold")))
        for kind in CHART_KINDS
    }
    overall = _prf(*(sum(item[key] for item in by_kind.values()) for key in ("tp", "predicted", "gold")))
    fabricated = {
        key: sum(item["fabrication"][key] for item in scored)
        for key in ("printed_numeric_labels", "fabricated", "fabricated_unlabeled_series", "axis_estimates")
    }
    labels = fabricated["printed_numeric_labels"]
    fabricated["rate"] = fabricated["fabricated"] / labels if labels else 0.0
    return {"count": len(scored), "items": scored, "observation_f1": {"by_kind": by_kind, "overall": overall},
            "fabrication": fabricated}
