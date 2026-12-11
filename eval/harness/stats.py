"""통계: 질문 단위 bootstrap 신뢰구간, McNemar 정확 검정, 분위수, 다중 클래스 F1."""
from __future__ import annotations

import math
import random
from statistics import mean, pstdev
from typing import Callable, Hashable, Sequence


def bootstrap_ci(clusters: dict[Hashable, list], statistic: Callable[[list], float | None], *,
                 iterations: int = 1000, alpha: float = 0.05, seed: int = 20261211) -> tuple[float | None, float | None]:
    """질문(cluster)을 복원 추출해 통계량의 95% 구간을 구한다. 반복 실행·여러 주장은 같은 질문에 묶인다."""
    keys = list(clusters)
    if not keys:
        return None, None
    rng = random.Random(seed)
    values = []
    for _ in range(iterations):
        sample = [row for key in (rng.choice(keys) for _ in keys) for row in clusters[key]]
        value = statistic(sample)
        if value is not None:
            values.append(value)
    if not values:
        return None, None
    values.sort()
    low = values[int(math.floor(alpha / 2 * (len(values) - 1)))]
    high = values[int(math.ceil((1 - alpha / 2) * (len(values) - 1)))]
    return low, high


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> tuple[float | None, float | None]:
    """이항 비율의 Wilson 95% 구간. 질문 하나에 한 번씩 실행한 결과(반복 없음)에 쓴다."""
    if n == 0:
        return None, None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """짝지은 이진 결과에서 엇갈린 쌍 b(A만 성공), c(B만 성공)로 양측 정확 p값."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def rate(rows: list, predicate: Callable) -> float | None:
    return sum(1 for row in rows if predicate(row)) / len(rows) if rows else None


def macro_f1(pairs: list[tuple[str, str]], labels: Sequence[str]) -> tuple[float | None, dict[str, float | None]]:
    """(정답, 예측) 쌍의 클래스별 F1과 평균. 정답에 한 번도 없는 클래스는 평균에서 뺀다."""
    per = {}
    for label in labels:
        tp = sum(1 for gold, pred in pairs if gold == label and pred == label)
        fp = sum(1 for gold, pred in pairs if gold != label and pred == label)
        fn = sum(1 for gold, pred in pairs if gold == label and pred != label)
        if tp + fn == 0:
            per[label] = None
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn)
        per[label] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    present = [value for value in per.values() if value is not None]
    return (mean(present) if present else None), per


def mean_sd(values: Sequence[float | None]) -> tuple[float | None, float | None]:
    present = [value for value in values if value is not None]
    if not present:
        return None, None
    return mean(present), (pstdev(present) if len(present) > 1 else 0.0)


def fmt(value: float | None, ci: tuple | None = None, *, pct: bool = True, digits: int = 1) -> str:
    if value is None:
        return "–"
    scale, suffix = (100, "") if pct else (1, "")
    text = f"{value * scale:.{digits}f}{suffix}"
    if ci and ci[0] is not None:
        text += f" [{ci[0] * scale:.{digits}f}–{ci[1] * scale:.{digits}f}]"
    return text
