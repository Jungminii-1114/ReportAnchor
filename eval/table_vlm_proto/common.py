"""공통 도구: 경로, 해시, bbox 계산, 글자 정규화, PDF 단어 목록."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "data" / "raw" / "bench"
SCHEMA_VERSION = "table-figure-v1"

NUMBER_RE = re.compile(r"(?<![\w가-힣])\([-+−–△▲▽▼]?\d[\d,]*(?:\.\d+)?%?\)|[-+−–△▲▽▼]?\d[\d,]*(?:\.\d+)?%?")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def canonical_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def norm_text(s: str | None) -> str:
    """비교용 정규화: NFKC, 공백 제거, 음수 기호 통일."""
    s = unicodedata.normalize("NFKC", str(s or ""))
    s = s.replace("−", "-").replace("–", "-").replace("―", "-")
    return re.sub(r"\s+", "", s)


def norm_number(s: str | None) -> str | None:
    """숫자 셀이면 쉼표를 지운 정규 문자열, 아니면 None. △/▲는 음수로 본다."""
    t = norm_text(s)
    if not t:
        return None
    neg = t[0] in "△▲▽▼-" or (t.startswith("(") and t.endswith(")"))
    core = t.strip("()").lstrip("△▲▽▼-+")
    if not re.fullmatch(r"\d[\d,]*(?:\.\d+)?%?", core):
        return None
    core = core.replace(",", "")
    return ("-" if neg else "") + core


def numbers_in(text: str | None) -> list[str]:
    """글 속 숫자를 norm_number 규칙으로 정규화해 돌려준다. −100·△100·단독 (100)은 모두 -100."""
    out = []
    for m in NUMBER_RE.finditer(unicodedata.normalize("NFKC", str(text or ""))):
        n = norm_number(m.group(0))
        if n is not None and re.search(r"\d", n):
            out.append(n)
    return out


# ---- bbox: 모두 PyMuPDF 쪽 좌표(pt, 왼쪽 위 원점) [x0, y0, x1, y1] ----

def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersect(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def iou(a, b) -> float:
    inter = area(intersect(a, b))
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def coverage(inner, outer) -> float:
    """inner 면적 중 outer와 겹치는 비율."""
    return area(intersect(inner, outer)) / max(area(inner), 1e-9)


def center_in(b, box, pad: float = 0.0) -> bool:
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return box[0] - pad <= cx <= box[2] + pad and box[1] - pad <= cy <= box[3] + pad


def union_bbox(boxes):
    boxes = [b for b in boxes if b]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def round_bbox(b, nd: int = 2):
    return None if b is None else [round(float(v), nd) for v in b]


def docling_bbox(bbox: dict, page_height: float):
    """Docling bbox(dict, BOTTOMLEFT 또는 TOPLEFT)를 쪽 좌표 [x0,y0,x1,y1]로 바꾼다."""
    l, t, r, b = bbox["l"], bbox["t"], bbox["r"], bbox["b"]
    origin = str(bbox.get("coord_origin", "TOPLEFT")).upper()
    if origin.endswith("BOTTOMLEFT"):
        return [l, page_height - t, r, page_height - b]
    return [l, t, r, b]


# ---- PDF 단어 ----

@dataclass(frozen=True)
class Word:
    word_id: str
    page: int
    text: str
    bbox: tuple
    line_key: tuple  # (block, line) — 같은 줄 판정용

    def as_dict(self):
        return {"id": self.word_id, "text": self.text, "bbox": round_bbox(self.bbox)}


def page_words(page, page_no: int) -> list[Word]:
    """PyMuPDF 단어 목록. ID는 쪽 안에서 PyMuPDF가 준 순서를 따른다."""
    out = []
    for i, w in enumerate(page.get_text("words", sort=False)):
        x0, y0, x1, y1, text, block, line, _ = w
        if not str(text).strip():
            continue
        out.append(Word(f"p{page_no:04d}_w{i:04d}", page_no, text, (x0, y0, x1, y1), (block, line)))
    return out


def join_words(words) -> str:
    """읽기 순서(위→아래, 왼→오)로 단어를 잇는다. 줄이 바뀌면 공백 하나."""
    return " ".join(w.text for w in reading_order(words))


def reading_order(words):
    """세로로 절반 이상 겹치는 단어를 한 줄로 묶고, 줄은 위→아래, 줄 안은 왼→오."""
    lines: list[list] = []
    for w in sorted(words, key=lambda w: ((w.bbox[1] + w.bbox[3]) / 2, w.bbox[0])):
        h = max(w.bbox[3] - w.bbox[1], 1e-6)
        for line in lines:
            ref = line[0].bbox
            ov = min(ref[3], w.bbox[3]) - max(ref[1], w.bbox[1])
            if ov >= 0.5 * min(h, max(ref[3] - ref[1], 1e-6)):
                line.append(w)
                break
        else:
            lines.append([w])
    lines.sort(key=lambda ln: min(x.bbox[1] for x in ln))
    return [w for ln in lines for w in sorted(ln, key=lambda x: x.bbox[0])]
