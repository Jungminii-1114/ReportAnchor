"""PyMuPDF 파싱·구조 청킹·페이지 렌더링.

`parse_pdf`는 데몬 본체와 격리된 자식 프로세스(ProcessPoolExecutor)에서 실행된다.
오프셋은 각 블록 `raw_content`의 유니코드 코드 포인트 인덱스 `[start, end)`다.
"""

from __future__ import annotations

from typing import Any

MAX_CHUNK_CHARS = 900
MAX_TABLE_CHUNK_CHARS = 2400  # 표는 헤더·데이터 행이 찢어지지 않도록 넉넉히 둔다
TABLE_OVERLAP_RATIO = 0.5  # 텍스트 블록 면적의 50% 이상이 표 안이면 중복으로 보고 제외
HEADING_MAX_CHARS = 40
MAX_PAGES = 2000
MAX_RENDER_PX = 4096
HIGHLIGHT_RGB = (0x1F / 255, 0x6B / 255, 0x54 / 255)  # #1F6B54


class ParseError(Exception):
    """사용자에게 보여도 안전한 메시지만 담는다."""


def _normalize_block_text(text: str) -> str:
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip("\n")


def _split_long(text: str, limit: int) -> list[tuple[int, int]]:
    """긴 블록을 공백 경계 근처에서 [start, end) 구간으로 나눈다."""
    spans: list[tuple[int, int]] = []
    start, n = 0, len(text)
    while start < n:
        end = min(n, start + limit)
        if end < n:
            cut = max(text.rfind(" ", start + limit // 2, end), text.rfind("\n", start + limit // 2, end))
            if cut > start:
                end = cut + 1
        spans.append((start, end))
        start = end
    return spans


def _is_table_block(b: dict[str, Any]) -> bool:
    raw = b["raw_content"]
    return bool(b.get("is_table")) or (raw.startswith("| ") and "\n| ---" in raw)


def _table_pieces(raw: str, limit: int) -> list[list[tuple[int, int]]]:
    """표 블록을 줄 경계로 나눈다. 두 번째 조각부터는 헤더 2줄 구간을 앞에 함께 둔다.

    반환: 조각마다 [start, end) 구간 목록(같은 블록 안의 오프셋).
    """
    if len(raw) <= limit:
        return [[(0, len(raw))]]
    lines: list[tuple[int, int]] = []
    pos = 0
    for ln in raw.split("\n"):
        lines.append((pos, pos + len(ln)))
        pos += len(ln) + 1
    if len(lines) < 3:
        return [[span] for span in _split_long(raw, limit)]
    header_end = lines[1][1] + 1  # 구분선 뒤 줄바꿈까지 포함
    pieces: list[list[tuple[int, int]]] = []
    first = True
    cur_start, cur_end, has_rows = 0, lines[1][1], False
    for s, e in lines[2:]:
        size = (e - cur_start) + (0 if first else header_end)
        if has_rows and size > limit:
            pieces.append([(0, cur_end)] if first else [(0, header_end), (cur_start, cur_end)])
            first = False
            cur_start = s
        cur_end, has_rows = e, True
    pieces.append([(0, cur_end)] if first else [(0, header_end), (cur_start, cur_end)])
    return pieces


def _join_spans(blocks: list[dict[str, Any]], spans: list[dict[str, Any]]) -> str:
    out: list[str] = []
    for s in spans:
        piece = blocks[s["block_seq"]]["raw_content"][s["start"] : s["end"]]
        if out and not out[-1].endswith("\n"):
            out.append("\n")
        out.append(piece)
    return "".join(out)


def chunk_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """페이지·블록 경계를 지키는 구조 기반 청킹. 짧은 단일 행 블록(제목 추정)은 새 청크를 시작한다.

    표 블록은 단독 청크로 두고, `MAX_TABLE_CHUNK_CHARS`를 넘을 때만 줄 경계로 나눈다.
    """
    chunks: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    cur_len = 0
    cur_page: int | None = None

    def flush() -> None:
        nonlocal cur, cur_len
        if cur:
            text = _join_spans(blocks, cur)
            chunks.append({"seq": len(chunks), "pages": [cur_page], "spans": cur, "text": text})
        cur, cur_len = [], 0

    for b in blocks:
        raw = b["raw_content"]
        if b["page"] != cur_page:
            flush()
            cur_page = b["page"]
        if _is_table_block(b):
            flush()
            for piece in _table_pieces(raw, MAX_TABLE_CHUNK_CHARS):
                cur = [{"block_seq": b["seq"], "start": st, "end": en} for st, en in piece]
                flush()
            continue
        is_heading = len(raw) <= HEADING_MAX_CHARS and "\n" not in raw
        if len(raw) > MAX_CHUNK_CHARS:
            flush()
            for s, e in _split_long(raw, MAX_CHUNK_CHARS):
                cur = [{"block_seq": b["seq"], "start": s, "end": e}]
                flush()
            continue
        if cur and (cur_len + len(raw) > MAX_CHUNK_CHARS or is_heading):
            flush()
        cur.append({"block_seq": b["seq"], "start": 0, "end": len(raw)})
        cur_len += len(raw) + 1
    flush()
    return chunks


def _cell_text(cell: Any) -> str:
    text = " ".join(str(cell).split()) if cell is not None else ""
    return text.replace("|", "\\|")


def table_to_markdown(rows: list[list[Any]]) -> str | None:
    """표 행 목록을 Markdown 표로 직렬화한다. 빈 행은 버리고, 유효 셀이 없거나 1×1이면 None."""
    cleaned = [[_cell_text(c) for c in row] for row in rows if row]
    cleaned = [row for row in cleaned if any(row)]
    if not cleaned:
        return None
    ncols = max(len(row) for row in cleaned)
    if len(cleaned) < 2 and ncols < 2:
        return None
    cleaned = [row + [""] * (ncols - len(row)) for row in cleaned]
    lines = ["| " + " | ".join(cleaned[0]) + " |", "| " + " | ".join(["---"] * ncols) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in cleaned[1:]]
    return "\n".join(lines)


def _overlap_ratio(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    w = min(inner[2], outer[2]) - max(inner[0], outer[0])
    h = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    if w <= 0 or h <= 0 or area <= 0:
        return 0.0
    return (w * h) / area


def _page_tables(page: Any) -> list[dict[str, Any]]:
    """선·정렬로 감지한 표를 Markdown 블록으로 만든다. 실패하면 빈 목록(일반 블록 추출로 폴백)."""
    try:
        found = page.find_tables()
        out = []
        for tab in found.tables:
            rows = tab.extract()
            header = getattr(tab, "header", None)
            if header is not None and getattr(header, "external", False) and getattr(header, "names", None):
                rows = [list(header.names), *rows]
            md = table_to_markdown(rows)
            if md is None:
                continue
            x0, y0, x1, y1 = tab.bbox
            out.append({"bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)], "raw_content": md,
                        "is_table": True})
        return out
    except Exception:  # noqa: BLE001 - 표 감지 실패는 파싱 실패가 아니다
        return []


def _page_blocks(page: Any) -> list[dict[str, Any]]:
    tables = _page_tables(page)
    table_boxes = [tuple(t["bbox"]) for t in tables]
    items: list[dict[str, Any]] = list(tables)
    for x0, y0, x1, y1, text, _bno, btype in page.get_text("blocks", sort=True):
        if btype != 0:
            continue
        raw = _normalize_block_text(text)
        if not raw.strip():
            continue
        if any(_overlap_ratio((x0, y0, x1, y1), box) >= TABLE_OVERLAP_RATIO for box in table_boxes):
            continue  # 표 블록과 중복되는 평문
        items.append({"bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)], "raw_content": raw})
    items.sort(key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))
    return items


def parse_pdf(path: str) -> dict[str, Any]:
    """자식 프로세스 진입점. 반환값은 피클 가능한 기본 자료형만 쓴다."""
    import pymupdf

    from .textproc import tokenize, tokenizer_id

    try:
        doc = pymupdf.open(path)
    except Exception as exc:  # noqa: BLE001
        raise ParseError("PDF를 열 수 없습니다.") from exc
    with doc:
        if doc.needs_pass:
            raise ParseError("암호가 걸린 PDF는 처리할 수 없습니다.")
        if doc.page_count == 0:
            raise ParseError("페이지가 없는 PDF입니다.")
        if doc.page_count > MAX_PAGES:
            raise ParseError(f"{MAX_PAGES}쪽을 넘는 PDF는 처리할 수 없습니다.")
        blocks: list[dict[str, Any]] = []
        for pno, page in enumerate(doc, start=1):
            for b in _page_blocks(page):
                blocks.append({"seq": len(blocks), "page": pno, **b})
        page_count = doc.page_count
    chunks = chunk_blocks(blocks)
    for c in chunks:
        c["tokens"] = tokenize(c["text"])
    return {"page_count": page_count, "blocks": blocks, "chunks": chunks, "tokenizer": tokenizer_id()}


def render_page_png(path: str, page_no: int, scale: float, highlight_bboxes: list[list[float]]) -> bytes:
    """해당 페이지를 PNG로 렌더링한다. 하이라이트는 메모리 사본에만 그리고 원본 파일은 바꾸지 않는다."""
    import pymupdf

    with pymupdf.open(path) as doc:
        page = doc[page_no - 1]
        for bbox in highlight_bboxes:
            rect = pymupdf.Rect(bbox) + (-2, -2, 2, 2)
            page.draw_rect(
                rect,
                color=HIGHLIGHT_RGB,
                fill=HIGHLIGHT_RGB,
                fill_opacity=0.18,
                stroke_opacity=0.85,
                width=0.8,
                overlay=True,
            )
        longest = max(page.rect.width, page.rect.height) or 1
        eff = min(scale, MAX_RENDER_PX / longest)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(eff, eff), alpha=False)
        return pix.tobytes("png")
