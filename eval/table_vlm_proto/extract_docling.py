"""Docling 1차 분석 래퍼.

- 표 구조(TableFormer)와 그림 분류만 Docling에 맡기고, 글자는 PDF(PyMuPDF)에서 직접 읽는다.
  그래서 OCR은 끈다(do_ocr=False). 글자 없는 영역은 route.py가 이미지 경로로 보낸다.
- master는 TableFormerMode·do_cell_matching을 지정하지 않았다. 여기서는 둘 다 명시하고 결과에 기록한다.
- 출력은 쪽별 "정규화 영역" dict이다. 테스트는 Docling 없이 같은 형식의 dict를 바로 쓴다.

정규화 형식 (쪽 좌표 pt, 왼쪽 위 원점):
{page_no: {"size": [w, h],
           "tables": [{"ref", "bbox", "num_rows", "num_cols", "caption_text",
                       "cells": [{"text","row","col","row_span","col_span","bbox"|None,
                                  "column_header","row_header"}]}],
           "pictures": [{"ref", "bbox", "label", "confidence", "caption_text"}],
           "texts": [{"ref", "label", "text", "bbox"}]}}
"""
from __future__ import annotations

import json
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

from .common import BENCH_DIR, canonical_json, docling_bbox, round_bbox, sha256_bytes, sha256_file


class DoclingUnavailable(RuntimeError):
    pass


INSTALL_HINT = ("Docling이 설치되어 있지 않습니다. 벤치 전용 환경을 만드세요:\n"
                "  uv venv .venv-vlm --python 3.12\n"
                "  uv pip install --python .venv-vlm/Scripts/python.exe torch torchvision "
                "--index-url https://download.pytorch.org/whl/cpu\n"
                "  uv pip install --python .venv-vlm/Scripts/python.exe -r eval/table_vlm_proto/requirements.txt")


@dataclass(frozen=True)
class DoclingSettings:
    do_ocr: bool = False
    do_table_structure: bool = True
    table_former_mode: str = "accurate"
    do_cell_matching: bool = True
    do_picture_classification: bool = True
    generate_picture_images: bool = False
    images_scale: float = 1.0

    def as_dict(self) -> dict:
        d = asdict(self)
        d["docling_version"] = docling_version()
        return d

    def key(self) -> str:
        """Docling 버전과 변환 설정을 캐시 키에 반영한다."""
        return sha256_bytes(canonical_json(self.as_dict()).encode())[:16]


def docling_version() -> str | None:
    try:
        from importlib.metadata import version
        return version("docling")
    except Exception:
        return None


def docling_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("docling") is not None


_CONVERTERS: dict = {}
_DOCLING_LOCK = Lock()


def _converter(settings: DoclingSettings):
    if not docling_available():
        raise DoclingUnavailable(INSTALL_HINT)
    if settings in _CONVERTERS:
        return _CONVERTERS[settings]
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    o = PdfPipelineOptions()
    o.do_ocr = settings.do_ocr
    o.do_table_structure = settings.do_table_structure
    o.table_structure_options.mode = TableFormerMode(settings.table_former_mode)
    o.table_structure_options.do_cell_matching = settings.do_cell_matching
    o.do_picture_classification = settings.do_picture_classification
    o.do_picture_description = False
    o.generate_picture_images = settings.generate_picture_images
    o.images_scale = settings.images_scale
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=o)})
    _CONVERTERS[settings] = conv
    return conv


def _ranges(pages: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for p in sorted(set(pages)):
        if out and p == out[-1][1] + 1:
            out[-1] = (out[-1][0], p)
        else:
            out.append((p, p))
    return out


def _picture_class(p: dict) -> tuple[str | None, float | None]:
    """Docling 버전에 따라 분류 결과 위치가 다르다(annotations 또는 meta)."""
    for ann in p.get("annotations") or []:
        preds = ann.get("predicted_classes") if isinstance(ann, dict) else None
        if preds:
            best = max(preds, key=lambda c: c.get("confidence", 0))
            return best.get("class_name"), best.get("confidence")
    meta = p.get("meta") or {}
    cls = meta.get("classification") if isinstance(meta, dict) else None
    if isinstance(cls, dict):
        preds = cls.get("predictions") or cls.get("predicted_classes") or []
        if preds:
            best = max(preds, key=lambda c: c.get("confidence", 0))
            return best.get("class_name") or best.get("label"), best.get("confidence")
    return None, None


def normalize_export(d: dict) -> dict[int, dict]:
    """Docling `export_to_dict()` 결과를 쪽별 정규화 영역으로 바꾼다."""
    pages: dict[int, dict] = {}
    for key, info in (d.get("pages") or {}).items():
        size = info.get("size") or {}
        pages[int(info.get("page_no", key))] = {"size": [size.get("width"), size.get("height")],
                                                 "tables": [], "pictures": [], "texts": []}
    texts_by_ref = {t.get("self_ref"): t for t in d.get("texts", [])}

    def height(pn):
        return pages[pn]["size"][1]

    def caption_text(item):
        parts = []
        for ref in item.get("captions") or []:
            t = texts_by_ref.get(ref.get("$ref"))
            if t:
                parts.append(t.get("text", ""))
        return " ".join(parts).strip() or None

    for t in d.get("texts", []):
        for prov in t.get("prov") or []:
            pn = int(prov["page_no"])
            if pn in pages:
                pages[pn]["texts"].append({"ref": t.get("self_ref"), "label": t.get("label"), "text": t.get("text", ""),
                                           "bbox": round_bbox(docling_bbox(prov["bbox"], height(pn)))})
    for t in d.get("tables", []):
        prov = (t.get("prov") or [None])[0]
        if not prov or int(prov["page_no"]) not in pages:
            continue
        pn = int(prov["page_no"])
        data = t.get("data") or {}
        cells = []
        for c in data.get("table_cells") or []:
            r0, r1 = c.get("start_row_offset_idx"), c.get("end_row_offset_idx")
            c0, c1 = c.get("start_col_offset_idx"), c.get("end_col_offset_idx")
            if None in (r0, r1, c0, c1):
                continue
            cells.append({"text": c.get("text", "") or "", "row": int(r0), "col": int(c0),
                          "row_span": max(1, int(r1) - int(r0)), "col_span": max(1, int(c1) - int(c0)),
                          "bbox": round_bbox(docling_bbox(c["bbox"], height(pn))) if c.get("bbox") else None,
                          "column_header": bool(c.get("column_header")), "row_header": bool(c.get("row_header"))})
        pages[pn]["tables"].append({"ref": t.get("self_ref"), "bbox": round_bbox(docling_bbox(prov["bbox"], height(pn))),
                                    "num_rows": int(data.get("num_rows") or 0), "num_cols": int(data.get("num_cols") or 0),
                                    "caption_text": caption_text(t), "cells": cells})
    for p in d.get("pictures", []):
        prov = (p.get("prov") or [None])[0]
        if not prov or int(prov["page_no"]) not in pages:
            continue
        pn = int(prov["page_no"])
        label, conf = _picture_class(p)
        pages[pn]["pictures"].append({"ref": p.get("self_ref"), "bbox": round_bbox(docling_bbox(prov["bbox"], height(pn))),
                                      "label": label, "confidence": conf, "caption_text": caption_text(p)})
    return pages


def run_docling(pdf_path: Path, pages: list[int], *, settings: DoclingSettings | None = None,
                cache_dir: Path | None = None) -> tuple[dict[int, dict], dict]:
    """PDF의 지정 쪽을 Docling으로 분석한다. 쪽별 결과를 디스크에 캐시한다.

    반환: (정규화 영역, 실행 정보{settings, seconds, cached_pages, computed_pages})
    """
    settings = settings or DoclingSettings()
    cache_dir = Path(cache_dir) if cache_dir else BENCH_DIR / "cache" / "docling"
    pdf_path = Path(pdf_path)
    page_cache = cache_dir / sha256_file(pdf_path)[:16] / settings.key()
    out: dict[int, dict] = {}
    todo = []
    # 캐시 확인부터 저장까지 잠가 같은 쪽을 중복 변환하지 않는다.
    with _DOCLING_LOCK:
        for p in sorted(set(pages)):
            path = page_cache / f"p{p:04d}.json"
            try:
                page = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                page = None
            if isinstance(page, dict):
                out[p] = page
            else:
                todo.append(p)
        info = {"settings": settings.as_dict(), "seconds": 0.0, "cached_pages": sorted(out), "computed_pages": todo}
        if todo:
            conv = _converter(settings)
            page_cache.mkdir(parents=True, exist_ok=True)
            for a, b in _ranges(todo):
                t0 = time.time()
                res = conv.convert(str(pdf_path), page_range=(a, b))
                info["seconds"] += time.time() - t0
                norm = normalize_export(res.document.export_to_dict())
                for p in range(a, b + 1):
                    page = norm.get(p) or {"size": None, "tables": [], "pictures": [], "texts": []}
                    path = page_cache / f"p{p:04d}.json"
                    with tempfile.NamedTemporaryFile(dir=page_cache, suffix=".tmp", delete=False) as stream:
                        temporary = Path(stream.name)
                    try:
                        temporary.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
                        temporary.replace(path)
                    finally:
                        temporary.unlink(missing_ok=True)
                    out[p] = page
    info["seconds"] = round(info["seconds"], 2)
    return out, info


def load_fixture(path: Path) -> dict[int, dict]:
    """테스트·재현용: 정규화 영역 JSON({"<page>": {...}})을 읽는다."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(k): v for k, v in raw.items()}
